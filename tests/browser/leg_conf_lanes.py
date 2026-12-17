"""Ethograms tab, the leg events' confidence lanes (EthogramTrack.js drawConf) in headless Chrome: what is drawn in a lane at the
event under the cursor reaches no higher than that event's p. Until 2026-12-17 the event at the cursor got an outline of the
whole lane's height, which read as a bar above the threshold: the owner saw "p rejection > 0.5" at frame 1265377 of
FlyHostel3_12X_2026-11-10_17-00-00 __01 (event 15, p 0.03) and 1279295 (event 163, p 0.05).

    python tests/browser/leg_conf_lanes.py BASE_URL OUTDIR FLY FRAME...

FLY: a fly of the loaded experiment with leg events; each FRAME should be inside one of its classified events. For each frame
the tab goes there (Go to frame), then for every lane the pixels of the canvas over the event's span ± 3 px (cursor line left out) above
its bar (p × lane height, + 1 px of outline) must be the lane's background. Screenshots OUTDIR/conf_lanes_<frame>.png. Read
only (no event is opened, so no clip is encoded): any server, a scratch one with no login preferred. PASS / FAIL lines, exit 1 on
a failure."""
import json
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from review_sets import DESKTOP, Page, check, FAILED  # noqa: E402
from review_sets import get as get_bytes  # noqa: E402
from ethogram_leg_events import open_tab  # noqa: E402
from idtrackerai_validator_server.pe_record import Chrome  # noqa: E402

CONF_LANE_H = 22
LANES = [("rejection", "p_middle", "middle_threshold"), ("touch", "p_touch", "touch_threshold"),
         ("partner", "p_partner_touch", "partner_touch_threshold")]


def get(base, path):
    return json.loads(get_bytes(base, path))

PROBE = """((x0, x1, cx, lanes) => {
  const c = document.querySelector('[data-leg-conf]');
  const ctx = c.getContext('2d');
  const sx = c.width / c.clientWidth, sy = c.height / c.clientHeight;
  const bg = ctx.getImageData(Math.round(2 * sx), Math.round(3 * sy), 1, 1).data;   // left edge, top of the first lane
  const out = [];
  lanes.forEach(([i, p, thr]) => {
    const top = i * %d + 2, h = %d - 4, base = top + h;
    const limit = base - Math.max(1, (p || 0) * h) - 1.5;       // bar top, its 1 px outline
    let bad = 0, n = 0;
    for (let x = Math.floor(x0); x <= Math.ceil(x1); x++) {
      if (Math.abs(x - cx) <= 2) continue;           // the cursor line
      for (let y = Math.max(0, top - 2); y < limit; y++) {
        const d = ctx.getImageData(Math.round(x * sx), Math.round(y * sy), 1, 1).data;
        n++;
        const same = Math.abs(d[0] - bg[0]) + Math.abs(d[1] - bg[1]) + Math.abs(d[2] - bg[2]) < 40;
        // the dashed threshold line crosses the lane: its rows are left out
        const ty = thr == null ? null : Math.round(base - thr * h);
        if (!same && !(ty != null && Math.abs(y - ty) <= 1)) bad++;
      }
    }
    out.push({ lane: i, p, limit, n, bad });
  });
  return out;
})""" % (CONF_LANE_H, CONF_LANE_H)


def main():
    base, out, fly, frames = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    os.makedirs(out, exist_ok=True)
    keypoints = get(base, f"/api/legs/keypoints?fly={fly}")
    with tempfile.TemporaryDirectory() as work:
        chrome = Chrome(work)
        try:
            chrome.open_page()
            page = Page(chrome, base, DESKTOP, False)
            page.open("/")
            page.js("localStorage.setItem('fh-ethogram-window', '120'); localStorage.setItem('fh-ethogram-legs-conf', 'true');"
                    "localStorage.removeItem('fh-ethogram-legs-card'); true")
            open_tab(page, fly)
            page.wait("!!document.querySelector('[data-leg-conf]')", 60, "confidence lanes")
            for frame in frames:
                pos = get(base, f"/api/ethogram/{fly}/locate?frame_number={frame}")
                zt = pos["zt"]
                ev = [e for e in keypoints["events"] if e["start"] - 1e-6 <= zt <= e["end"] and e.get("prediction")]
                check(f"frame {frame}: inside an event with predictions (ZT {zt})", len(ev) > 0)
                if not ev:
                    continue
                e = ev[-1]
                page.js("""(() => { const f = [...document.querySelectorAll('form')].find(f => f.textContent.includes('Go to'));
                  const inp = f.querySelector('input'); const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
                  set.call(inp, %s); inp.dispatchEvent(new Event('input', {bubbles: true}));
                  setTimeout(() => f.requestSubmit(), 100); return true; })()""" % json.dumps(str(frame)))
                page.wait(f"Math.abs(Number(document.querySelector('[data-ethogram-fly]').dataset.ethogramCursor) - {pos['movie_time']}) < 0.05",
                          60, f"cursor at frame {frame}")
                time.sleep(1.0)
                v0, v1 = [float(x) for x in page.js("document.querySelector('[data-ethogram-fly]').dataset.ethogramView").split(",")]
                width = page.js("document.querySelector('[data-leg-conf]').clientWidth")
                pps = width / (v1 - v0)
                t0 = pos["movie_time"] - (zt - e["start"])
                t1 = t0 + (e["end"] - e["start"])
                xa, xb = (t0 - v0) * pps, (t1 - v0) * pps
                cursor_x = (pos["movie_time"] - v0) * pps
                p = e["prediction"]
                lanes = [[i, p.get(field), p.get(thr)] for i, (_, field, thr) in enumerate(LANES) if p.get(field) is not None]
                res = page.js(f"{PROBE}({xa - 3}, {xb + 3}, {cursor_x}, {json.dumps(lanes)})")
                page.js("document.querySelector('[data-leg-conf]').scrollIntoView({block: 'center'}); true")
                page.shot(os.path.join(out, f"conf_lanes_{frame}.png"))
                for r in res:
                    check(f"frame {frame} event {e['event']} lane {LANES[r['lane']][0]} p {r['p']:.3f}: nothing drawn above the bar",
                          r["n"] > 0 and r["bad"] == 0, f"{r['bad']} of {r['n']} pixels")
        finally:
            chrome.close()
    print("FAIL" if FAILED else "PASS")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
