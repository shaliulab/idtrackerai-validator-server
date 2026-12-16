"""The thresholds of the Ethograms tab's Leg events strip come from the models' file (gui_predictions.csv's middle_threshold,
touch_threshold, partner_touch_threshold columns, as /api/legs/keypoints gives them), never from numbers in the client: headless
Chrome, desktop, opens the Ethograms tab on FLY with the confidence lanes on and compares each lane's "≥ t" with the server's.
Opens no event (no clip is asked for, so nothing is encoded): it may run against a server on the real data, best with
CLIP_ENCODE_WORKERS=0 and its own LEG_ANNOTATIONS_DB.

    python tests/browser/leg_thresholds.py BASE_URL OUTDIR FLY [--expect TOUCH PARTNER]

Screenshot OUTDIR/leg_thresholds_strip.png (the strip, its lanes and their legend); PASS / FAIL lines, exit 1 on a failure."""
import json
import os
import sys
import tempfile
import time
import urllib.parse

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from review_sets import DESKTOP, Page, check, get, FAILED  # noqa: E402
from ethogram_leg_events import open_tab  # noqa: E402
from idtrackerai_validator_server.pe_record import Chrome  # noqa: E402

import base64  # noqa: E402


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    base, out, fly = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3]
    expect = None
    if "--expect" in sys.argv:
        i = sys.argv.index("--expect")
        expect = (float(sys.argv[i + 1]), float(sys.argv[i + 2]))
    data = json.loads(get(base, "/api/legs/keypoints?fly=" + urllib.parse.quote(fly)))
    info = data["predictions"]
    want = {"rejection": info.get("middle_threshold"), "focal touches": info.get("touch_threshold"),
            "partner touches": info.get("partner_touch_threshold")}
    print("server:", want, "model", info.get("model_versions"), flush=True)
    if expect:
        check("the server gives the file's touch / partner touch thresholds", (want["focal touches"], want["partner touches"]) == expect,
              (want, expect))
    os.makedirs(out, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        chrome = Chrome(work)
        try:
            chrome.open_page()
            page = Page(chrome, base, DESKTOP, False)
            page.open("/")
            page.js("localStorage.setItem('fh-ethogram-legs-conf', 'true'); localStorage.setItem('fh-ethogram-legs-card', 'false');"
                    "localStorage.removeItem('fh-ethogram-legs-rejections'); localStorage.removeItem('fh-ethogram-legs-touches'); "
                    "localStorage.removeItem('fh-ethogram-legs-show'); localStorage.setItem('fh-ethogram-window', '21600'); true")
            open_tab(page, fly)
            page.wait("!!document.querySelector('[data-leg-conf]')", 60, "confidence lanes")
            time.sleep(1.5)
            lanes = page.js("""[...document.querySelectorAll('.eth-lanes-label > span')].map(s => {
                const t = s.querySelector('small'); return [s.textContent.replace(t ? t.textContent : '', '').trim().replace(/^p /, ''),
                t ? Number(t.textContent.replace('≥', '').trim()) : null]; })""")
            shown = dict(lanes)
            print("strip:", shown, flush=True)
            check("each lane's threshold is the server's (the file's)", all(shown.get(k) == v for k, v in want.items()), (shown, want))
            check("no 0.25 / 0.4 for touch / partner touch", shown.get("focal touches") not in (0.25, 0.4)
                  and shown.get("partner touches") not in (0.25, 0.4) or info.get("partner_touch_threshold_assumed"), shown)
            # the strip, its lanes and their legend
            page.js("document.querySelector('[data-leg-strip]').scrollIntoView({block: 'center'}); true")
            time.sleep(0.8)
            r = page.js("""(() => { const a = document.querySelector('[data-leg-strip]').getBoundingClientRect();
                const b = document.querySelector('[data-leg-conf]').getBoundingClientRect();
                const l = document.querySelector('.eth-lanes-label').getBoundingClientRect();
                const sx = window.scrollX, sy = window.scrollY;
                return [Math.min(a.x, l.x) + sx, a.y + sy, Math.max(a.right, b.right) + sx, b.bottom + sy]; })()""")
            x0, y0, x1, y1 = r
            pad = 30
            clip = {"x": max(0, x0 - 10), "y": max(0, y0 - pad), "width": x1 - x0 + 20, "height": y1 - y0 + 2 * pad, "scale": 1}
            shot = os.path.join(out, "leg_thresholds_strip.png")
            with open(shot, "wb") as fh:
                fh.write(base64.b64decode(chrome.send("Page.captureScreenshot", {"format": "png", "clip": clip})["data"]))
            print("     screenshot", shot, flush=True)
            page.shot(os.path.join(out, "leg_thresholds_page.png"))
        finally:
            chrome.close()
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
