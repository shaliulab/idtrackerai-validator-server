"""The Leg movements and Leg events tabs on the large leg-movement data (212,671 events since the v2 detector of 2026-12-17):
headless Chrome, desktop. Timings of loading the queue / the fly's events and of stepping, the size of what was rendered, and the
detector (v1 / v2) shown. Saves nothing (no verdict is pressed), opens no clip encoding (best with CLIP_ENCODE_WORKERS=0 and its own
LEG_ANNOTATIONS_DB): may run against a scratch server on the real data.

    python tests/browser/leg_large.py BASE_URL OUTDIR FLY [--size N] [--which difficult]

Prints a JSON line of timings; screenshots OUTDIR/leg_large_queue.png and OUTDIR/leg_large_events.png; PASS / FAIL lines, exit 1 on a
failure (stepping slower than STEP_MS on average, the queue not listed)."""
import json
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from review_sets import DESKTOP, Page, check, FAILED  # noqa: E402
from idtrackerai_validator_server.pe_record import Chrome  # noqa: E402

STEP_MS = 150      # one step (→ / .) from key to the event shown, on average

# a key on the window, then the time until `changed` (a JS expression) is true, measured in the page
STEP = """(async () => {
  const before = %(before)s;
  const t0 = performance.now();
  window.dispatchEvent(new KeyboardEvent('keydown', {key: %(key)s, bubbles: true}));
  for (let i = 0; i < 400; i++) {
    await new Promise((r) => requestAnimationFrame(r));
    const now = %(before)s;
    if (now && now !== before) return [performance.now() - t0, now];
  }
  return [null, before];
})()"""


def step(page, key, current):
    return page.c.evaluate(STEP % {"before": current, "key": json.dumps(key)}, await_promise=True)


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    base, out, fly = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3]
    size = int(sys.argv[sys.argv.index("--size") + 1]) if "--size" in sys.argv else 20000
    which = sys.argv[sys.argv.index("--which") + 1] if "--which" in sys.argv else "difficult"
    os.makedirs(out, exist_ok=True)
    result = {}
    with tempfile.TemporaryDirectory() as work:
        chrome = Chrome(work)
        try:
            chrome.open_page()
            page = Page(chrome, base, DESKTOP, False)
            # ── Leg movements tab: a queue of ~16k events ──
            page.open("/")
            page.js(f"localStorage.setItem('fh-legs-source', '\"sample\"'); localStorage.setItem('fh-legs-which', '{json.dumps(which)}');"
                    f"localStorage.setItem('fh-legs-sample', '{size}'); localStorage.setItem('fh-legs-seed', '1');"
                    "localStorage.setItem('fh-legs-sort', 'null'); localStorage.setItem('fh-legs-advance', 'false');"
                    "localStorage.setItem('fh-legs-blind', 'false'); localStorage.removeItem('fh-legs-detector');"
                    "localStorage.setItem('fh-console-open', 'false'); true")
            t = time.time()
            page.open("/?tab=leg_movements")
            page.wait("!!document.querySelector('[data-legs-event]') && document.querySelectorAll('[data-legs-table] tbody tr').length > 0",
                      180, "queue listed")
            result["queue_listed_s"] = round(time.time() - t, 2)
            n = page.js("Number(document.querySelector('[data-legs-table]').dataset.legsRows || "
                        "document.querySelectorAll('[data-legs-table] tbody tr[data-legs-row]').length)")
            result["queue_rows"] = n
            result["queue_rows_rendered"] = page.js("document.querySelectorAll('[data-legs-table] tbody tr[data-legs-row]').length")
            check(f"queue of {which} listed ({n} rows, {result['queue_rows_rendered']} rendered) in {result['queue_listed_s']} s", n > 0)
            current = "document.querySelector('[data-legs-event]')?.dataset.legsEvent"
            times = []
            for k in range(12):
                ms, _ = step(page, "ArrowRight", current)
                times.append(ms)
            ok = [x for x in times if x is not None]
            result["queue_step_ms"] = round(sum(ok) / max(1, len(ok)), 1) if ok else None
            result["queue_step_ms_max"] = round(max(ok), 1) if ok else None
            check(f"→ steps the queue (mean {result['queue_step_ms']} ms, max {result['queue_step_ms_max']} ms)",
                  len(ok) == len(times) and result["queue_step_ms"] < STEP_MS, times)
            sel = page.js("!!document.querySelector('[data-legs-table] tr.selected')")
            check("the open event's row is in the table", sel)
            # the end of the queue: the last row is reachable
            page.js("document.querySelector('[data-legs-table]').closest('.scroll').scrollTop = 1e9; true")
            time.sleep(0.6)
            last = page.js("(() => { const r = [...document.querySelectorAll('[data-legs-table] tbody tr[data-legs-row]')].pop();"
                           " return r ? r.querySelector('td').textContent.trim() : null; })()")
            result["queue_last_row_label"] = last
            check("the last rows are rendered when scrolled to the end", last is not None and str(n) in last, last)
            line = page.js("document.querySelector('[data-legs-event]').textContent")
            check("the event line names the detector (v1 / v2)", " v1" in line or " v2" in line, line)
            page.js("document.querySelector('[data-legs-table]').closest('.scroll').scrollTop = 0; true")
            time.sleep(0.4)
            page.shot(os.path.join(out, "leg_large_queue.png"))

            # ── Leg events tab: the fly with the most events ──
            page.js(f"localStorage.setItem('fh-legevents-fly', {json.dumps(fly)}); localStorage.setItem('fh-ethogram-legs-show', 'all');"
                    "localStorage.removeItem('fh-ethogram-legs-rejections'); localStorage.removeItem('fh-ethogram-legs-touches');"
                    "localStorage.removeItem('fh-ethogram-legs-detector'); true")
            t = time.time()
            page.open("/?tab=leg_events")
            page.wait("document.querySelectorAll('[data-legs-row]').length > 0", 180, "leg events listed")
            result["events_listed_s"] = round(time.time() - t, 2)
            result["events_rows"] = page.js("document.querySelectorAll('[data-legs-row]').length")
            print("     events listed", result, flush=True)
            if not page.js("!!document.querySelector('[data-leg-facts]')"):
                page.js("window.dispatchEvent(new KeyboardEvent('keydown', {key: '.', bubbles: true})); true")
            page.wait("!!document.querySelector('[data-leg-facts]')", 30, "an event open")
            current = "document.querySelector('[data-leg-facts]')?.dataset.legFacts"
            times = []
            for k in range(12):
                ms, _ = step(page, ".", current)
                times.append(ms)
            ok = [x for x in times if x is not None]
            result["events_step_ms"] = round(sum(ok) / max(1, len(ok)), 1) if ok else None
            result["events_step_ms_max"] = round(max(ok), 1) if ok else None
            check(f". steps the fly's events (mean {result['events_step_ms']} ms, max {result['events_step_ms_max']} ms)",
                  len(ok) == len(times) and result["events_step_ms"] < STEP_MS, times)
            head = page.js("document.querySelector('[data-leg-facts] .lk-facts-head').textContent")
            check("the event card names the detector (v1 / v2)", "v1" in head or "v2" in head, head)
            page.shot(os.path.join(out, "leg_large_events.png"))
        finally:
            chrome.close()
    print(json.dumps(result), flush=True)
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
