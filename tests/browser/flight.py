"""Flight tab in headless Chrome, desktop then phone (iPhone 14 size, touch), against a SCRATCH server whose
$FLIGHT_ANNOTATIONS_DB is not the live one (refused otherwise: the test saves reviews, then clears them).

    python tests/browser/flight.py BASE_URL OUTDIR

Opens ?tab=flight on the review queue, waits for the first candidate to play in its fly's movie, checks the candidate shaded on
the clip bar and on the traces (three panels, playhead), the playback rate (0.25x, then 0.1x chosen), one-frame steps back and
forward (keys , and . on the desktop, the buttons on the phone), chooses groom (key 9 / tap) and tumbling (key t / tap) and removes them, saves a review (verdict, displaced, partner contact, notes: keys
on the desktop, taps on the phone), checks that the next candidate opened, that the review is in /api/flight/events and in the
export, the short help folded / shown, no sideways overflow on the phone; then clears the review. Screenshots in OUTDIR; PASS / FAIL
lines, exit 1 on a failure. Run the scratch server without $VALIDATOR_USERNAME / $VALIDATOR_PASSWORD."""
import csv
import io
import json
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from review_sets import DESKTOP, PHONE, Page, check, get, FAILED  # noqa: E402
from idtrackerai_validator_server.pe_record import Chrome  # noqa: E402


def post(base, path, body):
    import urllib.request
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def choose(page, selector, value):
    """Set a React-controlled <select> (the native setter, then a change event)"""
    page.js(f"""(() => {{ const s = document.querySelector({json.dumps(selector)});
        Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set.call(s, {json.dumps(value)});
        s.dispatchEvent(new Event('change', {{ bubbles: true }})); return true; }})()""")
    time.sleep(0.4)


def frame(page):
    v = page.js("document.querySelector('[data-flight-frame]')?.dataset.flightFrame")
    return int(v) if v not in (None, "") else None


def one(page, base, out, label):
    tag = "phone" if page.phone else "desktop"
    page.open("/?tab=flight")
    page.js("localStorage.setItem('fh-flight-selection', '\"queue\"'); localStorage.setItem('fh-flight-type', '\"all\"');"
            "localStorage.setItem('fh-flight-speed', '0.25'); localStorage.setItem('fh-flight-sort', 'null');"
            "localStorage.setItem('fh-flight-help', 'false'); localStorage.setItem('fh-console-open', 'false'); localStorage.setItem('fh-flight-advance', '\"complete\"'); true")
    page.open("/?tab=flight")
    page.wait("document.querySelectorAll('[data-flight-table] tbody tr').length > 0", 60, "queue listed")
    queue = json.loads(get(base, "/api/flight/events?selection=queue"))
    first = next(e for e in queue if not e["verdict"])
    shown = page.js("document.querySelector('[data-flight-event]')?.dataset.flightEvent")
    check(f"{label}: opens at the first unreviewed queue candidate", shown == f"{first['fly']}|{first['event']}", shown)
    check(f"{label}: table lists the queue", page.js("document.querySelectorAll('[data-flight-table] tbody tr').length") == len(queue))

    t0 = time.time()
    page.wait("(() => { const v = document.querySelector('[data-flight-video]'); return v && v.readyState >= 2 && !v.paused; })()",
              90, "movie playing")
    check(f"{label}: the candidate plays in the movie", True, f"{time.time() - t0:.1f} s")
    rate = page.js("document.querySelector('[data-flight-video]').playbackRate")
    check(f"{label}: plays at 0.25x", abs(rate - 0.25) < 1e-6, rate)
    a = page.js("document.querySelector('[data-flight-video]').currentTime")
    time.sleep(2)
    b = page.js("document.querySelector('[data-flight-video]').currentTime")
    check(f"{label}: movie advances slowly (~0.5 s of movie in 2 s)", 0.2 < (b - a) < 0.8 or b < a, f"{b - a:.2f}")
    shade = page.js("(() => { const r = document.querySelector('[data-flight-shade]'); return r && Number(r.getAttribute('width')); })()")
    check(f"{label}: candidate shaded on the clip bar", bool(shade and shade > 0), shade)
    page.wait("document.querySelectorAll('[data-flight-trace] path').length >= 5", 30, "traces")
    paths = page.js("[...document.querySelectorAll('[data-flight-trace] path')].filter((p) => p.getAttribute('d').length > 50).length")
    check(f"{label}: traces drawn (speed, wing sep, wing lat, wing scores)", paths >= 5, paths)
    check(f"{label}: candidate shaded on the traces",
          page.js("!!document.querySelector('[data-flight-trace] rect[fill=\"var(--accent-soft)\"]')"))
    check(f"{label}: playhead on the traces", page.js("!!document.querySelector('[data-flight-playhead]')"))

    choose(page, "[data-flight-speed]", "0.1")
    rate = page.js("document.querySelector('[data-flight-video]').playbackRate")
    check(f"{label}: 0.1x chosen", abs(rate - 0.1) < 1e-6, rate)
    page.js("window.scrollTo(0, 0); true")
    page.shot(os.path.join(out, f"flight_{tag}.png"))
    page.shot(os.path.join(out, f"flight_{tag}_full.png"), full=True)

    # frame steps
    if page.phone:
        page.tap("[data-action=flight-step-forward]")
    else:
        page.key(".", "Period", 190)
    time.sleep(0.8)
    paused = page.js("document.querySelector('[data-flight-video]').paused")
    f1 = frame(page)
    if page.phone:
        page.tap("[data-action=flight-step-forward]")
    else:
        page.key(".", "Period", 190)
    time.sleep(0.8)
    f2 = frame(page)
    if page.phone:
        page.tap("[data-action=flight-step-back]")
        page.tap("[data-action=flight-step-back]")
    else:
        page.key(",", "Comma", 188)
        page.key(",", "Comma", 188)
    time.sleep(0.8)
    f3 = frame(page)
    check(f"{label}: a frame step pauses", paused is True, paused)
    check(f"{label}: one frame forward", f1 is not None and f2 == f1 + 1, (f1, f2))
    check(f"{label}: two frames back", f3 == f1 - 1, (f1, f2, f3))
    page.shot(os.path.join(out, f"flight_{tag}_stepped.png"))

    # help folded, then shown
    check(f"{label}: help folded at first", not page.js("!!document.querySelector('[data-flight-help]')"))
    page.tap("[data-action=flight-help]")
    check(f"{label}: help shown with ?", page.js("!!document.querySelector('[data-flight-help]')"))
    page.shot(os.path.join(out, f"flight_{tag}_help.png"))
    page.tap("[data-action=flight-help]")

    # groom (the 9th verdict, key 9) and tumbling (key t): chosen, then removed by the same key / tap; then the review below
    def verdict_now():
        rows = json.loads(get(base, "/api/flight/events?selection=queue"))
        return next(r for r in rows if r["fly"] == first["fly"] and r["event"] == first["event"])["verdict"]
    for value, key, code, kc in (("groom", "9", "Digit9", 57), ("tumbling", "t", "KeyT", 84)):
        sel = f"[data-flight-field=verdict][data-flight-value={value}]"
        text = page.js(f"document.querySelector({json.dumps(sel)})?.textContent")
        check(f"{label}: {value} choice shown with key {key}", text == f"{key}{value}", text)
        for again in (False, True):
            if page.phone:
                page.tap(sel)
            else:
                page.key(key, code, kc)
            time.sleep(0.8)
            if not again:
                check(f"{label}: {value} chosen", (page.js(f"document.querySelector({json.dumps(sel)}).getAttribute('aria-pressed')"),
                                                    verdict_now()) == ("true", value))
                if value == "tumbling":
                    page.shot(os.path.join(out, f"flight_{tag}_tumbling.png"))
        check(f"{label}: {value} removed by the same key / tap again", verdict_now() is None)

    # review: notes, verdict, displaced, contact
    note = f"browser test {tag}"
    page.tap("[data-flight-notes]")
    page.c.send("Input.insertText", {"text": note})
    page.js("document.querySelector('[data-flight-notes]').blur(); true")
    time.sleep(0.4)
    if page.phone:
        page.tap("[data-flight-field=verdict][data-flight-value=aborted_flight]")
        page.tap("[data-flight-field=displaced][data-flight-value=no]")
        page.tap("[data-flight-field=partner_contact][data-flight-value=no_partner]")
    else:
        page.key("3", "Digit3", 51)
        page.key("D", "KeyD", 68)
        page.key("x", "KeyX", 88)
    time.sleep(1)
    now = page.js("document.querySelector('[data-flight-event]')?.dataset.flightEvent")
    check(f"{label}: the next candidate opened once the review is complete", now != f"{first['fly']}|{first['event']}", now)
    rows = json.loads(get(base, "/api/flight/events?selection=queue"))
    saved = next(r for r in rows if r["fly"] == first["fly"] and r["event"] == first["event"])
    check(f"{label}: review saved", (saved["verdict"], saved["displaced"], saved["partner_contact"], saved["notes"])
          == ("aborted_flight", "no", "no_partner", note), saved)
    check(f"{label}: reviewed candidates come first in the queue", (rows[0]["fly"], rows[0]["event"]) == (first["fly"], first["event"]))
    href = page.js("document.querySelector('[data-action=flight-export]').href")
    export = page.c.evaluate(f"fetch({json.dumps(href)}).then((r) => r.text())", await_promise=True)
    lines = list(csv.DictReader(io.StringIO(export)))
    mine = [r for r in lines if r["fly"] == first["fly"] and int(float(r["event"])) == first["event"]]
    check(f"{label}: export has the review with the candidate's columns",
          len(mine) == 1 and mine[0]["verdict"] == "aborted_flight" and mine[0]["peak_speed_bl_s"] != "", mine)
    check(f"{label}: reviewed count shows 1", page.js("document.querySelector('[data-flight-reviewed]').textContent") == "1")
    if page.phone:
        over = page.js("document.documentElement.scrollWidth - window.innerWidth")
        check(f"{label}: no sideways overflow on the phone", over <= 0, over)
    page.js("window.scrollTo(0, 0); true")
    page.shot(os.path.join(out, f"flight_{tag}_after_review.png"))
    page.shot(os.path.join(out, f"flight_{tag}_after_review_full.png"), full=True)
    # clean up: clear the review
    post(base, "/api/flight/annotate", {"fly": first["fly"], "start": first["start"], "end": first["end"]})


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    base, out = sys.argv[1].rstrip("/"), sys.argv[2]
    db = json.loads(get(base, "/api/flight/flies"))["database"]
    if db.startswith("/flyhostel_data/"):
        sys.exit(f"refused: {db} looks like the live reviews (run a scratch server with FLIGHT_ANNOTATIONS_DB set)")
    os.makedirs(out, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        chrome = Chrome(work)
        try:
            chrome.open_page()
            for phone in (False, True):
                page = Page(chrome, base, PHONE if phone else DESKTOP, phone)
                one(page, base, out, "phone" if phone else "desktop")
        finally:
            chrome.close()
    print("ALL PASS" if not FAILED else f"{len(FAILED)} FAILED: {FAILED}")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
