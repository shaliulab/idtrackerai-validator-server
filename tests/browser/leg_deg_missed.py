"""Leg movements tab, queue "deepethogram bouts missed by the detector" (selection deg_missed), in headless Chrome on the desktop
and a phone (iPhone 14 size, touch), against a SCRATCH server (refused when its leg_annotations.db is not a scratch copy outside
/flyhostel_data: the test saves verdicts, then clears them).

    python tests/browser/leg_deg_missed.py BASE_URL OUTDIR [N_FRAME_CHECKS]

Checks, through the API: the queue is the whole file in its order (/api/legs/events?which=deg_missed), every row a deepethogram
bout with p_middle null; for the first N_FRAME_CHECKS (5) rows whose deepethogram clip name holds a frame range
(..._rejections_<first>_<last>_...) that /api/ethogram/<fly>/locate?zt=<start> (the ZT -> frame the tab's player uses) falls in it.
In the browser: the tab opens on that queue, lists every row, the event line says it is a deepethogram bout with the reason and
the clip, p "—", the trace column says there is no detector trace; picks the first row whose clip is ready (/api/clips/status
without encoding) and checks the movie plays at its movie time ([movie_time - pad, movie_time + duration + pad]); a verdict
(key 1 on the desktop, a tap on the phone) is saved, read back after a reload, then cleared. The phone has no sideways overflow.
Screenshots in OUTDIR; PASS / FAIL lines, exit 1 on a failure. Run the scratch server without $VALIDATOR_USERNAME /
$VALIDATOR_PASSWORD, with LEG_ANNOTATIONS_DB of its own and CLIP_ENCODE_WORKERS=0 (nothing encoded into the movie folders)."""
import json
import os
import sys
import tempfile
import time
import urllib.parse

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from review_sets import DESKTOP, PHONE, Page, check, get, FAILED  # noqa: E402
from flight import post  # noqa: E402
from idtrackerai_validator_server.pe_record import Chrome  # noqa: E402

PAD = 2
MIN_INSIDE = 0.9


def key(e):
    return f"{e['fly']}|{e['start']}|{e['end']}"


def api(base, path, **params):
    return json.loads(get(base, path + ("?" + urllib.parse.urlencode(params) if params else "")))


def queue(base):
    return api(base, "/api/legs/events", sample=1, which="deg_missed")


def shown(page):
    return page.js("document.querySelector('[data-legs-event]')?.dataset.legsEvent")


def save(base, e, **review):
    return post(base, "/api/legs/annotate", {"fly": e["fly"], "event": e["event"], "start": e["start"], "end": e["end"],
                                             "leg": e["leg"], **review})


def frame_checks(base, rows, n):
    """/api/ethogram/<fly>/locate?zt=<start> (what the player uses) against the deepethogram clip's frames, for every row: the first n
    inside, at least MIN_INSIDE of all; returns a row outside (the tab must warn on it), or None"""
    inside, outside = [], []
    for e in rows:
        if e.get("deg_first") is None:
            continue
        frame = api(base, f"/api/ethogram/{e['fly']}/locate", zt=e["start"]).get("frame_number")
        (inside if frame is not None and e["deg_first"] <= frame <= e["deg_last"] else outside).append((e, frame))
    for e, frame in inside[:n]:
        check(f"ZT {e['start']} of {e['fly']} -> frame {frame}, inside its deepethogram clip {e['deg_first']}-{e['deg_last']}", True)
    share = len(inside) / max(1, len(inside) + len(outside))
    check(f"rows whose time maps into their clip's frames: {len(inside)} of {len(inside) + len(outside)}", share >= MIN_INSIDE)
    for e, frame in outside:
        print(f"     outside: {e['fly']} ZT {e['start']} -> frame {frame}, clip {e['deg_first']}-{e['deg_last']} "
              f"({frame - e['deg_first']:+d})", flush=True)
    return outside[0][0] if outside else None


def ready_row(base, rows):
    """first row whose clip plays now (nothing encoded: encode false)"""
    for i in range(0, len(rows), 20):
        part = rows[i:i + 20]
        answer = post(base, "/api/clips/status", {"events": [{"fly": e["fly"], "start": e["start"], "end": e["end"]} for e in part],
                                                  "pad": PAD, "encode": False})["events"]
        for e, s in zip(part, answer):
            if s["state"] == "ready":
                return e
    return None


def one(page, base, out, rows, target, off):
    tag = "phone" if page.phone else "desktop"
    page.open("/?tab=leg_movements")
    page.js("localStorage.setItem('fh-legs-source', '\"sample\"'); localStorage.setItem('fh-legs-which', '\"deg_missed\"');"
            f"localStorage.setItem('fh-legs-pad', '{PAD}'); localStorage.setItem('fh-legs-sort', 'null');"
            "localStorage.setItem('fh-legs-advance', 'false'); localStorage.setItem('fh-legs-blind', 'false');"
            "localStorage.setItem('fh-console-open', 'false'); true")
    page.open("/?tab=leg_movements")
    page.wait("document.querySelectorAll('[data-legs-table] tbody tr').length > 0", 60, "queue listed")
    n = page.js("document.querySelectorAll('[data-legs-table] tbody tr').length")
    check(f"{tag}: the table lists the whole queue", n == len(rows), f"{n} of {len(rows)}")
    check(f"{tag}: selection deepethogram bouts missed by the detector",
          page.js("document.querySelector('[data-leg-selection]').selectedOptions[0].textContent")
          == "deepethogram bouts missed by the detector")
    # open the row whose clip is ready
    page.js(f"document.querySelector('[data-legs-row=\"{key(target)}\"]').scrollIntoView({{block: 'center'}}); true")
    page.tap(f"[data-legs-row=\"{key(target)}\"] td:nth-child(3)")
    page.wait(f"document.querySelector('[data-legs-event]')?.dataset.legsEvent === {json.dumps(key(target))}", 20, "row opened")
    line = page.js("document.querySelector('[data-legs-event]').textContent")
    check(f"{tag}: the event line says deepethogram bout, the reason and the clip",
          "deepethogram bout missed by the detector" in line and target["deg_reason"] in line and target["deg_clip"] in line
          and "p —" in line, line)
    note = page.js("document.querySelector('[data-legs-deg-note]')?.textContent || ''")
    check(f"{tag}: no detector trace, said so", "no detector trace" in note, note)
    row = page.js(f"Array.from(document.querySelectorAll('[data-legs-row=\"{key(target)}\"] td')).map((t) => t.textContent)")
    check(f"{tag}: row shows p as —, the leg as both", "—" in row and "both" in row, row)
    # the movie plays at the bout's time
    loc = api(base, f"/api/ethogram/{target['fly']}/locate", zt=target["start"])
    m0, dur = loc["movie_time"], target["end"] - target["start"]
    t = page.wait("(() => { const v = document.querySelector('[data-legs-video]');"
                  " return v && v.readyState >= 2 && v.currentTime > 0 ? v.currentTime : null; })()", 60, "video plays")
    check(f"{tag}: the movie plays the bout (movie s {t:.2f} in [{m0 - PAD - 0.5:.2f}, {m0 + dur + PAD + 0.5:.2f}])",
          m0 - PAD - 0.5 <= t <= m0 + dur + PAD + 0.5)
    page.js("document.querySelector('[data-legs-event]').scrollIntoView({block: 'start'}); window.scrollBy(0, -60); true")
    time.sleep(0.5)
    page.shot(os.path.join(out, f"leg_deg_missed_{tag}.png"))
    check(f"{tag}: no warning on a bout that maps into its clip", not page.js("!!document.querySelector('[data-legs-deg-off]')"))
    if off is not None and not page.phone:
        page.tap(f"[data-legs-row=\"{key(off)}\"] td:nth-child(3)")
        warned = page.wait("document.querySelector('[data-legs-deg-off]')?.textContent", 20, "warning on a bout outside its clip")
        check("desktop: warns when the time maps outside the clip's frames", "outside the clip's frames" in warned, warned)
        page.shot(os.path.join(out, "leg_deg_missed_desktop_outside.png"))
        page.tap(f"[data-legs-row=\"{key(target)}\"] td:nth-child(3)")
        page.wait(f"document.querySelector('[data-legs-event]')?.dataset.legsEvent === {json.dumps(key(target))}", 20, "back")
    # verdict, read back after a reload, cleared
    if page.phone:
        page.tap('[data-legs-verdict="middle"]:not([data-small])')
    else:
        page.key("1", "Digit1", 49)
    time.sleep(1)
    saved = next(r for r in queue(base) if key(r) == key(target))
    check(f"{tag}: verdict saved for the deepethogram bout", saved["verdict"] == "middle", saved["verdict"])
    page.open("/?tab=leg_movements")
    page.wait("document.querySelectorAll('[data-legs-table] tbody tr').length > 0", 60, "queue listed again")
    chip = page.js(f"document.querySelector('[data-legs-row=\"{key(target)}\"] .leg-chip')?.textContent || ''")
    check(f"{tag}: verdict read back after a reload", chip != "", chip)
    if page.phone:
        width = page.js("[document.documentElement.scrollWidth, window.innerWidth]")
        check("phone: no sideways overflow", width[0] <= width[1] + 1, width)
    save(base, target)       # all empty: deleted
    check(f"{tag}: cleared", next(r for r in queue(base) if key(r) == key(target))["verdict"] is None)


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    base, out = sys.argv[1].rstrip("/"), sys.argv[2]
    n_frames = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    os.makedirs(out, exist_ok=True)
    database = api(base, "/api/legs/flies")["database"]
    if os.path.realpath(database).startswith("/flyhostel_data") or "scratch" not in database and "tmp" not in database:
        sys.exit(f"refused: the server's leg_annotations.db ({database}) is not a scratch copy")
    rows = queue(base)
    check("the queue is every row of the file", len(rows) > 0, len(rows))
    check("every row is a deepethogram bout with synthetic id and no p",
          all(r["deg_missed"] and r["event"] >= 900000 and r["p_middle"] is None and r["prediction"] is None for r in rows))
    off = frame_checks(base, rows, n_frames)
    target = ready_row(base, [r for r in rows if not r["verdict"]])
    check("a row with a ready clip", target is not None)
    if target is None:
        sys.exit(1)
    print(f"     row {key(target)} ({target['deg_note']})", flush=True)
    with tempfile.TemporaryDirectory() as work:
        chrome = Chrome(work)
        try:
            chrome.open_page()
            for size, phone in ((DESKTOP, False), (PHONE, True)):
                page = Page(chrome, base, size, phone)
                try:
                    one(page, base, out, rows, target, off)
                except TimeoutError as error:
                    check(f"{'phone' if phone else 'desktop'}: {error}", False)
                    page.shot(os.path.join(out, f"leg_deg_missed_{'phone' if phone else 'desktop'}_timeout.png"))
                    save(base, target)
        finally:
            chrome.close()
    print("FAILED: " + ", ".join(FAILED) if FAILED else "ALL PASSED", flush=True)
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
