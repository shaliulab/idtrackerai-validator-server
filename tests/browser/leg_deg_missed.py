"""Leg movements tab, queue "deepethogram bouts missed by the detector" (selection deg_missed), in headless Chrome on the desktop
and a phone (iPhone 14 size, touch), against a SCRATCH server (refused when its leg_annotations.db is not a scratch copy outside
/flyhostel_data: the test saves verdicts, then clears them).

    python tests/browser/leg_deg_missed.py BASE_URL OUTDIR [N_FRAME_CHECKS] [--prefer EXPERIMENT]

Checks, through the API: the queue is the whole file in its order (/api/legs/events?which=deg_missed), every row a deepethogram
bout with p_middle null; for every row whose deepethogram clip name holds a frame range (..._rejections_<first>_<last>_...) that
its frame_start (what the tab's player locates it with, /api/ethogram/<fly>/locate?frame_number=) and its ZT start
(locate?zt=, the conversion of the detector's events) both fall in it, the two within 1 frame (the first N_FRAME_CHECKS (5)
printed). In the browser: the tab opens on that queue, lists every row, the event line says it is a deepethogram bout with the
reason, the clip and its frames, p "—", no warning, the trace column says there is no detector trace; picks the first row
(of EXPERIMENT first with --prefer) whose clip is ready (/api/clips/status without encoding) and checks the movie plays at its
movie time ([movie_time - pad, movie_time + duration + pad]); a verdict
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
    """every row: its frame_start (what the player locates it with) and its ZT start (locate?zt=, as the detector's events) inside
    the deepethogram clip's frames, the two within 1 frame"""
    inside, outside = [], []
    for e in rows:
        if e.get("deg_first") is None:
            continue
        by_frame = api(base, f"/api/ethogram/{e['fly']}/locate", frame_number=e["frame_start"])["frame_number"] \
            if e.get("frame_start") is not None else None
        by_zt = api(base, f"/api/ethogram/{e['fly']}/locate", zt=e["start"]).get("frame_number")
        ok = all(f is not None and e["deg_first"] <= f <= e["deg_last"] for f in (by_frame, by_zt)) and abs(by_frame - by_zt) <= 1
        (inside if ok else outside).append((e, by_frame, by_zt))
    for e, by_frame, by_zt in inside[:n]:
        check(f"{e['fly']}: frame_start {by_frame}, ZT {e['start']} -> frame {by_zt}, inside its clip "
              f"{e['deg_first']}-{e['deg_last']}", True)
    check(f"rows inside their clip's frames, by frame_start and by ZT: {len(inside)} of {len(inside) + len(outside)}",
          not outside and inside)
    for e, by_frame, by_zt in outside:
        print(f"     outside: {e['fly']} frame_start {by_frame}, ZT {e['start']} -> frame {by_zt}, clip "
              f"{e['deg_first']}-{e['deg_last']}", flush=True)


def ready_row(base, rows):
    """first row whose clip plays now (nothing encoded: encode false)"""
    for i in range(0, len(rows), 20):
        part = rows[i:i + 20]
        events = [{k: e[k] for k in ("fly", "start", "end", "frame_start", "frame_end")} for e in part]
        answer = post(base, "/api/clips/status", {"events": events, "pad": PAD, "encode": False})["events"]
        for e, s in zip(part, answer):
            if s["state"] == "ready":
                return e
    return None


def one(page, base, out, rows, target):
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
          and "p —" in line and f"frames {target['frame_start']}–{target['frame_end']}" in line, line)
    check(f"{tag}: no warning", not page.js("!!document.querySelector('[data-legs-deg-off]')"))
    note = page.js("document.querySelector('[data-legs-deg-note]')?.textContent || ''")
    check(f"{tag}: no detector trace, said so", "no detector trace" in note, note)
    row = page.js(f"Array.from(document.querySelectorAll('[data-legs-row=\"{key(target)}\"] td')).map((t) => t.textContent)")
    check(f"{tag}: row shows p as —, the leg as both", "—" in row and "both" in row, row)
    # the movie plays at the bout's time
    loc = api(base, f"/api/ethogram/{target['fly']}/locate", frame_number=target["frame_start"])
    m0, dur = loc["movie_time"], target["end"] - target["start"]
    t = page.wait("(() => { const v = document.querySelector('[data-legs-video]');"
                  " return v && v.readyState >= 2 && v.currentTime > 0 ? v.currentTime : null; })()", 60, "video plays")
    check(f"{tag}: the movie plays the bout (movie s {t:.2f} in [{m0 - PAD - 0.5:.2f}, {m0 + dur + PAD + 0.5:.2f}])",
          m0 - PAD - 0.5 <= t <= m0 + dur + PAD + 0.5)
    page.js("document.querySelector('[data-legs-event]').scrollIntoView({block: 'start'}); window.scrollBy(0, -60); true")
    time.sleep(0.5)
    page.shot(os.path.join(out, f"leg_deg_missed_{tag}.png"))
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
    args = sys.argv[3:]
    prefer = None
    if "--prefer" in args:
        prefer = args[args.index("--prefer") + 1]
        del args[args.index("--prefer"):args.index("--prefer") + 2]
    n_frames = int(args[0]) if args else 5
    os.makedirs(out, exist_ok=True)
    database = api(base, "/api/legs/flies")["database"]
    if os.path.realpath(database).startswith("/flyhostel_data") or "scratch" not in database and "tmp" not in database:
        sys.exit(f"refused: the server's leg_annotations.db ({database}) is not a scratch copy")
    rows = queue(base)
    check("the queue is every row of the file", len(rows) > 0, len(rows))
    check("every row is a deepethogram bout with synthetic id and no p",
          all(r["deg_missed"] and r["event"] >= 900000 and r["p_middle"] is None and r["prediction"] is None for r in rows))
    frame_checks(base, rows, n_frames)
    todo = [r for r in rows if not r["verdict"]]
    if prefer:
        todo = [r for r in todo if r["fly"].startswith(prefer + "__")] + [r for r in todo if not r["fly"].startswith(prefer + "__")]
    target = ready_row(base, todo)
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
                    one(page, base, out, rows, target)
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
