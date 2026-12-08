"""Leg movements tab: clips of a fly with a partial movie (movie/PARTIAL) encoded on demand, and events without video stepped over,
in headless Chrome against a SCRATCH server (refused otherwise: encoding writes into the fly's movie folder).

    python tests/browser/leg_clips.py BASE_URL OUTDIR SCRATCH_VIDEOS FLY

SCRATCH_VIDEOS is the scratch server's $FLYHOSTEL_VIDEOS: a copy of the fly's experiment whose motionmapper/<NN>/movie is a copy
(segments may be links) and whose flyhostel/single_animal/<lid>/<chunk>.mp4 are links, one per file. The test removes the link of
the chunk of one event a few places down the queue (put back at the end), so that event has no video.

Opens ?tab=leg_movements on the fly (every event, the selection's order), checks that the first event's chunk was not encoded,
that the tab says it is encoding the clip and then plays it, not grey (pixel spread of the video frame), that the next events'
chunks are encoded ahead (none left missing), steps with → through the events up to the one without video and checks it is
stepped over (the next one opens, "1 without video (skipped)", ⊘ in its row, still unreviewed), that choosing it in the table
says "no video for this event" without moving on. Screenshots in OUTDIR; PASS / FAIL lines, exit 1 on a failure. Run the scratch
server without $VALIDATOR_USERNAME / $VALIDATOR_PASSWORD, with $LEG_MOVEMENTS_DIR and $LEG_ANNOTATIONS_DB of its own."""
import json
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from review_sets import DESKTOP, Page, check, get, FAILED  # noqa: E402
from flight import post  # noqa: E402
from idtrackerai_validator_server.pe_record import Chrome  # noqa: E402

GREY_SPREAD = 4.0     # standard deviation of the pixels of the blank segment ~0


def statuses(base, events, encode=False):
    out = []
    for i in range(0, len(events), 20):
        part = [{"fly": e["fly"], "start": e["start"], "end": e["end"]} for e in events[i:i + 20]]
        out += post(base, "/api/clips/status", {"events": part, "pad": 2, "encode": encode})["events"]
    return out


def spread(page):
    """standard deviation of the gray level of the video's current frame"""
    return page.js("""(() => { const v = document.querySelector('[data-legs-video]');
        if (!v || v.readyState < 2) return null;
        const c = document.createElement('canvas'); c.width = 64; c.height = 64;
        const g = c.getContext('2d'); g.drawImage(v, 0, 0, 64, 64);
        const d = g.getImageData(0, 0, 64, 64).data; let s = 0, s2 = 0, n = 0;
        for (let i = 0; i < d.length; i += 4) { const y = (d[i] + d[i + 1] + d[i + 2]) / 3; s += y; s2 += y * y; n++; }
        const m = s / n; return Math.sqrt(Math.max(0, s2 / n - m * m)); })()""")


def shown(page):
    return page.js("document.querySelector('[data-legs-event]')?.dataset.legsEvent")


def playing(page):
    return page.js("(() => { const v = document.querySelector('[data-legs-video]'); return !!(v && v.readyState >= 2 && !v.paused); })()")


def key(e):
    return f"{e['fly']}|{e['start']}|{e['end']}"


def main():
    if len(sys.argv) < 5:
        sys.exit(__doc__)
    base, out, videos, fly = sys.argv[1].rstrip("/"), sys.argv[2], os.path.realpath(sys.argv[3]), sys.argv[4]
    info = json.loads(get(base, "/api/legs/flies"))
    if info["database"].startswith("/flyhostel_data/") or info["directory"].startswith("/flyhostel_data/"):
        sys.exit(f"refused: {info['database']} / {info['directory']} look like the live ones (run a scratch server)")
    if videos.startswith("/flyhostel_data"):
        sys.exit(f"refused: {videos} is not a scratch copy")
    os.environ["FLYHOSTEL_VIDEOS"] = videos
    from idtrackerai_validator_server import clip_movies as C
    os.makedirs(out, exist_ok=True)

    events = json.loads(get(base, f"/api/legs/events?fly={fly}&which=all"))
    check("events of the fly listed", len(events) > 10, len(events))
    st = statuses(base, events)
    check("the first event's chunk is not encoded yet", st[0]["state"] == "missing", st[0])
    # the event to leave without video: a few places down, its own chunk, not encoded
    chunk_of = [s["chunks"][0] if s.get("chunks") else None for s in st]
    k = next(i for i in range(2, min(len(events) - 1, 25)) if st[i]["state"] == "missing"
             and chunk_of[i] not in chunk_of[:i] + [chunk_of[i + 1]])
    lid = C.local_identities(fly)[chunk_of[k]]
    link = C.source_mp4(fly, chunk_of[k], lid)
    if not os.path.islink(link):
        sys.exit(f"refused: {link} is not a link of the scratch copy")
    target = os.readlink(link)
    os.remove(link)
    print(f"     event {k + 1} (chunk {chunk_of[k]}) left without video: {link} removed", flush=True)
    try:
        with tempfile.TemporaryDirectory() as work:
            chrome = Chrome(work)
            try:
                chrome.open_page()
                page = Page(chrome, base, DESKTOP, False)
                page.open("/?tab=leg_movements")
                page.js(f"localStorage.setItem('fh-legs-source', {json.dumps(json.dumps(fly))});"
                        "localStorage.setItem('fh-legs-which', '\"all\"'); localStorage.setItem('fh-legs-pad', '2');"
                        "localStorage.setItem('fh-legs-sort', 'null'); localStorage.setItem('fh-legs-advance', 'true');"
                        "localStorage.setItem('fh-console-open', 'false'); true")
                t0 = time.time()
                page.open("/?tab=leg_movements")
                page.wait("document.querySelectorAll('[data-legs-table] tbody tr').length > 0", 60, "queue listed")
                check("opens at the first event", shown(page) == key(events[0]), shown(page))
                seen = set()
                while time.time() - t0 < 90 and not playing(page):
                    seen.add(page.js("document.querySelector('[data-clip-state]')?.dataset.clipState || 'none'"))
                    time.sleep(0.1)
                check("says it is encoding the clip first", bool(seen & {"queued", "encoding", "missing"}), sorted(seen))
                check("then plays it", playing(page), f"{time.time() - t0:.1f} s after opening the tab")
                time.sleep(1)
                sp = spread(page)
                check("the clip is not grey", sp is not None and sp > GREY_SPREAD, sp)
                page.shot(os.path.join(out, "leg_clips_first.png"))
                time.sleep(6)
                ahead = statuses(base, events[1:6])
                check("the next events' chunks are encoded ahead", all(s["state"] != "missing" for s in ahead),
                      [s["state"] for s in ahead])
                for i in range(1, k):
                    page.key("ArrowRight", "ArrowRight", 39)
                    page.wait(f"document.querySelector('[data-legs-event]')?.dataset.legsEvent === {json.dumps(key(events[i]))}", 20)
                    page.wait("(() => { const v = document.querySelector('[data-legs-video]'); "
                              "return v && v.readyState >= 2 && !v.paused && !document.querySelector('[data-clip-state]'); })()",
                              60, f"event {i + 1} playing")
                    time.sleep(0.8)
                    sp = spread(page)
                    check(f"event {i + 1} plays, not grey", sp is not None and sp > GREY_SPREAD, sp)
                page.key("ArrowRight", "ArrowRight", 39)
                page.wait(f"document.querySelector('[data-legs-event]')?.dataset.legsEvent === {json.dumps(key(events[k + 1]))}",
                          30, "stepped over")
                check(f"→ from event {k} steps over event {k + 1} (no video) to event {k + 2}", shown(page) == key(events[k + 1]))
                page.wait("!!document.querySelector('[data-legs-no-video]')", 10, "count")
                check("queue line: 1 without video (skipped)",
                      page.js("document.querySelector('[data-legs-no-video]').dataset.legsNoVideo") == "1")
                mark = page.js(f"document.querySelector('[data-legs-row={json.dumps(key(events[k]))}] td').textContent")
                check("⊘ in its row", "⊘" in mark, mark)
                page.wait("(() => { const v = document.querySelector('[data-legs-video]'); "
                          "return v && v.readyState >= 2 && !v.paused && !document.querySelector('[data-clip-state]'); })()",
                          60, "the next one playing")
                page.shot(os.path.join(out, "leg_clips_skipped.png"))
                ev = next(e for e in json.loads(get(base, f"/api/legs/events?fly={fly}&which=all")) if key(e) == key(events[k]))
                check("the event without video stays unreviewed", ev["verdict"] is None, ev["verdict"])
                page.tap(f"[data-legs-row={json.dumps(key(events[k]))}]")
                time.sleep(1.5)
                check("chosen in the table it stays open", shown(page) == key(events[k]), shown(page))
                note = page.js("document.querySelector('[data-clip-state]')?.textContent || ''")
                check("and says there is no video for it", note.startswith("no video for this event"), note)
                page.shot(os.path.join(out, "leg_clips_no_video.png"))
            finally:
                chrome.close()
    finally:
        os.symlink(target, link)
    print("ALL PASS" if not FAILED else f"{len(FAILED)} FAILED: {FAILED}")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
