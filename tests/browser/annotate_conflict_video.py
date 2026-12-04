"""Annotate tab in headless Chrome: the video of doubtful scenes, on a SCRATCH COPY of an experiment (annotate_split.py's
arguments: VIDEOS EXPERIMENT WORKDIR FRAME [--phone]; refused under /flyhostel_data). FRAME: a saved one. The copy has doubtful
places in its saved labels or its tables (FlyHostel3_12X_2026-11-10_17-00-00 with its annotations and database of before
2026-12-02). A video kept in WORKDIR/conflict_video by an earlier run (the desktop's, for --phone) is watched as it is: only
without one is a video made (3 scenes, some minutes). What it changes (a frame saved, so that the video is outdated) is
undone at the end. PASS / FAIL lines; screenshots in WORKDIR."""
import glob
import json
import os
import sqlite3
import sys
import time

WORK = os.path.abspath([a for a in sys.argv[1:] if not a.startswith("--")][2])
os.environ.update(LABEL_CHECK_FINE=os.path.join(WORK, "fine.json"), LABEL_CHECK_CACHE=os.path.join(WORK, "label_check"),
                  CONFLICT_VIDEO_CACHE=os.path.join(WORK, "conflict_video"))
if os.path.exists(os.environ["LABEL_CHECK_FINE"]):
    os.remove(os.environ["LABEL_CHECK_FINE"])

from annotate_split import FLAT, FRAME, PHONE, SIDECAR, EXP, Page, check, chrome, content, finish, get, private_server, to_relpath  # noqa: E402

D = "document.querySelector('[data-conflict-video]')"
V = f"{D}.querySelector('video')"


def press(p, action):
    p.js(f"document.querySelector('[data-action=\"{action}\"]').click(); true")


def fill(p, what, value):
    p.js("(() => { const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;"
         f" const i = {D}.querySelector('[data-conflict={what}]'); set.call(i, '{value}'); i.dispatchEvent(new Event('input', {{bubbles: true}})); }})(); true")
    time.sleep(0.2)


def text(p, what):
    return p.js(f"{D}.querySelector('[data-conflict={what}]')?.textContent || ''")


def opened(p):
    press(p, "conflict-video")
    p.wait(f"['ready', 'running'].includes({D}?.dataset.conflictVideo)", "dialog", 60)
    time.sleep(0.5)


def work_left():
    return glob.glob(os.path.join(WORK, "conflict_video", ".work*"))


def make(p):
    expected = text(p, "expected")
    check("the length is said before starting", "About" in expected and "of video" in expected and "ready in" in expected, expected)
    fill(p, "scenes", 10)
    check("and follows the number of scenes", text(p, "expected") != expected, text(p, "expected"))
    fill(p, "zt-start", 5)
    fill(p, "zt-end", 4)
    check("a range that ends before it starts cannot be made", p.js(f"{D}.querySelector('[data-action=conflict-make]').disabled"))
    fill(p, "zt-start", "")
    fill(p, "zt-end", "")
    fill(p, "scenes", 3)
    check("nothing runs by itself", not work_left() and p.js("fetch('/api/jobs').then((r) => r.json()).then((d) => !JSON.stringify(d).includes('doubtful'))"))
    p.shot("cv_before")
    press(p, "conflict-make")
    p.wait(f"{D}.dataset.conflictVideo === 'running' && [...{D}.querySelectorAll('progress')].some((x) => x.value > 0)", "progress", 300)
    p.shot("cv_making")
    press(p, "conflict-stop")
    p.wait(f"{D}.dataset.conflictVideo === 'ready'", "stopped", 40)
    check("stopped: nothing left", not work_left() and not p.js(f"!!{V}"))
    press(p, "conflict-make")
    p.wait(f"{D}.dataset.conflictVideo === 'running'", "running", 60)
    p.js(f"{D}.querySelector('[aria-label=Close]').click(); true")
    opened(p)
    check("it goes on when the dialog is closed", p.js(f"{D}.dataset.conflictVideo") == "running")
    t0 = time.time()
    p.wait(f"{D}.dataset.conflictVideo === 'ready' && !!{V}", "made", 2400)
    check("made", True, f"{time.time() - t0:.0f} s")


def main():
    with private_server(to_relpath(EXP), WORK) as base:
        c = chrome(base)
        p = Page(c, base)
        try:
            p.open(FRAME)
            before = content()
            opened(p)
            if not p.js(f"!!{V}"):
                make(p)
            check("only read", content() == before)
            p.wait(f"{V}.readyState >= 1", "metadata", 60)
            listed = get(base, f"/api/annotate/conflict_video?experiment={FLAT}")["videos"][0]
            scenes = listed["scenes"]
            rows = p.js(f"[...{D}.querySelectorAll('[data-cv-scene]')].map((r) => Number(r.dataset.cvFrame))")
            check("the scenes beside it, worst first", rows == [s["frame"] for s in scenes], rows)
            check("as long as it says", abs(p.js(f"{V}.duration") - listed["seconds"]) < 0.3, listed["seconds"])
            check("up to date", not text(p, "outdated"))
            # a click on a scene goes there
            p.js(f"{D}.querySelector('[data-cv-scene=\"2\"] .cv-play').click(); true")
            p.wait(f"!{V}.paused && {V}.currentTime > {scenes[1]['start'] + 0.3}", "playing", 60)
            t = p.js(f"{V}.currentTime")
            check("a click plays its scene", scenes[1]["start"] < t < scenes[1]["end"] and p.js(f"{D}.querySelector('.cv-on').dataset.cvScene") == "2", t)
            press(p, "conflict-next")
            p.wait(f"{V}.currentTime > {scenes[2]['start']}", "next", 60)
            check("Next scene", p.js(f"{D}.querySelector('.cv-on').dataset.cvScene") == "3")
            press(p, "conflict-previous")
            p.wait(f"{V}.currentTime < {scenes[1]['end']}", "previous", 60)
            p.js(f"{V}.pause(); {V}.currentTime = {scenes[1]['moment']}; true")
            p.wait(f"!{V}.seeking && {V}.readyState >= 2", "seek", 60)
            time.sleep(0.7)
            p.shot("cv_watch")
            p.js("document.documentElement.dataset.theme = 'dark'; true")
            p.shot("cv_watch_dark")
            p.js("document.documentElement.dataset.theme = 'light'; true")
            check("no sideways scroll", p.js(f"document.documentElement.scrollWidth <= document.documentElement.clientWidth && {D}.querySelector('.cv-body').scrollWidth <= {D}.querySelector('.cv-body').clientWidth"))
            if PHONE:
                small = p.js(f"[...{D}.querySelectorAll('button, a')].map((b) => [b.textContent.slice(0, 20), Math.round(b.getBoundingClientRect().height)]).filter(([, h]) => h < 36)")
                check("tap targets", not small, small)
                r = p.js(f"(() => {{ const r = {V}.getBoundingClientRect(); return [r.left, r.right, r.top, r.bottom]; }})()")
                check("the player fits the screen", r[0] >= 0 and r[1] <= 390 and r[3] - r[2] > 150, r)
                p.js(f"{D}.querySelector('[data-cv-scene=\"3\"]').scrollIntoView({{block: 'end'}}); true")
                time.sleep(0.4)
                r = p.js(f"(() => {{ const r = {V}.getBoundingClientRect(); return [r.top, r.bottom]; }})()")
                check("and stays in view while the list is read", r[1] > 100 and r[0] < 844 / 2, r)
                p.shot("cv_list")
            # the download is the file
            link = p.js(f"{D}.querySelector('[data-action=conflict-download]').href")
            head = p.js(f"fetch('{link}').then(async (r) => [r.headers.get('content-disposition'), (await r.blob()).size])")
            check("download", "attachment" in (head[0] or "") and FLAT in head[0] and head[1] == listed["bytes"], head)
            # fine: kept, as Check labels' marks
            p.js(f"{D}.querySelector('[data-cv-scene=\"2\"] [data-action=conflict-fine]').click(); true")
            time.sleep(0.7)
            check("fine is kept", get(base, f"/api/annotate/conflict_video?experiment={FLAT}")["videos"][0]["scenes"][1]["fine"])
            p.js(f"{D}.querySelector('[data-cv-scene=\"2\"] [data-action=conflict-fine]').click(); true")
            time.sleep(0.7)
            check("and taken back", not get(base, f"/api/annotate/conflict_video?experiment={FLAT}")["videos"][0]["scenes"][1]["fine"])
            # its frame in Annotate, and back to where the video was
            t = p.js(f"{V}.currentTime")
            p.js(f"{D}.querySelector('[data-cv-scene=\"2\"] [data-action=conflict-open]').click(); true")
            p.ready(scenes[1]["frame"])
            check("the link opens its frame", p.js(f"!{D}"), scenes[1]["frame"])
            p.shot("cv_frame")
            check("still only read", content() == before)
            opened(p)
            p.wait(f"!!{V} && {V}.readyState >= 1 && Math.abs({V}.currentTime - {t}) < 0.5", "where it was", 60)
            check("opened again where it was", True, round(t, 2))
            # a frame saved: outdated
            n = scenes[1]["frame"]
            url = f"/api/annotate/frame/{n}"
            old = get(base, url)
            boxes = [{k: b.get(k) for k in ("x0", "y0", "x1", "y1", "label", "track")} for b in old["boxes"]]
            post = "fetch('%s', {method: '%s', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(%s)}).then((r) => r.status)"
            try:
                check("a frame saved", p.js(post % (url, "POST", json.dumps({"experiment": FLAT, "boxes": boxes}))) == 200)
                p.js(f"{D}.querySelector('[aria-label=Close]').click(); true")
                opened(p)
                p.wait(f"!!{D}.querySelector('[data-conflict=outdated]')", "outdated", 30)
                check("then it is outdated, and that scene", "saved" in text(p, "outdated") and p.js(f"!!{D}.querySelector('[data-cv-scene=\"2\"] .cv-changed')"), text(p, "outdated"))
                p.shot("cv_outdated")
            finally:
                undo(before)
            check("as before again", {k: v for k, v in content().items() if k != "sqlite_sequence"} == {k: v for k, v in before.items() if k != "sqlite_sequence"})
            p.c.send("Input.dispatchKeyEvent", {"type": "keyDown", "key": "Escape", "code": "Escape"})
            time.sleep(0.4)
            check("Esc closes", p.js(f"!{D}"))
        finally:
            c.close()
    finish()


def undo(before):
    """The scratch copy's annotations as they were"""
    with sqlite3.connect(SIDECAR) as con:
        for table in ("boxes", "frames", "log"):
            con.execute(f"DELETE FROM {table}")
            if before[table]:
                con.executemany(f"INSERT INTO {table} VALUES ({', '.join('?' * len(before[table][0]))})", before[table])


if __name__ == "__main__":
    main()
