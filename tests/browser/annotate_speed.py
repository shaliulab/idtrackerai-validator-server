"""Annotate tab in headless Chrome: the boxes come with the image, on a SCRATCH COPY of an experiment (annotate_split.py's
arguments: VIDEOS EXPERIMENT WORKDIR FRAME; refused under /flyhostel_data; FRAME: the scenes used are looked for from there
on). Continuity v2, merged flies split, the chunk of the scenes pre-downloaded. Checks, printing PASS / FAIL lines:
1. stepping and going to the next scene asks the server for no boxes and no image, and they are there in STEP_MS;
2. the database written again, its tracking as it was: after a reload the kept boxes are still used;
3. after a correction the next frame has the boxes the server proposes now in CORRECTED_MS, asked for without frames of
   other scenes, and the rest of the chunk opens from the browser then.
Times are medians, on a computer not overloaded (v1.11.1: 1 passed, 2 seconds to minutes, 3 0.1 to 19 s)."""
import os
import re
import statistics
import time
from urllib.parse import unquote

from annotate_outdated_boxes import QUERY, VIEW, shown
from annotate_save_all_swaps import idle, places, saved, swap_labels
from annotate_split import EXP, FLAT, FRAME, Page, VIDEOS, WORK, check, chrome, finish, get, private_server, to_relpath

STEP_MS, CORRECTED_MS = 150, 500
# when the key is pressed, and when the frame asked for is drawn with its boxes
CLOCK = """window.__press = (key, shift, to) => new Promise((done) => {
  document.activeElement?.blur(); const t = performance.now();
  window.dispatchEvent(new KeyboardEvent('keydown', {key, code: key, shiftKey: shift, bubbles: true}));
  const look = () => { const s = document.querySelector('section.bx-view');
    if (s.dataset.frame === String(to) && s.dataset.ready === '1' && !s.dataset.updating) done([performance.now() - t, s.dataset.boxes]);
    else if (performance.now() - t > 60000) done([60000, 'never']); else requestAnimationFrame(look); };
  requestAnimationFrame(look); }); true"""
KEPT = """new Promise((ok) => { const r = indexedDB.open('fh-annotate-pack'); r.onsuccess = () => { const d = r.result;
  if (!d.objectStoreNames.contains('data')) { ok(0); return; }
  const q = d.transaction('data').objectStore('data').getAllKeys(); q.onsuccess = () => { d.close(); ok(q.result.filter((k) => k.endsWith('|c2s')).length); }; }; })"""


def asked(p):
    """Frames the page asked the server for since the last call: [frames whose boxes a request asked for], images"""
    sent = [unquote(r[1]) for r in p.js("window.__sent.splice(0)")]
    boxes = [[int(x) for x in re.search(r"frames=([\d,]+)", u)[1].split(",")] for u in sent if "/annotate/boxes" in u]
    boxes += [[int(re.search(r"/annotate/frame/(\d+)", u)[1])] for u in sent if "/annotate/frame/" in u]
    return boxes, p.js("performance.getEntriesByType('resource').splice(0).filter((e) => /api\\/frame\\//.test(e.name)).length")


def main():
    db = os.path.join(VIDEOS, to_relpath(EXP), f"{FLAT}.db")
    if os.path.realpath(db).startswith("/flyhostel_data"):
        raise SystemExit("refused: the database is not a copy (its modification time is changed here)")
    was = os.stat(db)
    with private_server(to_relpath(EXP), WORK) as base:
        c = chrome(base)
        p = Page(c, base)
        try:
            info = get(base, "/api/annotate/scenes")
            size, done = info["chunksize"], saved()
            by_chunk = {}
            for s in info["scenes"]:
                if s["start"] >= FRAME and s["length"] >= 20 and s["start"] // size == (s["start"] + s["length"]) // size:
                    by_chunk.setdefault(s["start"] // size, []).append(s)
            chunk = next(k for k in sorted(by_chunk) if len(by_chunk[k]) >= 12 and k not in {fn // size for fn in done})
            scenes = by_chunk[chunk]
            clocks = [s["clock"] / 3600 - 12 for s in scenes]
            p.open(scenes[0]["start"])
            p.js("localStorage.setItem('fh-annotate-continuity', '2'); localStorage.setItem('fh-annotate-split', '1'); localStorage.setItem('fh-annotate-carry', '0'); "
                 f"localStorage.setItem('fh-annotate-scene-zt', JSON.stringify(['{min(clocks) - 1e-5:.6f}', '{max(clocks) + 1e-5:.6f}'])); "
                 "localStorage.setItem('fh-annotate-predownload-open', '1'); localStorage.setItem('fh-annotate-predownload-scope', 'listed'); true")
            p.open(scenes[0]["start"])
            button = "[...document.querySelectorAll('button')].find((b) => /^⇩ (Pre-download|Resume pre)/.test(b.textContent) && !b.disabled)"
            p.wait(f"!!{button}", "pre-download button")
            p.js(f"{button}.click(); true")
            p.wait(KEPT, "the chunk kept", 900)
            time.sleep(2)

            def walk(k, name):
                p.open(scenes[0]["start"])
                for _ in range(120):       # the server has read that the tracking of this chunk is the one the data was made from
                    if next(x for x in get(base, f"/api/annotate/pack?{QUERY}")["chunks"] if x["chunk"] == chunk)["sig"]:
                        break
                    time.sleep(0.5)
                time.sleep(3)
                p.js(CLOCK)
                asked(p)
                times, where, at = [], set(), scenes[0]["start"]
                for shift, n in ((False, 15), (True, 8)):
                    for _ in range(n):
                        at = at + 1 if not shift else next(s["start"] for s in info["scenes"] if s["start"] > at)
                        ms, boxes = p.js(f"window.__press('ArrowRight', {str(shift).lower()}, {at})")
                        times.append(ms)
                        where.add(boxes)
                        time.sleep(0.3)
                here = [fn for q in asked(p)[0] for fn in q if fn // size == chunk]
                # (2: those around the first frame were asked for before that was read)
                check(f"{name}: the boxes from the browser, none asked for", "pack" in where and not here and len(where) <= k, f"{where}, asked for {here[:10]}")
                check(f"   with the image in {STEP_MS} ms", statistics.median(times) <= STEP_MS, f"median {statistics.median(times):.0f} ms, worst {max(times):.0f} ms")

            walk(1, "1. stepping and next scene")
            os.utime(db, (time.time(), time.time()))
            walk(2, "2. the database written again, the tracking as it was")

            times, frames, right = [], [], []
            for s in scenes[2:12:2]:
                at = s["start"] + 5
                p.open(at)
                time.sleep(2)
                p.js(CLOCK)
                names = list(shown(p))
                swap_labels(p, names[0], names[1])
                time.sleep(0.5)
                asked(p)
                times.append(p.js(f"window.__press('Enter', false, {at + 1})")[0])
                got = {k: x for k, x in shown(p).items() if k}      # (boxes without label left out, as places does)
                q = next((q for q in asked(p)[0] if at + 1 in q), [at + 1])
                frames.append(max(abs(fn - at) for fn in q))
                idle(p)
                now = places(get(base, f"/api/annotate/frame/{at + 1}?{QUERY}")["boxes"])
                right.append(at in saved() and set(got) == set(now) and all(abs(got[k] - now[k][0]) <= 1 for k in now))
                if not right[-1]:
                    print(f"frame {at + 1}: saved {at in saved()}, shown {got}, the server's { {k: round(v[0]) for k, v in now.items()} }", flush=True)
            check("3. after a correction the next frame shows what the server proposes now", all(right), right)
            check(f"   in {CORRECTED_MS} ms", statistics.median(times) <= CORRECTED_MS, f"{[round(t) for t in times]} ms")
            check("   asked for without frames of other scenes", max(frames) <= 100, frames)
            last = p.js(f"Number({VIEW}.dataset.frame)")
            kept = """new Promise((ok) => { const r = indexedDB.open('fh-annotate-pack'); r.onsuccess = () => { const d = r.result;
                      const q = d.transaction('data').objectStore('data').getAll(); q.onsuccess = () => { d.close(); ok(q.result.find((x) => x.chunk === %d && x.split)?.sig || null); }; }; })"""
            t0 = time.time()
            while p.js(kept % chunk) != next(x for x in get(base, f"/api/annotate/pack?{QUERY}")["chunks"] if x["chunk"] == chunk)["sig"] and time.time() - t0 < 90:
                time.sleep(0.5)
            check("   the chunk's boxes are made and fetched again by themselves", time.time() - t0 < 90, f"{time.time() - t0:.0f} s")
            time.sleep(1)
            p.js(CLOCK)
            asked(p)
            far = next(s["start"] for s in info["scenes"] if s["start"] > last + 200)
            while last < far:
                last = next(s["start"] for s in info["scenes"] if s["start"] > last)
                ms, boxes = p.js(f"window.__press('ArrowRight', true, {last})")
            check("   the rest of the chunk opens from the browser then", boxes == "pack" or last // size != chunk, f"frame {last}: {boxes}, {ms:.0f} ms")
        finally:
            c.close()
            os.utime(db, ns=(was.st_atime_ns, was.st_mtime_ns))


if __name__ == "__main__":
    main()
    finish()
