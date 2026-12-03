"""Annotate tab in headless Chrome: boxes from before a correction are never shown, saved or copied, on a SCRATCH COPY of
an experiment (annotate_split.py's arguments: VIDEOS EXPERIMENT WORKDIR FRAME; refused under /flyhostel_data; FRAME: any
frame of a scene, the scenes used are looked for from there on). What the page sends is held back DELAY s before it leaves,
as on a slow server: the frames after a corrected one have their old boxes in the browser meanwhile. The annotations
database is read after each way of going on from the correction (1 to 5 saved the old boxes in v1.11.0):
1. Enter, and Enter again at once;                      2. the next frame changed at once, then left;
3. Carry labels, stepping on with the arrow key;        4. Save all at once, Split merged flies off;
5. a region copied forward (C), stepping on.            6. J (always waited).
7. The new boxes, 8. the image cannot be read: said, Retry; 9. the save fails, 10. is never answered (2 min): said, the
correction is kept, Save all writes it.
And: while they are made again the page says so and draws none; the frame then shows what the server proposes now."""
import os
import sqlite3
import time

import yaml

from annotate_save_all_swaps import exchanged, far, flags, frames_of, go_to, idle, places, saved, saved_places, swap_labels
from annotate_split import EXP, FRAME, Page, VIDEOS, WORK, check, chrome, finish, get, private_server, to_relpath
from idtrackerai_validator_server.experiments import to_flat

DELAY = 1.5
QUERY = "continuity=2&split=1"
HOLD = """(() => { const send = XMLHttpRequest.prototype.send; window.__delay = 0; XMLHttpRequest.prototype.send = function (b) {
  if (window.__delay && /annotate\\/(frames|relabel_fragments)/.test(this.__req?.[1] || '')) { setTimeout(() => send.call(this, b), window.__delay); return undefined; } return send.call(this, b); }; })()"""
VIEW = "document.querySelector('section.bx-view')"
ROWS = "[...document.querySelectorAll('.sl-side table tbody tr')].map((r) => r.cells[0].textContent.trim().split(/\\s/)[0])"


def key(p, k, code=None, ctrl=False):
    p.js(f"document.activeElement?.blur(); window.dispatchEvent(new KeyboardEvent('keydown', {{key: '{k}', code: '{code or k}', ctrlKey: {str(ctrl).lower()}, bubbles: true}})); true")


def shown(p):
    """{fly: x} of the boxes table"""
    return dict(p.js("[...document.querySelectorAll('.sl-side table tbody tr')].map((r) => [Number(r.cells[0].textContent.trim().split(/\\s/)[0]), Number(r.cells[3].textContent)])"))


def carry(p, on):
    p.js(f"(() => {{ const i = [...document.querySelectorAll('label')].find((l) => l.textContent === 'Carry labels').querySelector('input'); if (i.checked !== {str(on).lower()}) i.click(); return true; }})()")


def main():
    flat, rel = to_flat(EXP), to_relpath(EXP)
    db = os.path.join(VIDEOS, rel, f"{flat}.db")
    shape = yaml.safe_load(open(os.path.join(VIDEOS, rel, "metadata.yaml")))["__store"]["imgshape"]

    def fragments(lo, hi):
        with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as con:
            out = {}
            for fn, x, y, f in con.execute("SELECT frame_number, x, y, fragment FROM ROI_0 WHERE frame_number BETWEEN ? AND ?", (lo, hi)):
                out.setdefault(fn, {})[f] = (x, y)
            return out

    with private_server(rel, WORK) as base:
        c = chrome(base)
        c.send("Page.addScriptToEvaluateOnNewDocument", {"source": HOLD})
        p = Page(c, base)
        try:
            info = get(base, "/api/annotate/scenes")
            size, done = info["chunksize"], saved()
            chunks = {fn // size for fn in done}
            scenes = [s for s in info["scenes"] if s["start"] >= FRAME and 40 <= s["length"] <= 400 and s["start"] // size not in chunks
                      and s["start"] // size == (s["start"] + s["length"]) // size]

            def good(s, at, n, both_end=False):
                """two flies to exchange at frame `at` and followed for n frames (their idtrackerai fragments going on; both_end:
                two more whose fragments end there, though they are still detected), far from each other, or None"""
                if flags(base, s):
                    return None
                was = {fn: get(base, f"/api/annotate/frame/{fn}?{QUERY}") for fn in range(at, at + n + 1)}
                if any(v["source"] != "continuity2" or v["saved"] for v in was.values()):
                    return None
                where = {fn: places(v["boxes"]) for fn, v in was.items()}
                if any(len(w) != info["n_animals"] for w in where.values()):
                    return None
                frags = fragments(at, at + n)
                fly = {f: min(where[at], key=lambda lab: far(where[at][lab], xy)) for f, xy in frags[at].items()}
                on = [fly[f] for f in frags[at] if all(f in frags[fn] for fn in frags)]
                ends = [fly[f] for f in frags[at] if all(f not in frags[fn] for fn in frags if fn > at)]

                def pair(names):
                    return next(([a, b] for a in names for b in names if a < b and all(far(w[a], w[b]) > 150 for w in where.values())), None)
                one, two = pair(on), pair(ends) if both_end else []
                return (one, two, where, [x for x in on if x not in one]) if one and two is not None else None

            free = iter(scenes)
            used = set()

            def next_scene(both_end=False, first=5):
                for s in free:
                    if s["start"] // size in used:
                        continue
                    if both_end:
                        fr = fragments(s["start"], s["start"] + s["length"] - 1)
                        ats = [fn for fn in range(s["start"] + 3, s["start"] + s["length"] - 10) if len(set(fr.get(fn, {})) - set(fr.get(fn + 1, {}))) >= 2]
                    else:
                        ats = [s["start"] + first]
                    for at in ats[:3]:
                        g = good(s, at, 8, both_end)
                        if g:
                            used.add(s["start"] // size)
                            return s, at, g
                raise SystemExit("no scene left that fits: start from an earlier FRAME")

            def begin(s, at, pairs, carried=False, split=1):
                p.js(f"localStorage.setItem('fh-annotate-continuity', '2'); localStorage.setItem('fh-annotate-split', '{split}'); localStorage.setItem('fh-annotate-carry', '{int(carried)}'); localStorage.removeItem('fh-annotate-skipped'); true")
                p.open(at)
                time.sleep(3)       # the boxes of the frames ahead are in the browser
                p.js(f"window.__delay = {int(DELAY * 1000)}; true")
                for a, b in pairs:
                    swap_labels(p, a, b)

            def right(s, at, pairs, where, least, name):
                """the frames saved after `at` have every pair the other way round than before the correction"""
                p.js("window.__delay = 0; true")
                idle(p)
                now = saved_places(base, sorted(f for f in saved() if at <= f < at + 9 and f // size == at // size))
                wrong = sorted({f for a, b in pairs for f in exchanged(where, now, a, b)[1]})
                check(name, not wrong and len([f for f in now if f > at]) >= least, f"corrected {at}: saved {sorted(now)}" + (f", from before the correction: {wrong}" if wrong else ""))

            p.open(scenes[0]["start"])
            # 1
            s, at, (one, _, where, _) = next_scene()
            begin(s, at, [one])
            key(p, "Enter")
            time.sleep(0.4)
            st = p.js(f"[{VIEW}.dataset.frame, {VIEW}.dataset.updating || '', document.querySelector('.bx-updating')?.textContent || '', {ROWS}.length]")
            check("the next frame says its boxes are being updated and has none", st[0] == str(at + 1) and st[1] == "1" and f"{at:,}" in st[2] and st[3] == 0, st)
            p.shot("updating")
            key(p, "Enter")
            time.sleep(0.2)
            check("Enter there stays and says nothing is saved", p.js(f"{VIEW}.dataset.frame") == str(at + 1) and p.js("document.querySelector('.bx-flash')?.textContent || ''").find("nothing saved") > 0)
            if p.js(f"{VIEW}.dataset.frame") == str(at + 1):
                p.ready(at + 1)
                now = {lab: xy[0] for lab, xy in places(get(base, f"/api/annotate/frame/{at + 1}?{QUERY}")["boxes"]).items()}
                got = shown(p)
                check("then it shows what the server proposes now", set(got) == set(now) and all(abs(got[k] - now[k]) <= 1 for k in now) and exchanged(where, {at + 1: places(get(base, f"/api/annotate/frame/{at + 1}?{QUERY}")["boxes"])}, *one)[0], got)
                key(p, "Enter")
            right(s, at, [one], where, 1, "1. Enter, Enter at once, Enter")

            # 2
            s, at, (one, _, where, rest) = next_scene()
            begin(s, at, [one])
            key(p, "ArrowRight")
            time.sleep(0.4)
            if p.js(f"{VIEW}.dataset.updating") == "1":
                p.ready(at + 1)
            swap_labels(p, rest[0], rest[1])
            key(p, "ArrowRight")
            right(s, at, [one], where, 1, "2. the next frame changed at once")

            # 3
            s, at, (one, two, where, _) = next_scene(both_end=True)
            begin(s, at, [two, one], carried=True)
            for _ in range(4):
                key(p, "ArrowRight")
                time.sleep(0.4)
                p.wait(f"!{VIEW}.dataset.updating", "boxes")
                time.sleep(0.2)
            right(s, at, [one, two], where, 2, "3. Carry labels, stepping on")

            # 4 (the scene's first frame: a frame before it not in the browser yet would make Save all wait for the correction)
            s, at, (one, _, where, _) = next_scene(first=0)
            begin(s, at, [one], split=0)
            key(p, "s", "KeyS", ctrl=True)
            right(s, at, [one], where, 8, "4. Save all at once, split off")
            check("   and the whole scene is saved", set(frames_of(s)) <= saved())

            # 5
            s, at, (one, _, where, rest) = next_scene()
            begin(s, at, [one])
            x, y = where[at][next(f for f in rest if all(far(where[at][f], where[at][o]) > 150 for o in one))]
            r = p.js("(() => { const r = document.querySelector('.bx-stage canvas').getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; })()")
            fit = min(r[2] / shape[1], r[3] / shape[0])
            c.send("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": r[0] + r[2] / 2 + (x - shape[1] / 2) * fit, "y": r[1] + r[3] / 2 + (y - shape[0] / 2) * fit})
            time.sleep(0.3)
            key(p, "c", "KeyC")
            time.sleep(1)
            check("the region is copied forward", "copied into frames" in p.js("document.querySelector('.bx-flash')?.textContent || ''"))
            for _ in range(4):
                key(p, "ArrowRight")
                time.sleep(0.4)
                p.wait(f"!{VIEW}.dataset.updating", "boxes")
                time.sleep(0.2)
            right(s, at, [one], where, 2, "5. a region copied forward, stepping on")

            # 6
            s, at, (one, _, where, _) = next_scene()
            begin(s, at, [one])
            key(p, "j", "KeyJ")
            idle(p)
            time.sleep(1)
            fn = int(p.js(f"{VIEW}.dataset.frame"))
            p.ready(fn)
            now = places(get(base, f"/api/annotate/frame/{fn}?{QUERY}")["boxes"])
            got = shown(p)
            check("6. J: saved, and the frame it opens is up to date", at in saved() and set(got) == set(now) and all(abs(got[k] - now[k][0]) <= 1 for k in now), f"{at} -> {fn}")
            p.js("window.__delay = 0; true")
            idle(p)

            # 7
            block = lambda *urls: c.send("Network.setBlockedURLs", {"urls": list(urls)})
            c.send("Network.enable")
            error = "document.querySelector('.bx-failed')?.textContent || ''"
            flash = "document.querySelector('.bx-flash')?.textContent || ''"
            retry = "document.querySelector('[data-action=annotate-retry]').click(); true"
            s, at, (one, _, where, _) = next_scene()
            begin(s, at, [one])
            p.js("window.__delay = 0; true")
            block("*annotate/frame/*", "*annotate/boxes*")
            key(p, "Enter")
            p.wait(error, "the error")
            check("7. the new boxes cannot be read: said on the frame, none drawn", f"boxes of frame {at + 1:,} could not be read" in p.js(error) and p.js(f"{ROWS}.length") == 0, p.js(error))
            p.shot("boxes_error")
            key(p, "Enter")
            time.sleep(0.3)
            check("   Enter saves nothing there", "Retry" in p.js(flash) and at + 1 not in saved() and at in saved(), p.js(flash))
            block()
            p.js(retry)
            p.ready(at + 1)
            check("   Retry shows them", not p.js(error) and p.js(f"{ROWS}.length") == info["n_animals"])
            key(p, "Enter")
            right(s, at, [one], where, 1, "   up to date, and Enter saves again")

            # 8
            last = max(x["start"] + x["length"] for x in info["scenes"] if x["start"] // size == s["start"] // size)
            out = next(fn for fn in range(s["start"] // size * size + 50, last) if not any(x["start"] - 2 <= fn <= x["start"] + x["length"] + 2 for x in info["scenes"]) and fn not in done)
            p.open(s["start"])
            block("*api/frame/*")
            go_to(p, out, wait=False)
            p.wait(error, "the error")
            check("8. the image cannot be read: said", "Could not read frame" in p.js(error), p.js(error))
            key(p, "Enter")
            time.sleep(0.3)
            check("   Enter saves nothing there", out not in saved(), p.js(flash))
            block()
            p.js(retry)
            p.ready(out)
            check("   Retry shows it", not p.js(error))

            # 9, 10
            for name, fail, again, wait in (("9. the save fails", lambda: block("*annotate/frames*"), block, 30),
                                            ("10. the save is never answered", lambda: c.send("Fetch.enable", {"patterns": [{"urlPattern": "*annotate/frames*"}]}), lambda: c.send("Fetch.disable"), 150)):
                s, at, (one, _, where, _) = next_scene()
                begin(s, at, [one])
                p.js("window.__delay = 0; true")
                fail()
                key(p, "Enter")
                unsaved = "document.querySelector('.bx-unsaved')?.textContent || ''"
                p.wait(f"{flash}.includes('not saved') && {unsaved}", "the failure", wait)
                check(f"{name}: said on the frame, the correction listed as not saved", f"Frame {at} not saved" in p.js(flash) and "1 other frame" in p.js(unsaved), p.js(flash))
                p.ready(at + 1)
                check("   the next frame opens as it follows from what is saved", at not in saved() and not p.js(error))
                p.shot("save_failed")
                again()
                key(p, "s", "KeyS", ctrl=True)
                # (the correction also where a possible swap before it makes the frames after it wait)
                right(s, at, [one], where, 0, "   Save all writes it, and the frames after it (unless they wait for a swap check) as they follow from it")
                check("   nothing left", at in saved() and not p.js(unsaved))
        finally:
            c.close()


if __name__ == "__main__":
    main()
    finish()
