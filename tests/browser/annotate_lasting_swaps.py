"""Annotate tab in headless Chrome: the search for lasting identity swaps (lasting_swaps.py) in the panel of the validated
tables, and its suspects in the Review clips tab, on a SCRATCH COPY of an experiment with validated tables
(annotate_split.py's arguments: VIDEOS EXPERIMENT WORKDIR FRAME [--phone] [--expect F1,F2]; refused under /flyhostel_data).

    python tests/browser/annotate_lasting_swaps.py VIDEOS EXPERIMENT WORKDIR FRAME --expect 2154635

E.g. the copy of FlyHostel3_3X_2026-07-14_15-00-00 made before its correction (swap 12 of the swap scan of 2026-12), its
chunk videos linked. Checks (PASS / FAIL lines; screenshots in WORKDIR; review sets and clips go to WORKDIR too):
1. the panel shows "not searched yet" and the button; pressing it searches (job), then lists the suspects, or says none was found (--expect: their
   frames), a row opens its frame;
2. the database is not written (size and time unchanged);
3. "Review N in Review clips" opens the Review clips tab on the set lasting_<flat>, its first clip is made and plays."""
import os
import sys
import time

WORK_ = os.path.abspath([a for a in sys.argv[1:] if not a.startswith("--")][2])
os.environ["REVIEW_SETS"] = os.path.join(WORK_, "review_sets")         # before the server starts (read by lab_paths)
os.environ["REVIEW_CLIP_CACHE"] = os.path.join(WORK_, "review_clips")

from annotate_split import FLAT, PHONE, VIDEOS, EXP, FRAME, Page, check, chrome, finish, private_server, to_relpath  # noqa: E402

PANEL = "document.querySelector('[data-panel=last-integration]')"
LASTING = "document.querySelector('.bx-lasting')"
EXPECT = []
if "--expect" in sys.argv:
    EXPECT = [int(x) for x in sys.argv[sys.argv.index("--expect") + 1].split(",")]
DB = os.path.join(VIDEOS, to_relpath(EXP), FLAT + ".db")


def shot_panel(p, name):
    import base64
    r = p.js(f"(() => {{ {PANEL}.scrollIntoView(); const r = {PANEL}.getBoundingClientRect(); return [r.x + window.scrollX, r.y + window.scrollY, r.width, r.height]; }})()")
    data = p.c.send("Page.captureScreenshot", {"format": "png", "clip": {"x": r[0], "y": r[1], "width": r[2], "height": r[3], "scale": 2}})
    path = os.path.join(WORK_, name + ("_phone" if PHONE else "") + ".png")
    with open(path, "wb") as handle:
        handle.write(base64.b64decode(data["data"]))
    print("screenshot", path, flush=True)


def main():
    if os.path.realpath(DB).startswith("/flyhostel_data"):
        sys.exit("refused: the database resolves under /flyhostel_data")
    st = os.stat(DB)
    with private_server(to_relpath(EXP), WORK_) as base:
        c = chrome(base)
        p = Page(c, base)
        try:
            p.open(FRAME)
            p.wait(f"!!{LASTING}", "panel of the validated tables")
            p.js(f"{PANEL}.open = true; true")
            state = p.js(f"{LASTING}.dataset.lasting")
            check("not searched yet, or a kept result", state in ("not-searched", "none", "found"), state)
            if state == "not-searched":
                shot_panel(p, "lasting_not_searched")
            t0 = time.time()
            p.js("document.querySelector('[data-action=lasting-search]').click(); true")
            p.wait(f"{LASTING}?.dataset.lasting === 'searching'", "searching", 30)
            p.shot("lasting_searching")
            p.wait(f"['found', 'none'].includes({LASTING}?.dataset.lasting)", "search done", 1800)
            took = time.time() - t0
            rows = p.js(f"[...{LASTING}.querySelectorAll('[data-lasting-row]')].map((r) => [r.dataset.lastingRow, r.textContent])")
            print(f"search took {took:.0f} s in the browser", flush=True)
            found = [int(r[0].split("_")[0]) for r in rows]
            if EXPECT:
                check("the known swaps listed", all(f in found for f in EXPECT), rows)
            if rows:
                check("rows say flies, ZT, length and score", all("flies" in t and "ZT" in t and "score" in t for _, t in rows), rows)
                check("summary of the panel", "suspected lasting swap" in p.js(f"{PANEL}.querySelector('summary').textContent"),
                      p.js(f"{PANEL}.querySelector('summary').textContent"))
            else:    # none found (a corrected experiment): said so, no review button
                said = p.js(f"{LASTING}.querySelector('[data-check=lasting]').textContent")
                check("none found: said so", p.js(f"{LASTING}.dataset.lasting") == "none" and "No lasting swap found" in said, said)
                check("none found: no review button", not p.js("!!document.querySelector('[data-action=lasting-review]')"))
            st2 = os.stat(DB)
            check("database not written", (st.st_size, st.st_mtime_ns) == (st2.st_size, st2.st_mtime_ns))
            p.shot("lasting_found")
            shot_panel(p, "lasting_panel")
            if rows:
                p.js(f"{LASTING}.querySelector('[data-lasting-row]').click(); true")
                p.ready(found[0])
                check("a row opens its frame", True)
                p.js("document.querySelector('[data-action=lasting-review]').click(); true")
                p.wait(f"document.querySelector('[data-rv-current]')?.dataset.rvCurrent === {rows[0][0]!r}", "review item", 60)
                check("Review clips opened on the set's first item", True)
                p.wait("(() => { const v = document.querySelector('[data-rv-video]'); return v && v.readyState >= 2; })()", "clip", 900)
                p.js("(() => { const v = document.querySelector('[data-rv-video]'); v.pause(); v.currentTime = 5.5; return true; })()")
                time.sleep(1.5)
                check("the clip plays", True)
                p.shot("lasting_review_clip")
                p.js("(() => { document.querySelector('[data-rv-video]').currentTime = 1.0; return true; })()")
                time.sleep(1.0)
                p.shot("lasting_review_card")
        finally:
            c.close()


if __name__ == "__main__":
    main()
    finish()
