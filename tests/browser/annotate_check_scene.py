"""Annotate tab in headless Chrome: a Check labels finding opens as a temporary scene of exactly its flagged frames (the
saved frames from the change to its last wrong frame, tempScene.js: 1024553-1024557, 1027051-1027052), F / D step inside it and stop at its ends, Shift+F / Shift+D go
to its last / first frame, and "Back to scenes" gives F / D back to the scenes of the list. On a SCRATCH COPY of
FlyHostel3_18X_2026-11-23 chunk 72 with the annotations as they were at 23:45 UTC on 2026-12-17, after the Save all that
left Check labels' findings there (1027052: the walking fly with 18):

    python tests/browser/annotate_check_scene.py VIDEOS WORKDIR [--from SOURCE_BASEDIR]

--from: make the scratch copy first (annotate_carry_newest.make_scratch; refused under /flyhostel_data, SOURCE only read).
Nothing is saved: only frames are opened. Screenshot of the first finding's scene in WORKDIR."""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import annotate_carry_newest as acn  # noqa: E402  (reads VIDEOS WORKDIR [--from] from sys.argv)
from annotate_carry_newest import Page, check, chrome, finish, private_server, to_relpath, EXP, VIDEOS, WORK  # noqa: E402
from annotate_split import content  # noqa: E402

AFTER = 1797551100         # 2026-12-17 23:45:00 UTC: the bad Save all done, the corrections not yet
START = 1024538


def frame(p):
    return int(p.js("document.querySelector('section.bx-view').dataset.frame"))


def step(p, code, shift=False, n=1):
    for _ in range(n):
        p.key(code[-1].lower(), code, shift)
        time.sleep(0.35)
    time.sleep(0.4)
    return frame(p)


def main():
    with private_server(to_relpath(EXP), WORK) as base:
        c = chrome(base)
        p = Page(c, base)
        try:
            p.js("true")
            p.c.send("Page.navigate", {"url": base})
            time.sleep(1)
            p.js("localStorage.setItem('fh-annotate-continuity', '2'); localStorage.setItem('fh-annotate-split', '0'); true")
            p.open(START)
            before = content()
            p.js("document.querySelector('[data-action=label-check]').click(); true")
            p.wait("document.querySelectorAll('[data-lc-entry]').length > 0 || /Nothing to look at|nothing/i.test(document.querySelector('.lc-overlay')?.textContent || '')",
                   "Check labels' list", 300)
            entries = p.js("[...document.querySelectorAll('[data-lc-entry]')].map((li) => [li.dataset.lcSig, Number(li.dataset.lcEntry), li.dataset.lcScene])")
            print("findings:", entries, flush=True)
            check("Check labels lists findings in chunk 72", len(entries) > 0, entries)
            scenes = {e[1]: e[2] for e in entries}
            check("the finding at 1024553 is the saved frames 1024553-1024557", scenes.get(1024553) == "1024553-1024557", scenes)
            check("the finding at 1027051 is the saved frames 1027051-1027052", scenes.get(1027051) == "1027051-1027052", scenes)
            for n, (sig, fn, scene) in enumerate(entries[:3]):
                a, b = map(int, scene.split("-"))
                if n:      # back in the list, then the next one
                    p.js("document.querySelector('[data-action=label-check-back]').click(); true")
                    p.wait(f"!!document.querySelector('[data-lc-sig=\"{sig}\"] .lc-open')", "the list again", 300)
                    check(f"{scene}: the list again leaves the temporary scene", p.js("!document.querySelector('[data-temp-scene]')"))
                p.js(f"document.querySelector('[data-lc-sig=\"{sig}\"] .lc-open').click(); true")
                p.ready(a)
                time.sleep(0.6)
                got = p.js("document.querySelector('[data-temp-scene]')?.dataset.tempScene")
                check(f"finding at {fn}: opens at its first frame {a}, the temporary scene {scene}", got == scene, got)
                check(f"{scene}: the header names it", "Check labels scene" in p.header(), p.header()[:200])
                if n == 0:
                    p.shot("check_scene_open")
                seen = [frame(p)]
                for _ in range(b - frame(p) + 2):          # F past its end
                    seen.append(step(p, "KeyF"))
                check(f"{scene}: F walks to {b} and stays there", seen[-1] == b and all(a <= f <= b for f in seen), seen)
                seen = [step(p, "KeyD", n=b - a + 2)]
                check(f"{scene}: D walks back to {a} and stays there", seen[-1] == a, seen)
                check(f"{scene}: Shift+F opens its last frame", step(p, "KeyF", True) == b)
                check(f"{scene}: Shift+D opens its first frame", step(p, "KeyD", True) == a)
                p.ready(a)
            # Back to scenes: F / D walk the list's scenes again
            p.js("document.querySelector('[data-action=temp-scene-back]').click(); true")
            time.sleep(0.5)
            check("Back to scenes removes the temporary scene", p.js("!document.querySelector('[data-temp-scene]')"))
            check("the header no longer names it", "Check labels scene" not in p.header())
            last = entries[min(2, len(entries) - 1)][2]
            a, b = map(int, last.split("-"))
            here = frame(p)
            moved = step(p, "KeyD")
            check(f"after Back to scenes, D leaves {a}-{b} (from {here})", moved != here and not (a <= moved <= b and moved >= here), moved)
            p.shot("check_scene_back")
            check("nothing was written to the annotations", content() == before)
        finally:
            c.close()


if __name__ == "__main__":
    if acn.SOURCE:
        acn.make_scratch(acn.SOURCE, VIDEOS, before=AFTER)
    main()
    finish()
