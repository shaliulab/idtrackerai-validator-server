"""Annotate tab in headless Chrome: Check labels lists a box left beside its fly (label_check.py, kind `beside`) and opens
it as a temporary scene of exactly those frames. On a SCRATCH COPY of FlyHostel3_18X_2026-11-23 chunk 216 with the
annotations as they were at 12:56:21 UTC on 2026-12-19, the integration that wrote 17 on fly 5's fragment 53 from 3049441
to 3053749: box 17 lay on fragment 53 in the saved frames 3048631-3048633 (its fly, fragment 2, further right). Before
this check (v1.41.0) Check labels found nothing in that chunk.

    python tests/browser/annotate_check_beside.py VIDEOS WORKDIR [--from SOURCE_BASEDIR] [--phone]

--from: make the scratch copy first (annotate_carry_newest.make_scratch on chunk 216; refused under /flyhostel_data,
SOURCE only read). Nothing is saved: only frames are opened. Screenshots of the list and of the scene in WORKDIR."""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import annotate_carry_newest as acn  # noqa: E402  (reads VIDEOS WORKDIR [--from] from sys.argv)
from annotate_carry_newest import Page, check, chrome, finish, private_server, to_relpath, EXP, VIDEOS, WORK  # noqa: E402
from annotate_split import PHONE, content  # noqa: E402

acn.CHUNK = 216
AT = 1797684981            # 2026-12-19 12:56:21 UTC: the boxes the integration of 12:56 read
START = 3048606
SCENE = "3048631-3048633"
# results of the check kept apart from the live ones
os.environ["LABEL_CHECK_CACHE"] = os.path.join(WORK, "label_check")
os.environ["LABEL_CHECK_FINE"] = os.path.join(WORK, "label_check_fine.json")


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
            p.wait("document.querySelectorAll('[data-lc-entry]').length > 0 || /nothing/i.test(document.querySelector('.lc-overlay')?.textContent || '')",
                   "Check labels' list", 600)
            entries = p.js("[...document.querySelectorAll('[data-lc-entry]')].map((li) => [li.dataset.lcSig, li.dataset.lcKind, Number(li.dataset.lcEntry), li.dataset.lcScene])")
            print("findings:", entries, flush=True)
            beside = [e for e in entries if e[1] == "beside"]
            check("Check labels lists the box beside its fly", len(beside) == 1, entries)
            sig, _, fn, scene = beside[0]
            check(f"at frame 3048631, its scene the saved frames {SCENE}", fn == 3048631 and scene == SCENE, (fn, scene))
            text = p.js(f"document.querySelector('[data-lc-sig=\"{sig}\"] .lc-what').textContent")
            check("it says which box, where, on which fragment", "The box of fly 17 in frames 3,048,631–3,048,633 is beside its fly" in text
                  and "fragment f53" in text, text)
            flies = p.js(f"[...document.querySelectorAll('[data-lc-sig=\"{sig}\"] .lc-fly')].map((s) => s.textContent)")
            check("flies 17 and 5", flies == ["17", "5"], flies)
            p.js(f"document.querySelector('[data-lc-sig=\"{sig}\"]').scrollIntoView({{block: 'center'}}); true")
            time.sleep(0.5)
            p.shot("check_beside_list")
            p.js(f"document.querySelector('[data-lc-sig=\"{sig}\"] .lc-open').click(); true")
            p.ready(3048631)
            time.sleep(0.8)
            got = p.js("document.querySelector('[data-temp-scene]')?.dataset.tempScene")
            check(f"opens at 3048631 as the temporary scene {SCENE}", got == SCENE, got)
            check("the header names it", "Check labels scene" in p.header(), p.header()[:200])
            if PHONE:
                p.js("document.querySelector('section.bx-view').scrollIntoView(); true")
                time.sleep(0.5)
            p.shot("check_beside_scene")
            seen = [frame(p)] + [step(p, "KeyF") for _ in range(4)]
            check("F walks 3048631-3048633 and stays there", seen[-1] == 3048633 and all(3048631 <= f <= 3048633 for f in seen), seen)
            check("D walks back to 3048631", step(p, "KeyD", n=4) == 3048631)
            p.js("document.querySelector('[data-action=temp-scene-back]').click(); true")
            time.sleep(0.5)
            check("Back to scenes removes the temporary scene", p.js("!document.querySelector('[data-temp-scene]')"))
            if not PHONE:
                over = 0
            else:
                over = p.js("document.documentElement.scrollWidth - document.documentElement.clientWidth")
            check("no sideways scroll", over <= 0, over)
            check("nothing was written to the annotations", content() == before)
        finally:
            c.close()


if __name__ == "__main__":
    if acn.SOURCE:
        acn.make_scratch(acn.SOURCE, VIDEOS, before=AT)
    main()
    finish()
