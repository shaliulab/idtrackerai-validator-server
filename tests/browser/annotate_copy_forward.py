"""Annotate tab in headless Chrome: "Copy region forward" (C) stops at the last frame of the scene. On a scratch copy of
an experiment with scenes (refused under /flyhostel_data; the recording and the database may be links, they are only read):

    python tests/browser/annotate_copy_forward.py VIDEOS EXPERIMENT WORKDIR [--phone]

The test picks a scene followed by at least 12 frames in no scene. Checks:
1. N = 10 three frames before the end: the frames up to the end of the scene are changed, the message says it stopped
   there; Save all writes no frame after the scene;
2. on the last frame of the scene nothing is copied, and the message says why;
3. with room in the scene, the N frames asked; 4. a frame in no scene: the N frames asked, and the message says so.
--phone: a 390 x 844 touch screen, the button instead of the key."""
import os
import re
import sqlite3
import sys
import time
import urllib.request

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if len([a for a in sys.argv[1:] if not a.startswith("--")]) == 3:
    sys.argv.append("0")           # annotate_split reads VIDEOS EXPERIMENT WORKDIR FRAME; the frame is chosen here
from annotate_split import EXP, PHONE, SIDECAR, WORK, Page, check, chrome, finish, get, private_server, to_relpath  # noqa: E402

VIEW = "document.querySelector('section.bx-view')"
FLASH = "(document.querySelector('.bx-flash')?.textContent || '')"


def saved():
    with sqlite3.connect(f"file:{SIDECAR}?mode=ro", uri=True) as con:
        return {fn for (fn,) in con.execute("SELECT frame_number FROM frames")}


def pick(scenes):
    """The first scene of 8 to 60 frames with nothing saved and no other scene over it or in the 12 frames after it"""
    done = saved()
    for s in scenes:
        a, b = s["start"], s["start"] + s["length"] - 1
        if 8 <= s["length"] <= 60 and not done & set(range(a, b + 13)) and not any(
                o is not s and o["start"] <= b + 12 and o["start"] + o["length"] > a for o in scenes):
            return a, b
    sys.exit("no scene to test on")


def main():
    with private_server(to_relpath(EXP), WORK) as base:
        c = chrome(base)
        p = Page(c, base)

        def idle():
            time.sleep(0.4)
            p.wait(f"{VIEW}.dataset.saving === '0'", "saved", 180)
            time.sleep(0.4)

        def copy(fn, n):
            """frame fn open, N = n, the pointer on its first box: C (phone: the button) -> the message"""
            p.js(f"localStorage.setItem('fh-annotate-forward-n', '{n}'); true")
            p.open(fn)
            time.sleep(1)
            p.js(f"{VIEW}.querySelector('.bx-stage canvas').scrollIntoView({{block: 'center'}}); true")
            time.sleep(0.4)
            b = get(base, f"/api/annotate/frame/{fn}")["boxes"][0]
            x, y = (b["x0"] + b["x1"]) / 2, (b["y0"] + b["y1"]) / 2
            w, h = size
            r = p.js("(() => { const r = document.querySelector('.bx-stage canvas').getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; })()")
            fit = min(r[2] / w, r[3] / h)
            at = {"x": r[0] + r[2] / 2 + (x - w / 2) * fit, "y": r[1] + r[3] / 2 + (y - h / 2) * fit}
            c.send("Input.dispatchMouseEvent", {"type": "mouseMoved", **at})
            time.sleep(0.3)
            if PHONE:
                p.js("[...document.querySelectorAll('.bx-forward button')][0].click(); true")
            else:
                p.key("c", "KeyC")
            p.wait(f"/copied into frames|nothing copied/.test({FLASH})", "the message", 60)
            return p.js(FLASH)

        try:
            p.js("true")
            c.send("Page.navigate", {"url": base})
            time.sleep(1)
            first, last = pick(get(base, "/api/annotate/scenes")["scenes"])
            with urllib.request.urlopen(f"{base}/api/frame/{first}", timeout=300) as r:
                size = cv2.imdecode(np.frombuffer(r.read(), np.uint8), cv2.IMREAD_GRAYSCALE).shape[::-1]
            print(f"scene {first}-{last}", flush=True)
            before = saved()

            # 1
            text = copy(last - 3, 10)
            check("stops at the last frame of the scene", f"copied into frames {last - 2}–{last}, the end of the scene (10 asked)" in text, text)
            p.shot("copy_forward_end")
            p.js("document.activeElement?.blur(); window.dispatchEvent(new KeyboardEvent('keydown', "
                 "{key: 's', code: 'KeyS', ctrlKey: true, bubbles: true})); true")
            idle()
            new = saved() - before
            check("Save all writes frames of the scene only", new and all(first <= fn <= last for fn in new), f"{min(new)}-{max(new)}" if new else "none")
            check("the copied frames are saved", set(range(last - 2, last + 1)) <= new, sorted(new)[-5:])

            # 2
            text = copy(last, 10)
            check("nothing copied on the last frame, and why", "nothing copied" in text and "last one of the scene" in text, text)
            unsaved = p.js("document.querySelector('.bx-unsaved')?.textContent || ''")
            check("no frame waits to be saved", not re.search(r"other frame", unsaved), unsaved)

            # 3
            text = copy(first, 2)
            check("room in the scene: the frames asked", f"copied into frames {first + 1}–{first + 2} (" in text, text)

            # 4
            text = copy(last + 5, 3)
            check("in no scene: the frames asked, and said", f"copied into frames {last + 6}–{last + 8} (this frame is in no scene)" in text, text)
            p.shot("copy_forward_no_scene")
        finally:
            c.close()


if __name__ == "__main__":
    main()
    finish()
