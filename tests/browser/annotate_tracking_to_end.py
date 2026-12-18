"""Annotate tab in headless Chrome: "idtrackerai → end" (Shift+T) puts idtrackerai's boxes on every frame after the open
one up to the end of its scene and saves them as one batch; ↶ Undo idtrackerai (or Ctrl+Z) takes it back. On a SCRATCH
COPY of FlyHostel3_18X_2026-11-23 chunk 72 (annotate_carry_newest.make_scratch, with the annotations as they are now):

    python tests/browser/annotate_tracking_to_end.py VIDEOS WORKDIR [--from SOURCE_BASEDIR] [--phone]

--from: make the scratch copy first (refused under /flyhostel_data; SOURCE is only read). Desktop and phone: the scene starting at
1024463 (90 frames, all saved), frame 1024500 open; --phone: the button pressed on a 390 x 844 touch screen. Checks:
1. the confirmation gives the number of frames and of those already saved; Cancel writes nothing;
2. after OK, every frame after the open one to the scene's end holds idtrackerai's boxes (as GET
   /api/annotate/frame/<n>?proposal=tracking gave them before, with labels from frames outside the range), logged as
   "idtrackerai boxes after frame N, batch B"; the open frame and the ones before it unchanged; the strip / next frame
   show the new boxes at once;
3. Ctrl+Z (nothing to undo in the frame) / ↶ Undo idtrackerai puts every frame back as it was.
Screenshots in WORKDIR: before, the confirmation (drawn into the page: headless Chrome shows no dialog), after, a frame
before the open one (unchanged), after the undo."""
import json
import os
import sqlite3
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import annotate_carry_newest as acn  # noqa: E402  (reads VIDEOS WORKDIR [--from] [--phone] from sys.argv)
from annotate_carry_newest import Page, check, chrome, finish, private_server, to_relpath, EXP, VIDEOS, WORK, SIDECAR  # noqa: E402
from annotate_split import PHONE  # noqa: E402

SCENE = (1024463, 90)          # a scene of chunk 72's scene_qc.csv, every frame saved
OPEN = 1024500
# headless Chrome answers window.confirm at once: the dialog is answered with what the test says, and its text kept and
# drawn into the page (a picture of the question asked)
CONFIRM = """window.__confirms = []; window.__answer = false;
window.confirm = (text) => { window.__confirms.push(text); return window.__answer; };"""
SHOW = """(() => { const d = document.createElement('div'); d.id = 'fake-confirm';
  d.style.cssText = 'position:fixed;left:50%;top:18%;transform:translateX(-50%);z-index:99999;max-width:min(560px,92vw);'
    + 'background:#fff;color:#111;border:1px solid #888;border-radius:8px;box-shadow:0 8px 40px rgba(0,0,0,.45);padding:18px 20px;'
    + 'font:14px/1.45 system-ui,sans-serif;white-space:pre-wrap';
  d.textContent = (location.host + ' says\\n\\n') + window.__confirms[window.__confirms.length - 1];
  const b = document.createElement('div'); b.style.cssText = 'text-align:right;margin-top:14px';
  b.innerHTML = '<button style="margin-right:8px">Cancel</button><button style="background:#1a73e8;color:#fff;border:0;padding:6px 14px;border-radius:4px">OK</button>';
  d.appendChild(b); document.body.appendChild(d); return true; })()"""


def sidecar():
    """{frame: (author, updated, [boxes])} of the scratch sidecar"""
    with sqlite3.connect(f"file:{SIDECAR}?mode=ro", uri=True) as con:
        meta = {fn: (a, u) for fn, a, u in con.execute("SELECT frame_number, author, updated FROM frames")}
        boxes = {}
        for fn, *b in con.execute("SELECT frame_number, x0, y0, x1, y1, label FROM boxes ORDER BY frame_number, rowid"):
            boxes.setdefault(fn, []).append(tuple(b))
    return {fn: (*meta[fn], boxes.get(fn, [])) for fn in meta}


def get(base, path):
    with urllib.request.urlopen(base + path, timeout=300) as r:
        return json.loads(r.read())


def main():
    first, last = OPEN + 1, SCENE[0] + SCENE[1] - 1
    with private_server(to_relpath(EXP), WORK) as base:
        c = chrome(base)
        c.send("Page.addScriptToEvaluateOnNewDocument", {"source": CONFIRM})
        p = Page(c, base)
        try:
            p.js("true")
            p.c.send("Page.navigate", {"url": base})
            time.sleep(1)
            p.js("localStorage.setItem('fh-annotate-continuity', '2'); localStorage.setItem('fh-annotate-split', '0'); "
                 "localStorage.setItem('fh-annotate-shortcuts', '1'); true")
            p.open(OPEN)
            time.sleep(1)
            scene = p.js("document.querySelector('section.bx-view header').textContent")
            check(f"frame {OPEN} is in the scene starting at {SCENE[0]}", f"scene {SCENE[0]:,}" in scene, scene[:160])
            before = sidecar()
            in_range = [fn for fn in range(first, last + 1)]
            n_saved = sum(fn in before for fn in in_range)
            # what the button of each frame gives, labels from the frames outside the range: the expected boxes (the
            # frames of the range carry labels in the scratch copy, so the frame just after the open one is compared)
            button = get(base, f"/api/annotate/frame/{first}?proposal=tracking")["boxes"]
            # the button and the in-tab help
            btn = "document.querySelector('[data-action=annotate-tracking-to-end]')"
            p.js(f"{btn}.scrollIntoView({{block: 'center'}}); true")
            time.sleep(0.4)
            check("the button is there and enabled", p.js(f"!!{btn} && !{btn}.disabled"), p.js(f"{btn}?.textContent"))
            check("the shortcut help names Shift+T", p.js("/Shift\\+T: idtrackerai boxes/.test(document.querySelector('#bx-help')?.textContent || '')"))
            p.shot("tracking_to_end_before")
            # 1. Cancel: nothing written
            if PHONE:
                p.js(f"{btn}.click(); true")
            else:
                p.key("T", "KeyT", True)
            p.wait("window.__confirms.length === 1", "the confirmation")
            text = p.js("window.__confirms[0]")
            print("confirmation:", text.replace("\n", " | "), flush=True)
            check("it gives the number of frames", f"the {len(in_range)} frames after frame {OPEN:,} ({first:,}–{last:,}" in text, text[:200])
            check("it gives how many are already saved", f"{n_saved} of them are already saved" in text, text)
            time.sleep(1)
            check("Cancel writes nothing", sidecar() == before)
            p.js(SHOW)
            time.sleep(0.3)
            p.shot("tracking_to_end_confirm")
            p.js("document.getElementById('fake-confirm').remove(); window.__answer = true; true")
            # 2. OK
            p.js(f"{btn}.click(); true")
            p.wait("window.__confirms.length === 2", "the confirmation again")
            p.wait(f"/idtrackerai → end \\(Shift\\+T\\)/.test({btn}.textContent) && !!document.querySelector('[data-action=annotate-tracking-undo]')",
                   "applied", 600)
            p.wait("document.querySelector('section.bx-view').dataset.saving === '0'", "saved", 120)
            time.sleep(1)
            after = sidecar()
            check("the open frame and the frames before it unchanged",
                  all(after.get(fn) == before.get(fn) for fn in range(SCENE[0] - 50, OPEN + 1)))
            written = [fn for fn in in_range if after.get(fn) != before.get(fn)]
            check(f"every frame {first}-{last} written", written == in_range, f"{len(written)} of {len(in_range)}")
            check("nothing after the scene written", all(after.get(fn) == before.get(fn) for fn in range(last + 1, last + 200)))
            got = [tuple(b) for b in after[first][2]]
            want = [tuple(round(float(b[k]), 1) for k in ("x0", "y0", "x1", "y1")) + (b["label"],) for b in button]
            check(f"frame {first} holds idtrackerai's boxes (as its idtrackerai boxes button gave them)", sorted(got) == sorted(want),
                  f"{len(got)} boxes, {len(want)} expected")
            with sqlite3.connect(f"file:{SIDECAR}?mode=ro", uri=True) as con:
                logs = {a for (a,) in con.execute("SELECT author FROM log WHERE frame_number BETWEEN ? AND ? AND t > ?",
                                                  (first, last, time.time() - 600))}
            check("logged as one batch", len(logs) == 1 and f"idtrackerai boxes after frame {OPEN}, batch" in next(iter(logs)), logs)
            p.shot("tracking_to_end_after")
            # the next frame shows the new boxes at once
            p.key("f", "KeyF")
            p.ready(first)
            time.sleep(0.8)
            labels = sorted(r[0].lstrip("⟼↳ ") for r in p.rows() if r)
            check(f"frame {first} shows them", labels == sorted(b["label"] for b in button), labels)
            p.shot("tracking_to_end_next_frame")
            # a frame before the open one: as it was
            p.key("d", "KeyD")
            p.ready(OPEN)
            p.key("d", "KeyD")
            p.ready(OPEN - 1)
            time.sleep(0.8)
            shown = sorted(r[0].lstrip("⟼↳ ") for r in p.rows() if r)
            check(f"frame {OPEN - 1} shows its saved boxes", shown == sorted(b[4] for b in before[OPEN - 1][2]), shown)
            p.shot("tracking_to_end_frame_before")
            # 3. undo: Ctrl+Z with nothing to undo in the frame (desktop), the ↶ button (phone)
            if PHONE:
                p.js("document.querySelector('[data-action=annotate-tracking-undo]').click(); true")
            else:
                p.js("document.activeElement?.blur(); window.dispatchEvent(new KeyboardEvent('keydown', "
                     "{key: 'z', code: 'KeyZ', ctrlKey: true, bubbles: true})); true")
            p.wait("window.__confirms.length === 3", "the undo's confirmation")
            check("the undo asks first", "Undo \"idtrackerai → end\"" in p.js("window.__confirms[2]"))
            p.wait("!document.querySelector('[data-action=annotate-tracking-undo]')", "undone", 120)
            time.sleep(1)
            check("after the undo every frame is as it was", sidecar() == before)
            p.shot("tracking_to_end_undone")
            over = p.js("document.documentElement.scrollWidth - document.documentElement.clientWidth")
            check("no sideways scroll", over <= 0, over)
        finally:
            c.close()


if __name__ == "__main__":
    if acn.SOURCE:
        acn.make_scratch(acn.SOURCE, VIDEOS, before=time.time() + 60)
    main()
    finish()
