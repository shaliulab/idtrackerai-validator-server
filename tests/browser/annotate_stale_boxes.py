"""Annotate tab in headless Chrome: "Boxes left behind by their flies" (stale_boxes.py) on a scratch copy of an experiment
whose annotations hold such a stretch (refused under /flyhostel_data; the recording and the database may be links, they
are only read; the copy of the annotations is written):

    python tests/browser/annotate_stale_boxes.py VIDEOS EXPERIMENT WORKDIR [--phone]

On the longest stretch; checks:
1. the line above the scenes gives the server's stretches and frames; Repair... opens the dialog on the first one;
2. Preview is off until both end frames are ticked; giving a fly another name in one of them only keeps it off and says why;
3. the preview shows every frame that would change, steps and plays; it writes nothing, nor does "Do not change anything";
4. Accept writes exactly the frames of the preview (their other labels as they were) and the stretch leaves the list;
5. one press of Undo puts the whole stretch back: boxes, authors and times as before;
6. an end frame opens in the editor, and the ticks are still there when the dialog is opened again."""
import json
import os
import sqlite3
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if len([a for a in sys.argv[1:] if not a.startswith("--")]) == 3:
    sys.argv.append("0")           # annotate_split reads VIDEOS EXPERIMENT WORKDIR FRAME; no frame is needed here
from annotate_split import EXP, SIDECAR, VIDEOS, WORK, Page, check, chrome, content, finish, get, private_server, to_relpath  # noqa: E402

# the annotations are written: they must be a copy inside VIDEOS (FlyHostel<N> under /flyhostel_data are links to other drives,
# so the path alone does not say)
if os.path.commonpath([os.path.realpath(SIDECAR), os.path.realpath(VIDEOS)]) != os.path.realpath(VIDEOS):
    sys.exit("refused: the annotations are not a copy inside VIDEOS")
DIALOG = "document.querySelector('[data-stale-dialog]')"
BOXES = "SELECT * FROM boxes ORDER BY frame_number, label, track, x0, y0, x1, y1"
FRAMES = "SELECT * FROM frames ORDER BY frame_number"


def saved():
    """(boxes per frame without their row ids, frames) of the sidecar"""
    with sqlite3.connect(f"file:{SIDECAR}?mode=ro", uri=True) as con:
        con.row_factory = sqlite3.Row
        boxes = {}
        for r in con.execute(BOXES):
            boxes.setdefault(r["frame_number"], []).append({k: r[k] for k in r.keys() if k != "id"})
        return boxes, [tuple(r) for r in con.execute(FRAMES)]


def find(base):
    """Every stretch of the experiment (the server answers a part of the chunks at a time)"""
    out, start = [], None
    while True:
        r = get(base, "/api/annotate/stale_boxes" + ("" if start is None else f"?start={start}"))
        out += r["stretches"]
        start = r["next"]
        if start is None:
            return sorted(out, key=lambda x: x["first"])


def main():
    with private_server(to_relpath(EXP), WORK) as base:
        c = chrome(base)
        p = Page(c, base)

        def click(action):
            p.js(f"(() => {{ const b = document.querySelector('[data-action={action}]'); b.scrollIntoView({{block: 'center'}}); b.click(); }})(); true")

        def shown(selector, what, timeout=120):
            return p.wait(f"!!document.querySelector({json.dumps(selector)})", what, timeout)

        def value(code):
            return p.js(f"(() => {{ {code} }})()")

        def choose():
            """the longest stretch, picked in the list"""
            if len(stretches) > 1:
                p.js(f"document.querySelector('[data-stale-row=\"{x['first']}\"]').click(); true")
            shown(f"[data-stale-stretch='{x['first']}']", "the stretch picked")

        def tick(which):
            """the box of an end frame ticked by hand, once its picture is there"""
            p.wait(f"document.querySelector('[data-stale-end=\"{which}\"] [data-stale-view]')?.dataset.ready === '1'", "the end frame's picture")
            click(f"stale-check-{which}")
            time.sleep(0.2)

        def preview_off():
            return p.js("document.querySelector('[data-action=stale-preview]').disabled")

        def why():
            return p.js("document.querySelector('[data-stale-why]').dataset.staleWhy")

        def drawn(select):
            """the canvas holds a picture (not one colour)"""
            return value(f"const v = document.querySelector({json.dumps(select)}); const c = v.querySelector('canvas'); if (v.dataset.ready !== '1' || !c.width) return false;"
                         "const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; let a = 255, b = 0;"
                         "for (let i = 0; i < d.length; i += 40) { a = Math.min(a, d[i]); b = Math.max(b, d[i]); } return b - a > 60;")

        def pick(which, i, label):
            value(f"const s = document.querySelector('[data-stale-name=\"{which}-{i}\"]'); if (!s) return false;"
                  f"Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set.call(s, '{label}');"
                  "s.dispatchEvent(new Event('change', {bubbles: true})); return true;")
            time.sleep(0.2)

        try:
            p.js("true")
            c.send("Page.navigate", {"url": base})
            time.sleep(1)
            stretches = find(base)
            if not stretches:
                sys.exit("no box left behind in this copy: nothing to test on")
            x = max(stretches, key=lambda s: s["frames"])
            print(f"{len(stretches)} stretches, the longest {x['first']}-{x['last']} boxes {x['labels']}, ends {[(e['frame'], e['kind']) for e in x['ends']]}", flush=True)
            before, everything = saved(), content()

            # 1
            p.open(x["start"])
            shown("[data-stale-line]", "the line")
            p.wait(f"document.querySelector('[data-stale-line]').dataset.staleLine === '{len(stretches)}'", "every stretch", 180)
            check("the line gives the frames", p.js("document.querySelector('[data-stale-line]').dataset.staleFrames") == str(sum(s["frames"] for s in stretches)),
                  p.js("document.querySelector('[data-stale-line]').textContent"))
            p.js("document.querySelector('[data-stale-line]').scrollIntoView({block: 'center'}); true")
            p.shot("stale_line")
            click("stale-open")
            shown("[data-stale-stretch]", "the dialog")
            check("Repair… opens the first stretch", p.js(f"{DIALOG}.querySelector('[data-stale-stretch]').dataset.staleStretch") == str(stretches[0]["first"]))
            choose()

            # 2
            check("Preview is off before the frames are checked", preview_off(), why())
            tick(0)
            check("one frame checked is not enough", preview_off() and why(), why())
            p.shot("stale_ends")
            check("both end frames are drawn", all(drawn(f"[data-stale-end='{i}'] [data-stale-view]") for i in (0, 1)))
            tick(1)
            check("both checked: Preview is on", not preview_off(), why())
            free = [i for i, e in enumerate(x["ends"]) if e["kind"] != "saved"]
            one = next((i for i in free if x["ends"][1 - i]["kind"] == "saved"), None)
            if one is not None:
                f = x["ends"][one]["flies"][0]
                other = next(str(k) for k in range(1, 100) if str(k) not in x["labels"])
                pick(one, 0, other)
                p.js(f"(() => {{ const b = document.querySelector('[data-action=stale-check-{one}]'); if (!b.checked) b.click(); }})(); true")
                time.sleep(0.2)
                check("other names in the two frames: no preview", preview_off() and "different" in why(), why())
                pick(one, 0, f["label"])
                check("a name changed takes the tick away", preview_off(), why())
                tick(one)
                check("the same names again: Preview is on", not preview_off(), why())

            # 3
            click("stale-preview")
            shown("[data-stale-shown]", "the preview")
            n_frames = int(p.js("document.querySelector('[data-stale-preview]').dataset.stalePreview"))
            p.wait("document.querySelector('.sb-main [data-stale-view]').dataset.ready === '1'", "the preview's picture")
            time.sleep(0.3)
            check("the preview is drawn", drawn(".sb-main [data-stale-view]"), f"{n_frames} frames")
            p.shot("stale_preview")
            first = int(p.js("document.querySelector('[data-stale-shown]').dataset.staleShown"))
            p.js("[...document.querySelectorAll('[data-stale-thumb]')][1].click(); true")
            time.sleep(0.3)
            middle = int(p.js("document.querySelector('[data-stale-shown]').dataset.staleShown"))
            click("stale-play")
            p.wait(f"Number(document.querySelector('[data-stale-shown]').dataset.staleShown) > {middle}", "playing", 60)
            click("stale-play")
            check("the preview steps and plays", first < middle, f"{first} -> {middle} -> {p.js('document.querySelector(`[data-stale-shown]`).dataset.staleShown')}")
            check("the preview wrote nothing", content() == everything)
            click("stale-cancel")
            time.sleep(0.3)
            check("Do not change anything: back at the two frames, nothing written",
                  p.js("!!document.querySelector('[data-stale-end]') && !document.querySelector('[data-stale-shown]')") and content() == everything)

            # 6
            click("stale-editor-1")
            p.ready(x["ends"][1]["frame"])
            check("Open in editor closes the dialog and opens the frame", not p.js(f"!!{DIALOG}"))
            click("stale-open")
            shown("[data-stale-stretch]", "the dialog again")
            choose()
            check("the ticks are kept", not preview_off(), why())

            # 4
            click("stale-preview")
            shown("[data-stale-shown]", "the preview")
            changes = {}
            for fn in (first, middle):
                p.js(f"(() => {{ const r = document.querySelector('[data-stale-slider]'); Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(r, "
                     f"String({fn - first})); r.dispatchEvent(new Event('input', {{bubbles: true}})); }})(); true")
                time.sleep(0.2)
                changes[fn] = p.js("document.querySelector('[data-stale-shown]').dataset.staleShown")
            click("stale-accept")
            p.wait("!!document.querySelector('[data-stale-batch]')", "the repair is saved", 180)
            p.wait(f"!document.querySelector('[data-stale-stretch=\"{x['first']}\"]')", "the stretch is gone", 180)
            time.sleep(1)
            after = saved()
            moved = sorted(fn for fn in after[0] if after[0][fn] != before[0].get(fn))
            check("Accept writes the frames of the preview", len(moved) == n_frames and x["start"] <= moved[0] and moved[-1] <= x["end"], f"{len(moved)} frames, {moved[0]}-{moved[-1]}")
            others, blanks = [], []
            for fn in moved:
                b, a = [[i for i in k[fn] if i["label"] not in x["labels"]] for k in (before[0], after[0])]
                if [i for i in a if i["label"]] != [i for i in b if i["label"]]:
                    others.append(fn)
                # an unlabelled box may only go: it was on the fly, which has its name there now
                gone = [i for i in b if not i["label"] and i not in a]
                named = [[i[k] for k in ("x0", "y0", "x1", "y1")] for i in after[0][fn] if i["label"] in x["labels"]]
                if any(i not in b for i in a) or any([i[k] for k in ("x0", "y0", "x1", "y1")] not in named for i in gone):
                    blanks.append(fn)
            check("the other labels of those frames are as they were", not others, others[:5])
            check("an unlabelled box goes only where the fly got its name", not blanks, blanks[:5])
            check("the same frames are saved as before", [f[0] for f in after[1]] == [f[0] for f in before[1]])
            left = [s for s in find(base) if s["first"] <= x["last"] and s["last"] >= x["first"]]
            check("nothing is left behind there", not left, [(s["first"], s["last"], s["labels"]) for s in left])
            p.shot("stale_done")

            # 5
            click("stale-undo")
            p.wait("document.querySelector('[data-stale-batch]').dataset.undone === '1'", "undone", 180)
            time.sleep(1)
            check("Undo puts every frame back: boxes, authors, times", saved() == before)
            p.wait(f"document.querySelector('[data-stale-line]')?.dataset.staleLine === '{len(stretches)}'", "the stretch is listed again", 60)
            p.shot("stale_undone")
            check("the stretch is listed again", True)
        finally:
            c.close()


if __name__ == "__main__":
    main()
    finish()
