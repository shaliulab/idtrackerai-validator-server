"""Annotate tab in headless Chrome: "Carry labels" gives an unsaved frame the label its fragment was given LAST in the
session, not the one given at the nearest frame before. Replays the evening of 2026-12-17 on FlyHostel3_18X_2026-11-23
chunk 72, on a SCRATCH COPY:

    python tests/browser/annotate_carry_newest.py VIDEOS WORKDIR [--from SOURCE_BASEDIR]

--from: make the scratch copy first in VIDEOS (refused under /flyhostel_data; SOURCE is only read): chunk 72 of the
tracking database (cut_database below), its video linked, index.db / metadata.yaml / .conf / scene_qc.csv copied, and
the annotations as they were at 23:18 UTC, before that session (rebuilt from the sidecar's log).

What it does, all in one page (no reload: the Carry labels memory lives in the page), with Carry labels on:
1. frame 1024539: the walking fly (fragment 61) given 18 (the still fly, fragment 67, swaps to 17);
2. frame 1024538: fragment 61 given 17;
3. frame 1027039: fragment 61 given 18;
4. frame 1024578: fragment 61 given 17 (the last action: the label of fragment 61 is 17);
5. frames 1024553-1024557, not saved, saved one after the other (Enter), then 1027052 opened and Save all (Ctrl+S).
PASS when they are saved with 17 on fragment 61 (fragment 67 then has whatever the swaps left; the replay starts
from the state of 23:18, when the walking fly had 16 there). With client 13498c3 (v1.38.1) frame 1027052 is saved with
18 on the walking fly: the label given at 1027039, the nearest frame before it, although 17 was given after that at
1024578 (the swap Check labels found there in the real experiment, finding 3). Screenshots of frames 1024554 and 1027052 in WORKDIR."""
import json
import os
import shutil
import sqlite3
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
SOURCE = None
if "--from" in sys.argv:
    i = sys.argv.index("--from")
    SOURCE = sys.argv[i + 1]
    del sys.argv[i:i + 2]
if len(sys.argv) < 3:
    sys.exit(__doc__)
# annotate_split's arguments: VIDEOS EXPERIMENT WORKDIR FRAME
sys.argv = [sys.argv[0], sys.argv[1], "FlyHostel3/18X/2026-11-23_17-00-00", sys.argv[2], "0", *sys.argv[3:]]

from annotate_split import (EXP, VIDEOS, SIDECAR, WORK, Page, check, chrome, finish, private_server,  # noqa: E402
                            to_relpath, to_flat)

CHUNK, CHUNKSIZE = 72, 14100
BEFORE = 1797549480        # 2026-12-17 23:18:00 UTC: the annotations as they were before that session
WALKING, STILL = 61, 67
UNSAVED = [1024553, 1024554, 1024555, 1024556, 1024557, 1027052]
STEPS = [(1024539, "18"), (1024538, "17"), (1027039, "18"), (1024578, "17")]


# ---- the scratch copy ----------------------------------------------------------------------------------------------

def cut_database(src, dst, first, last):
    """The tracking database with the rows of frames first..last only (same schema and indices)"""
    s = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
    d = sqlite3.connect(dst)
    sqls = s.execute("SELECT type, name, sql FROM sqlite_master WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%'").fetchall()
    for kind, name, sql in sqls:
        if kind == "table":
            d.execute(sql)
    for kind, name, sql in sqls:
        if kind != "table":
            continue
        columns = [r[1] for r in s.execute(f"PRAGMA table_info({name})")]
        if "frame_number" in columns:
            rows = s.execute(f"SELECT * FROM {name} WHERE frame_number BETWEEN ? AND ?", (first, last))
        elif name in ("CONCATENATION", "QC"):
            rows = s.execute(f"SELECT * FROM {name} WHERE chunk = ?", (first // CHUNKSIZE,))
        elif name == "IMG_SNAPSHOTS":
            continue
        else:
            rows = s.execute(f"SELECT * FROM {name}")
        d.executemany(f"INSERT INTO {name} VALUES ({','.join('?' * len(columns))})", rows)
    for kind, name, sql in sqls:
        if kind == "index":
            d.execute(sql)
    d.commit()
    d.close()
    s.close()


def annotations_at(src, dst, first, last, before):
    """The sidecar as it was at `before` (unix s), frames first..last only: per frame its last log row before then"""
    from idtrackerai_validator_server import box_annotations as ba
    s = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
    rows = s.execute("SELECT frame_number, t, author, boxes FROM log WHERE t < ? AND frame_number BETWEEN ? AND ? "
                     "ORDER BY rowid", (before, first, last)).fetchall()
    s.close()
    state = {}
    for fn, t, author, boxes in rows:
        state[fn] = (t, author, json.loads(boxes) if boxes and boxes != "null" else None)
    con = ba.connect_path(dst)
    with con:
        for fn, (t, author, boxes) in sorted(state.items()):
            if boxes is None:
                continue
            ba.insert_boxes(con, fn, boxes)
            con.execute("INSERT INTO frames VALUES (?, ?, ?, ?)", (fn, author, t, len(boxes)))
    con.close()


def make_scratch(source, videos, before=BEFORE):
    from idtrackerai_validator_server.constants import first_chunk
    if os.path.realpath(videos).startswith("/flyhostel_data"):
        sys.exit("refused: VIDEOS is under /flyhostel_data")
    rel = to_relpath(EXP)
    dst = os.path.join(videos, rel)
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(os.path.join(dst, "flyhostel", "validation"))
    for name in os.listdir(source):
        if name.endswith((".conf", ".yaml")) or name in ("index.db", "landmarks.toml"):
            shutil.copy(os.path.join(source, name), dst)
        elif name.startswith((f"{CHUNK:06d}.", f"{first_chunk:06d}.")):     # the server opens first_chunk at start
            os.symlink(os.path.join(source, name), os.path.join(dst, name))       # read only (OpenCV, numpy)
    shutil.copy(os.path.join(source, "flyhostel", "validation", "scene_qc.csv"), os.path.join(dst, "flyhostel", "validation"))
    first, last = CHUNK * CHUNKSIZE, (CHUNK + 1) * CHUNKSIZE - 1
    db = os.path.join(dst, f"{to_flat(EXP)}.db")
    cut_database(os.path.join(source, f"{to_flat(EXP)}.db"), db, first, last)
    annotations_at(os.path.join(source, "flyhostel", "validation", "validator_annotations.db"), SIDECAR, first, last, before)
    with open(os.path.join(videos, "index.txt"), "w") as handle:
        handle.write(f"./{rel}/{to_flat(EXP)}.db\n")
    print("scratch copy in", dst, flush=True)


# ---- the replay ----------------------------------------------------------------------------------------------------

def saved_labels(fn):
    """{fragment: label} of a saved frame (None: not saved), the boxes' fragments from the tracking"""
    with sqlite3.connect(f"file:{SIDECAR}?mode=ro", uri=True) as con:
        if not con.execute("SELECT 1 FROM frames WHERE frame_number = ?", (fn,)).fetchone():
            return None
        boxes = con.execute("SELECT x0, y0, x1, y1, label FROM boxes WHERE frame_number = ?", (fn,)).fetchall()
    db = os.path.join(VIDEOS, to_relpath(EXP), f"{to_flat(EXP)}.db")
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as con:
        rows = con.execute("SELECT x, y, fragment FROM ROI_0 WHERE frame_number = ?", (fn,)).fetchall()
    out = {}
    for x0, y0, x1, y1, label in boxes:
        inside = [(abs(x - (x0 + x1) / 2) + abs(y - (y0 + y1) / 2), f) for x, y, f in rows if x0 <= x <= x1 and y0 <= y <= y1]
        if inside:
            out[min(inside)[1]] = label
    return out


def tab(p, name):
    p.js(f"[...document.querySelectorAll('nav.tabs button')].find((b) => b.textContent.startsWith({json.dumps(name)})).click(); true")
    time.sleep(0.3)


def go(p, fn):
    """frame fn in the Annotate tab without reloading the page: the Group viewer's Frame field, then "Viewer frame" """
    tab(p, "Group viewer")
    p.js(f"""(() => {{ const i = [...document.querySelectorAll('.frame-jump-field')].find((l) => l.textContent.startsWith('Frame'))
             .querySelector('input'); i.focus(); i.dispatchEvent(new FocusEvent('focusin', {{bubbles: true}}));
             Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(i, '{fn}');
             i.dispatchEvent(new Event('input', {{bubbles: true}}));
             i.dispatchEvent(new FocusEvent('focusout', {{bubbles: true}})); }})(); true""")
    time.sleep(0.5)
    tab(p, "Annotate")
    p.js("[...document.querySelectorAll('button')].find((b) => b.textContent === 'Viewer frame').click(); true")
    try:
        p.ready(fn)
    except TimeoutError:
        print("viewer frame field:", p.js("[...document.querySelectorAll('.frame-jump-field input')].map((i) => i.value)"),
              "annotate frame:", p.js("document.querySelector('section.bx-view')?.dataset.frame"), flush=True)
        raise
    time.sleep(0.8)


def idle(p):
    time.sleep(0.5)
    p.wait("document.querySelector('section.bx-view').dataset.saving === '0'", "saved", 180)
    time.sleep(0.5)


def label_fragment(p, fragment, label):
    """select the box of that fragment in the boxes table and give it the label (Ctrl+Shift+digit: 10-19)"""
    rows = p.rows()
    i = next((k for k, r in enumerate(rows) if len(r) > 2 and r[2].rstrip("×") == str(fragment)), None)
    if i is None:
        raise RuntimeError(f"no box of fragment {fragment}: {rows}")
    before = rows[i][0].lstrip("⟼↳ ")
    p.js(f"document.querySelectorAll('.sl-side table tbody tr')[{i}].click(); true")
    time.sleep(0.2)
    digit = int(label) - 10
    p.js("document.activeElement?.blur(); window.dispatchEvent(new KeyboardEvent('keydown', "
         f"{{key: '{digit}', code: 'Digit{digit}', ctrlKey: true, shiftKey: true, bubbles: true}})); true")
    time.sleep(0.4)
    now = {r[2].rstrip("×"): r[0].lstrip("⟼↳ ") for r in p.rows() if len(r) > 2}
    return before, now.get(str(fragment)), now.get(str(STILL if fragment == WALKING else WALKING))


def main():
    with private_server(to_relpath(EXP), WORK) as base:
        c = chrome(base)
        p = Page(c, base)
        try:
            p.js("true")
            p.c.send("Page.navigate", {"url": base})
            time.sleep(1)
            p.js("localStorage.setItem('fh-annotate-carry', '1'); localStorage.setItem('fh-annotate-continuity', '2'); "
                 "localStorage.setItem('fh-annotate-split', '0'); true")
            p.open(STEPS[0][0])
            check("nothing saved yet in the frames looked at", all(saved_labels(fn) is None for fn in UNSAVED))
            for i, (fn, label) in enumerate(STEPS):
                if i:
                    go(p, fn)
                before, after, other = label_fragment(p, WALKING, label)
                check(f"frame {fn}: fragment {WALKING} {before} -> {label}", after == label, f"{after}; fragment {STILL}: {other}")
                idle(p)
            # 1024553-1024557 one after the other (Enter: save & next), 1027052 then Save all
            shown = {}
            go(p, UNSAVED[0])
            for fn in UNSAVED[:-1]:
                p.ready(fn)
                time.sleep(0.6)
                shown[fn] = {r[2].rstrip("×"): r[0].lstrip("⟼↳ ") for r in p.rows() if len(r) > 2}
                if fn == 1024554:
                    p.shot("carry_newest_1024554")
                p.key("Enter")
            idle(p)
            go(p, UNSAVED[-1])
            p.shot("carry_newest_1027052")
            shown[UNSAVED[-1]] = {r[2].rstrip("×"): r[0].lstrip("⟼↳ ") for r in p.rows() if len(r) > 2}
            p.js("document.activeElement?.blur(); window.dispatchEvent(new KeyboardEvent('keydown', "
                 "{key: 's', code: 'KeyS', ctrlKey: true, bubbles: true})); true")
            idle(p)
            go(p, 1024538)          # leaves 1027052: saved as shown
            idle(p)
            for fn in UNSAVED:
                got = saved_labels(fn)
                print(f"frame {fn} shown: fragment {WALKING} = {shown[fn].get(str(WALKING))}, {STILL} = {shown[fn].get(str(STILL))}", flush=True)
                check(f"frame {fn} saved with 17 on the walking fly (fragment {WALKING}), not 17 on the still one ({STILL})",
                      got is not None and got.get(WALKING) == "17" and got.get(STILL) != "17",
                      "not saved" if got is None else {WALKING: got.get(WALKING), STILL: got.get(STILL)})
            go(p, 1024554)
            p.shot("carry_newest_1024554_saved")
        finally:
            c.close()


if __name__ == "__main__":
    if SOURCE:
        make_scratch(SOURCE, VIDEOS)
    main()
    finish()
