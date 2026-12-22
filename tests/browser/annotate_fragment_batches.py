"""Annotate tab in headless Chrome: the "Fragment labels:" line shows batches whose labels no longer count (withdrawn /
replaced by a later batch, overridden by boxes a person saved, or batches only withdrawing labels) as resolved (greyed,
✓, "resolved", why in the tooltip), and a batch still in force with its kind's mark, as before (item 242). On a
SCRATCH COPY:

    python tests/browser/annotate_fragment_batches.py VIDEOS WORKDIR [--from SOURCE_BASEDIR] [--phone]

--from: make the scratch copy first in VIDEOS (refused under /flyhostel_data; SOURCE is only read): the folder of
FlyHostel1_3X_2026-11-22_17-00-00 with every entry linked but flyhostel/validation/, whose files are copied (large
feathers linked) and whose validator_annotations.db is copied with sqlite's backup. That sidecar holds four swap
batches of chunks 121 / 138 (2026-12-22): two completions, each withdrawn by the next batch once boxes were saved on the
fragment.

Checks (PASS / FAIL lines; screenshots in WORKDIR):
1. the four batches read as resolved (class, ✓, the word, "overridden by saved boxes" in the tooltip);
2. a swap batch written into the scratch sidecar on a fragment nobody labelled (synthetic, chunk 121 or after) keeps ⇄ and the
   warning look;
3. ↶ on it (confirmed) undoes it: it leaves the line; ↶ on a resolved batch still asks and undoes (the withdrawal of
   chunk 138: its completion stays resolved, overridden by the saved boxes);
4. the tracking database is not written."""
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
EXPERIMENT = "FlyHostel1/3X/2026-11-22_17-00-00"
FRAME = 1713936          # chunk 121, saved (fragment 5, the completed one)
sys.argv = [sys.argv[0], sys.argv[1], EXPERIMENT, sys.argv[2], str(FRAME), *sys.argv[3:]]

from annotate_split import (EXP, VIDEOS, SIDECAR, WORK, Page, check, chrome, finish, private_server,  # noqa: E402
                            to_relpath, to_flat)
from idtrackerai_validator_server import fragment_labels as fl  # noqa: E402

FOLDER = os.path.join(VIDEOS, to_relpath(EXP))
DB = os.path.join(FOLDER, to_flat(EXP) + ".db")
LINK_ABOVE = 20 * 1024 * 1024
CHUNKSIZE = 14100
LINE = "document.querySelector('.bx-frag-batches')"


def make_copy(source):
    if os.path.exists(FOLDER):
        sys.exit(f"{FOLDER} exists: remove it or leave out --from")
    os.makedirs(FOLDER)
    for name in os.listdir(source):
        if name != "flyhostel":
            os.symlink(os.path.join(source, name), os.path.join(FOLDER, name))
    os.makedirs(os.path.join(FOLDER, "flyhostel"))
    for name in os.listdir(os.path.join(source, "flyhostel")):
        if name != "validation":
            os.symlink(os.path.join(source, "flyhostel", name), os.path.join(FOLDER, "flyhostel", name))
    src_val = os.path.join(source, "flyhostel", "validation")
    val = os.path.join(FOLDER, "flyhostel", "validation")
    os.makedirs(val)
    for name in os.listdir(src_val):
        path = os.path.join(src_val, name)
        if name.startswith("validator_annotations.db"):
            continue
        if os.path.isdir(path):
            shutil.copytree(path, os.path.join(val, name))
        elif os.path.getsize(path) > LINK_ABOVE:
            os.symlink(path, os.path.join(val, name))
        else:
            shutil.copy2(path, os.path.join(val, name))
    src = sqlite3.connect(f"file:{os.path.join(src_val, 'validator_annotations.db')}?mode=ro", uri=True)
    dst = sqlite3.connect(SIDECAR)
    src.backup(dst)
    src.close()
    dst.close()
    with open(os.path.join(VIDEOS, "index.txt"), "w") as fh:
        fh.write(os.path.relpath(DB, VIDEOS) + "\n")
    print("scratch copy in", FOLDER, flush=True)


def entries(p):
    return p.js(f"[...{LINE}?.querySelectorAll('[data-fragment-batch]') || []].map((e) => "
                "({id: +e.dataset.fragmentBatch, kind: e.dataset.kind, status: e.dataset.status, resolved: e.classList.contains('resolved'), "
                "text: e.textContent.trim(), title: e.title}))")


def shot_line(p, name):
    import base64
    r = p.js(f"(() => {{ const e = {LINE}; e.scrollIntoView(); const r = e.getBoundingClientRect(); "
             "return [r.x + window.scrollX, r.y + window.scrollY, r.width, r.height]; })()")
    data = p.c.send("Page.captureScreenshot", {"format": "png", "clip": {"x": r[0], "y": r[1], "width": r[2], "height": r[3], "scale": 2}})
    path = os.path.join(WORK, name + ".png")
    with open(path, "wb") as handle:
        handle.write(base64.b64decode(data["data"]))
    print("screenshot", path, flush=True)


def reload_line(p):
    p.open(FRAME)       # a link again (the app drops its parameters from the address bar)
    p.wait(f"!!{LINE}", "fragment labels line")


def main():
    if SOURCE:
        make_copy(SOURCE)
    if os.path.realpath(SIDECAR).startswith("/flyhostel_data"):
        sys.exit("refused: the sidecar resolves under /flyhostel_data")
    st = os.stat(DB)
    with sqlite3.connect(SIDECAR) as con:
        swaps = {bid for (bid,) in con.execute("SELECT id FROM fragment_batches WHERE kind = 'swap' AND undone IS NULL")}
    with private_server(to_relpath(EXP), WORK) as base:
        c = chrome(base)
        p = Page(c, base)
        try:
            p.c.send("Page.addScriptToEvaluateOnNewDocument", {"source": "window.confirm = () => true;"})
            p.open(FRAME)
            p.wait(f"!!{LINE}", "fragment labels line")
            got = entries(p)
            print("entries:", [(e["id"], e["text"]) for e in got], flush=True)
            first = [e for e in got if e["id"] in swaps]
            check("the four swap batches listed", len(first) == 4, first)
            check("all four read as resolved", all(e["resolved"] and e["status"] == "resolved" and e["text"].startswith("✓")
                                                   and "resolved" in e["text"] for e in first), first)
            check("tooltips say overridden by saved boxes", all(e["title"].startswith("Resolved (no longer in force)")
                                                               and "overridden by saved boxes" in e["title"] for e in first),
                  [e["title"] for e in first])
            p.shot("fragment_batches_resolved")
            shot_line(p, "fragment_batches_resolved_line")

            # a swap still in force (synthetic, scratch copy only): the longest fragment nobody labelled in a chunk
            # from 121 on (121 / 138 have every fragment labelled)
            import idtrackerai_validator_server.box_annotations as ba
            with sqlite3.connect(SIDECAR) as con:
                for chunk in range(121, 160):
                    frags = fl.chunk_fragments(DB, chunk, CHUNKSIZE)
                    saved, _ = ba.chunk_fragment_labels(con, DB, chunk, CHUNKSIZE, SIDECAR)
                    person = {int(str(k).partition("@")[0]) for k in saved}
                    free = [f for f, v in sorted(frags.items(), key=lambda kv: -(kv[1]["last"] - kv[1]["first"]))
                            if f not in person and v["lid"]]
                    if free:
                        break
                f = free[0]
                batch, _ = fl.write_batch(con, "swap", "test (swap completion)", [{
                    "chunk": chunk, "fragment": f, "first_frame": frags[f]["first"], "last_frame": frags[f]["last"],
                    "label": str(frags[f]["lid"] % 3 + 1), "reason": "synthetic, item 242 browser test"}],
                    note=f"swap completion, chunk {chunk} (synthetic)")
            print(f"synthetic swap batch {batch}: chunk {chunk} fragment {f}", flush=True)
            reload_line(p)
            got = {e["id"]: e for e in entries(p)}
            live = got.get(batch)
            check("a swap in force keeps ⇄ and the warning look", live and not live["resolved"] and live["status"] == "in_force"
                  and live["text"].startswith("⇄"), live)
            check("the resolved ones stay resolved", all(got[i]["resolved"] for i in swaps), got)
            p.shot("fragment_batches_mixed")
            shot_line(p, "fragment_batches_mixed_line")

            # ↶ on the one in force: it leaves the line
            p.js(f"document.querySelector('[data-fragment-batch=\"{batch}\"] [data-action=fragment-batch-undo]').click(); true")
            p.wait(f"!document.querySelector('[data-fragment-batch=\"{batch}\"]')", "undone batch gone", 30)
            check("undo of the batch in force: gone from the line", True)
            # ↶ on a resolved one (the withdrawal of chunk 138, the newest of the four)
            newest = max(swaps)
            p.js(f"document.querySelector('[data-fragment-batch=\"{newest}\"] [data-action=fragment-batch-undo]').click(); true")
            p.wait(f"!document.querySelector('[data-fragment-batch=\"{newest}\"]')", "undone resolved batch gone", 30)
            got = {e["id"]: e for e in entries(p)}
            back = [e for i, e in got.items() if i in swaps]
            check("undo of a resolved batch works; the completion it withdrew stays resolved (saved boxes)",
                  len(back) == 3 and all(e["resolved"] for e in back), back)
            with sqlite3.connect(f"file:{SIDECAR}?mode=ro", uri=True) as con:
                undone = {bid for (bid,) in con.execute("SELECT id FROM fragment_batches WHERE undone IS NOT NULL")}
            check("both undone in the sidecar", undone >= {batch, newest}, undone)
            st2 = os.stat(DB)
            check("database not written", (st.st_size, st.st_mtime_ns) == (st2.st_size, st2.st_mtime_ns))
        finally:
            c.close()


if __name__ == "__main__":
    main()
    finish()
