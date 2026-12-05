"""Review sets: things to look at one by one in a clip made on demand, each answered OK / Not OK with an optional note (the
"Review clips" tab, /api/review_sets*). Two kinds so far (`renderer` of the set):

- swap_correction (correction_clip.py): proposed corrections of the validated tables, e.g. the 18 lasting swaps of the swap
  scan of 2026-12: left the tables now, right after the proposed correction (the owner's corrections_18_swaps.mp4).
- crop_clip (crop_clip.py): redone single-fly crops, e.g. the 55 clips of the four 12X of item 35: old crop | new crop | arena
  zoomed on the flies concerned, with today's identities (after the owner's clip_video/*.mp4).
Both play the approach of the flies concerned (from LEAD_S before they first come within NEAR_BL = 3 body lengths of each
other until they part) slowly (half real time), the speed written on every frame (correction_clip's timing).

A set is imported once into $REVIEW_SETS/<set id>/, a folder in this format (what a later scan should write, then `import` it):

    set.json   {"format": "review-set", "version": 1, "id", "title", "description", "renderer", "question" (what OK answers),
                "ok_means", "not_ok_means", "groups": [{"id", "title", "description"}] (in review order; optional),
                "experiments": {flat name: {"chunksize", "framerate", "n_animals", "files": [...]}},
                "items": [{"id" ([A-Za-z0-9_.@-]+, unique), "title", "group", "experiment" (flat name), "frame", "summary" (one
                line), "facts": [[label, text]], "alarm" (a fact to stress), "images": [files], "render": {what the renderer
                needs: swap_correction: kind correction | undecided, flies, what, how_long, correction, before / after (rows
                files frame_number,identity,x,y of the tables now / after the correction, after null = nothing changes);
                crop_clip: experiment, chunk, local, fly_before, fly_now, n, total, name, zt_start, new_root, n_animals}}]}
    rows/, files/, images/, docs/   whatever the items and the correction step need, copied as they are

Paths in set.json are relative to the set folder; the importer copies everything, so the source can move or go.

Verdicts: every press of OK / Not OK (or clearing one) appends a line to verdicts/<flat name>.jsonl of the set ({set, item,
experiment, frame, group, verdict "ok" | "not_ok" | null, note, user, at (UTC ISO), t (unix s), clip (the id of the clip
shown)}), under a lock, fsynced, never rewritten; the latest line of an item is its verdict. verdicts.csv of the set (item,
group, experiment, frame, verdict, note, user, at, reviews) is written again after each press: what the next step (the
correction, putting the redone files in place) reads. Nothing else is written: not the databases, not the annotation
sidecars, not the experiment folders, not the source of the set.

Clips are made on demand in a child process (nice 19), at most $REVIEW_CLIP_WORKERS at a time, into
$REVIEW_CLIP_CACHE/<set id>/<item>.mp4 + .json; a clip whose item changed since is made again when asked.

CLI: python -m idtrackerai_validator_server.review_sets import-swaps18 [SOURCE] | import-crops12x [SOURCE] | import FOLDER
     [--id ID] [--replace] | list | verdicts SET"""
import argparse
import csv
import datetime
import hashlib
import json
import logging
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import closing

from idtrackerai_validator_server import lab_paths
from idtrackerai_validator_server.experiments import to_relpath
from idtrackerai_validator_server.oscompat import end_tree, lock, new_session, unlock, username

logger = logging.getLogger(__name__)

FORMAT, VERSION = "review-set", 1
RENDERERS = {"swap_correction": "idtrackerai_validator_server.correction_clip", "crop_clip": "idtrackerai_validator_server.crop_clip"}
RENDER_VERSION = {"swap_correction": 2, "crop_clip": 2}     # bump when a renderer draws otherwise: its clips are made again
VERDICTS = ("ok", "not_ok")
SAFE = re.compile(r"[A-Za-z0-9_.@-]+")
NOTE_MAX = 4000

_lock = threading.Lock()
_making = {}                 # (set, item) -> job
_slots = threading.Semaphore(max(1, int(lab_paths.REVIEW_CLIP_WORKERS)))


def root():
    return lab_paths.REVIEW_SETS


def videos_root():
    return os.environ.get("FLYHOSTEL_VIDEOS", lab_paths.MONITOR_FLYHOSTEL_VIDEOS)


def safe(name):
    return bool(name) and SAFE.fullmatch(name) is not None and not name.startswith(".")


def set_dir(set_id):
    if not safe(set_id):
        raise KeyError(set_id)
    return os.path.join(root(), set_id)


# ---- reading a set --------------------------------------------------------------------------------------------------

def read_set(set_id):
    path = os.path.join(set_dir(set_id), "set.json")
    if not os.path.exists(path):
        raise KeyError(set_id)
    with open(path) as handle:
        return json.load(handle)


def counts_of(s, latest):
    out = {"ok": 0, "not_ok": 0, "none": 0}
    for item in s["items"]:
        out[(latest.get(item["id"]) or {}).get("verdict") or "none"] += 1
    return out


def list_sets():
    out = []
    try:
        names = sorted(os.listdir(root()))
    except OSError:
        return out
    for name in names:
        if not safe(name) or not os.path.exists(os.path.join(root(), name, "set.json")):
            continue
        try:
            s = read_set(name)
        except (OSError, ValueError) as error:
            logger.warning("Review set %s cannot be read: %s", name, error)
            continue
        out.append({"id": s["id"], "title": s.get("title") or s["id"], "renderer": s["renderer"], "imported_at": s.get("imported_at"),
                    "items": len(s["items"]), "experiments": len({x["experiment"] for x in s["items"]}),
                    "counts": counts_of(s, latest_verdicts(name))})
    return sorted(out, key=lambda s: s.get("imported_at") or "", reverse=True)


# ---- verdicts -------------------------------------------------------------------------------------------------------

def verdict_files(set_id):
    folder = os.path.join(set_dir(set_id), "verdicts")
    try:
        return [os.path.join(folder, n) for n in sorted(os.listdir(folder)) if n.endswith(".jsonl")]
    except OSError:
        return []


def history(set_id, item=None):
    """Every verdict line of the set (of one item), oldest first"""
    lines = []
    for path in verdict_files(set_id):
        with open(path) as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except ValueError:
                    logger.warning("%s: a line cannot be read", path)
                    continue
                if item is None or entry.get("item") == item:
                    lines.append(entry)
    return sorted(lines, key=lambda x: x.get("t", 0))


def latest_verdicts(set_id):
    """item -> its latest line, with `reviews` (how many lines)"""
    out = {}
    for entry in history(set_id):
        n = out.get(entry["item"], {}).get("reviews", 0)
        out[entry["item"]] = {**entry, "reviews": n + 1}
    return out


def write_csv(set_id, s):
    latest = latest_verdicts(set_id)
    path = os.path.join(set_dir(set_id), "verdicts.csv")
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as handle:
        out = csv.writer(handle)
        out.writerow(["item", "group", "experiment", "frame", "verdict", "note", "user", "at", "reviews"])
        for item in s["items"]:
            v = latest.get(item["id"]) or {}
            out.writerow([item["id"], item.get("group") or "", item["experiment"], item["frame"], v.get("verdict") or "", v.get("note") or "",
                          v.get("user") or "", v.get("at") or "", v.get("reviews", 0)])
    os.replace(tmp, path)
    return path


def record(set_id, item_id, verdict, note, user, clip=None):
    """Append a verdict (None clears it) and write verdicts.csv again; the line written"""
    if verdict not in VERDICTS + (None,):
        raise ValueError(f"verdict is one of {', '.join(VERDICTS)} or null")
    note = (note or "").strip()
    if len(note) > NOTE_MAX:
        raise ValueError(f"the note is longer than {NOTE_MAX} characters")
    s = read_set(set_id)
    item = next((x for x in s["items"] if x["id"] == item_id), None)
    if item is None:
        raise KeyError(item_id)
    now = time.time()
    line = {"set": set_id, "item": item_id, "experiment": item["experiment"], "frame": item["frame"], "group": item.get("group"),
            "verdict": verdict, "note": note, "user": user,
            "at": datetime.datetime.fromtimestamp(now, datetime.timezone.utc).isoformat(timespec="seconds"), "t": round(now, 3), "clip": clip}
    folder = os.path.join(set_dir(set_id), "verdicts")
    os.makedirs(folder, exist_ok=True)
    with _lock, open(os.path.join(set_dir(set_id), ".lock"), "a+") as guard:
        lock(guard)
        try:
            with open(os.path.join(folder, item["experiment"] + ".jsonl"), "a") as handle:
                handle.write(json.dumps(line) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            write_csv(set_id, s)
        finally:
            unlock(guard)
    return line


# ---- importing ------------------------------------------------------------------------------------------------------

def check(s, folder):
    """Raises ValueError when set.json is not a review set the app can show"""
    if s.get("format") != FORMAT:
        raise ValueError(f"set.json is not of format {FORMAT!r}")
    if not safe(str(s.get("id", ""))):
        raise ValueError("the set has no id of letters, digits, _ . @ -")
    if s.get("renderer") not in RENDERERS:
        raise ValueError(f"renderer is one of {', '.join(RENDERERS)}")
    groups = {g["id"] for g in s.get("groups") or []}
    seen = set()
    for item in s.get("items", []):
        iid = str(item.get("id", ""))
        if not safe(iid) or iid in seen:
            raise ValueError(f"item id {iid!r}: empty, twice or with other characters than letters, digits, _ . @ -")
        seen.add(iid)
        for key in ("experiment", "frame", "render"):
            if item.get(key) in (None, ""):
                raise ValueError(f"item {iid}: no {key}")
        if item["experiment"] not in s.get("experiments", {}):
            raise ValueError(f"item {iid}: {item['experiment']} is not in experiments")
        if groups and item.get("group") not in groups:
            raise ValueError(f"item {iid}: group {item.get('group')!r} is not in groups")
        for p in [item["render"].get(k) for k in ("before", "after")] + list(item.get("images") or []):
            if p and not os.path.exists(os.path.join(folder, p)):
                raise ValueError(f"item {iid}: {p} is missing")
        if s["renderer"] == "swap_correction" and not item["render"].get("before"):
            raise ValueError(f"item {iid}: no rows of the tables now (render.before)")
    if not seen:
        raise ValueError("the set has no item")


def import_set(src, set_id=None, replace=False):
    """Copy a folder in the set format into $REVIEW_SETS/<id>; the set. Verdicts of a set imported again are kept (by item id)"""
    with open(os.path.join(src, "set.json")) as handle:
        s = json.load(handle)
    if set_id:
        s["id"] = set_id
    check(s, src)
    dest = set_dir(s["id"])
    if os.path.exists(os.path.join(dest, "set.json")) and not replace:
        raise FileExistsError(f"{dest} exists (--replace imports it again, keeping its verdicts)")
    s["imported_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    s.setdefault("imported_by", username())
    os.makedirs(root(), exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=f".import-{s['id']}-", dir=root())
    try:
        for name in os.listdir(src):
            if name in ("set.json", "verdicts", "verdicts.csv"):
                continue
            a, b = os.path.join(src, name), os.path.join(tmp, name)
            (shutil.copytree if os.path.isdir(a) else shutil.copy2)(a, b)
        with open(os.path.join(tmp, "set.json"), "w") as handle:
            json.dump(s, handle, indent=1)
        if os.path.exists(dest):
            if os.path.isdir(os.path.join(dest, "verdicts")):
                shutil.copytree(os.path.join(dest, "verdicts"), os.path.join(tmp, "verdicts"))
            old = dest + f".replaced-{int(time.time())}"
            os.rename(dest, old)
            os.rename(tmp, dest)
            shutil.rmtree(old, ignore_errors=True)
        else:
            os.rename(tmp, dest)
    finally:
        if os.path.exists(tmp):
            shutil.rmtree(tmp, ignore_errors=True)
    write_csv(s["id"], s)
    return s


def experiment_info(flat, videos=None):
    """chunksize, framerate (the database's METADATA, read only) and number of animals of an experiment"""
    from idtrackerai_validator_server.compat import get_number_of_animals
    db = os.path.join(videos or videos_root(), to_relpath(flat), flat + ".db")
    info = {"n_animals": get_number_of_animals(flat)}
    with closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=30)) as con:
        for field in ("chunksize", "framerate"):
            row = con.execute("SELECT value FROM METADATA WHERE field=?", (field,)).fetchone()
            info[field] = int(float(row[0])) if field == "chunksize" else float(row[0])
    return info


def zt_hours(flat, frames, videos=None):
    """{frame: ZT in hours} as the Annotate tab shows it (box_annotations' clock, ZT0 at the flies' reference_hour), read only"""
    from idtrackerai_validator_server.box_annotations import _clocks
    db = os.path.join(videos or videos_root(), to_relpath(flat), flat + ".db")
    with closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=30)) as con:
        row = con.execute("SELECT value FROM METADATA WHERE field='ethoscope_metadata'").fetchone()
    import io
    import pandas as pd
    hours = pd.read_csv(io.StringIO(row[0]), index_col=0)["reference_hour"].dropna().unique() if row and row[0] else []
    if len(hours) != 1:
        return {}
    return {fn: round(c / 3600 - float(hours[0]), 4) for fn, c in _clocks(db, frames).items()}


def swaps18_folder(src, out, videos=None):
    """The swap scan's corrections folder (2026-12: corrections_18_swaps_scenes.csv, scripts/scenes.py, video/rows_*,
    files/, images/wings_*, PLAN.md, DETAILS.md, COMMANDS.md) written in the set format into `out`. Reads `src` only."""
    with open(os.path.join(src, "scripts", "scenes.py")) as handle:          # number|experiment|frame|identities
        flies = {m.group(1): [int(i) for i in m.group(4).split(",")]
                 for m in re.finditer(r'^(?:.*""")?([0-9A-Za-z]+)\|(\w[\w-]*)\|(\d+)\|([\d,]+)(?:""".*)?$', handle.read(), re.M)}
    os.makedirs(os.path.join(out, "rows"))
    images = sorted(n for n in os.listdir(os.path.join(src, "images")) if n.endswith(".jpg"))
    items, experiments = [], {}
    with open(os.path.join(src, "corrections_18_swaps_scenes.csv"), newline="") as handle:
        for row in csv.DictReader(handle):
            sid, flat = row["scene"], row["experiment"]
            undecided = sid.startswith("U")
            number = sid[1:] if undecided else re.sub(r"[a-z]$", "", sid)
            if sid not in flies:
                raise ValueError(f"scene {sid} is not in scripts/scenes.py")
            render = {"kind": "undecided" if undecided else "correction", "flies": flies[sid], "what": row["what"],
                      "how_long": row["how_long"], "correction": row["correction"], "before": None, "after": None}
            for side, old in (("before", "old"), ("after", "new")):
                p = os.path.join(src, "video", f"rows_{sid}_{old}.csv")
                if os.path.exists(p) and not (undecided and side == "after"):
                    shutil.copy2(p, os.path.join(out, "rows", f"{sid}_{side}.csv"))
                    render[side] = f"rows/{sid}_{side}.csv"
            key = "U" + number if undecided else number
            pictures = []
            for name in images:
                m = re.fullmatch(r"(?:wings|looks)_([0-9U_]+?)(_tips)?\.jpg", name)        # wings_04_18.jpg: numbers 4 and 18
                if m and {key, key.zfill(2)} & set(m.group(1).split("_")):
                    pictures.append("images/" + name)
            items.append({"id": sid, "title": ("Undecided " + number) if undecided else ("Number " + sid), "group": "undecided" if undecided
                          else "correction", "experiment": flat, "frame": int(row["frame"]), "summary": row["what"],
                          "facts": [["Flies", ", ".join(map(str, flies[sid]))], ["What", row["what"]], ["How long", row["how_long"]],
                                    ["Decision" if undecided else "Correction", row["correction"]]],
                          "alarm": "NOT KNOWN" in row["correction"] or undecided, "images": pictures,
                          "starts_at": row["starts_at"], "render": render})
            experiments.setdefault(flat, None)
    for name in images:
        if any("images/" + name in s["images"] for s in items):
            os.makedirs(os.path.join(out, "images"), exist_ok=True)
            shutil.copy2(os.path.join(src, "images", name), os.path.join(out, "images", name))
    shutil.copytree(os.path.join(src, "files"), os.path.join(out, "files"))
    os.makedirs(os.path.join(out, "docs"))
    for name in ("PLAN.md", "DETAILS.md", "COMMANDS.md"):
        if os.path.exists(os.path.join(src, name)):
            shutil.copy2(os.path.join(src, name), os.path.join(out, "docs", name))
    for flat in experiments:
        info = experiment_info(flat, videos)
        info["files"] = sorted("files/" + n for n in os.listdir(os.path.join(src, "files")) if n.split("@")[0] == flat)
        experiments[flat] = info
    s = {"format": FORMAT, "version": VERSION, "id": "swaps18_2026-12", "title": "18 lasting identity swaps (swap scan 2026-12)",
         "renderer": "swap_correction",
         "description": "Proposed corrections of the validated tables, one scene per change: left the tables now, right after the "
                        "correction rehearsed on a copy. U1 and U2 are undecided: nothing would change. See PLAN.md.",
         "question": "Is the proposed correction right?",
         "ok_means": "the numbers on the right (after the correction) follow the flies", "not_ok_means": "the correction is wrong or doubtful",
         "groups": [{"id": "correction", "title": "Proposed corrections"}, {"id": "undecided", "title": "Undecided: no correction proposed"}],
         "source": os.path.abspath(src), "experiments": experiments, "items": items,
         "docs": ["docs/" + n for n in sorted(os.listdir(os.path.join(out, "docs")))]}
    with open(os.path.join(out, "set.json"), "w") as handle:
        json.dump(s, handle, indent=1)
    return s


def short_name(flat):
    m = re.match(r"FlyHostel(\d+)_\d+X_\d{4}-(\d{2}-\d{2})_", flat)
    return f"FH{m.group(1)} {m.group(2)}" if m else flat


def crops12x_folder(src, out, videos=None, stage=None):
    """The 55 redone single-fly clips of the four 12X (item 35, clip_video/: clips.csv, CLIPS.md) written in the set format into
    `out`. The new crops stay where they are (`stage`, $ITEM35_STAGE): the clips read them there. Reads `src` only."""
    stage = stage or lab_paths.ITEM35_STAGE
    with open(os.path.join(src, "clips.csv"), newline="") as handle:
        rows = list(csv.DictReader(handle))
    experiments = {flat: experiment_info(flat, videos) for flat in dict.fromkeys(r["experiment"] for r in rows)}
    starts = {}
    for flat in experiments:
        cs = experiments[flat]["chunksize"]
        starts.update({(flat, int(r["chunk"])): z for r in rows if r["experiment"] == flat
                       for fn, z in zt_hours(flat, [int(r["chunk"]) * cs], videos).items()})
    items = []
    for r in rows:
        flat, chunk, local = r["experiment"], int(r["chunk"]), int(r["local_number"])
        cs, fps = experiments[flat]["chunksize"], experiments[flat]["framerate"]
        before, now = int(r["fly_before"]), int(r["fly_now"])
        needed = r["new_predictions_needed"].strip() == "yes"
        zt = starts.get((flat, chunk))
        wrong = int(r["frames_wrong"])
        items.append({
            "id": r["n"], "title": f"Clip {r['n']}", "group": "needed" if needed else "hardly", "experiment": flat, "frame": chunk * cs,
            "summary": f"{short_name(flat)}, chunk {chunk} / local {local}, fly {before}" + (f" → {now}" if before != now else "")
                       + f": {wrong:,} frames wrong",
            "facts": [["Clip", f"chunk {chunk}" + (f" (ZT {zt:.2f})" if zt is not None else "") + f", local number {local}"],
                      ["Fly", f"fly {before} before the corrections, fly {now} now: the whole clip now belongs to another fly" if before != now
                       else f"fly {now}, before and now"],
                      ["Wrong", r["what"]],
                      ["How many", f"{wrong:,} of the {cs:,} frames ({100 * wrong / cs:.2f} %)"],
                      ["New predictions", "needed" if needed else "hardly matter: redone already, cheap to keep"],
                      ["Owner's video", f"{r['video']}, card at {r['card_at']}"]],
            "alarm": needed, "images": [],
            "render": {"experiment": flat, "chunk": chunk, "local": local, "fly_before": before, "fly_now": now, "n": int(r["n"]),
                       "total": len(rows), "name": short_name(flat), "zt_start": zt, "new_root": stage,
                       "n_animals": experiments[flat]["n_animals"]}})
    order = {"needed": 0, "hardly": 1}
    items.sort(key=lambda x: (order[x["group"]], int(x["id"])))
    os.makedirs(os.path.join(out, "docs"))
    for name in ("CLIPS.md", "clips.csv"):
        shutil.copy2(os.path.join(src, name), os.path.join(out, "docs", name))
    s = {"format": FORMAT, "version": VERSION, "id": "crops12x_2026-12", "title": "55 redone 12X single-fly clips (item 35)",
         "renderer": "crop_clip",
         "description": "Each clip: left the crop the predictions were made from and the new crop (staging folder), right the arena "
                        "zoomed on the flies concerned, with the identities of today's validated tables. Slow (1/2x, every frame) "
                        "from just before the flies concerned come within 3 body lengths until they part, fast (~43x) far from "
                        "it. The 20 that need new predictions come first.",
         "question": "Is the new clip right (it follows the fly named in today's tables)?",
         "ok_means": "the new crop follows the right fly all the chunk", "not_ok_means": "the new crop is wrong or doubtful somewhere",
         "groups": [{"id": "needed", "title": "New predictions needed",
                     "description": "the old crop shows another fly (or nothing) for a long time"},
                    {"id": "hardly", "title": "Hardly matters", "description": "the old crop differs in 1 to 28 frames"}],
         "source": os.path.abspath(src), "new_root": stage, "experiments": experiments, "items": items,
         "docs": ["docs/" + n for n in sorted(os.listdir(os.path.join(out, "docs")))]}
    with open(os.path.join(out, "set.json"), "w") as handle:
        json.dump(s, handle, indent=1)
    return s


def import_built(build, src, set_id=None, replace=False, **kwargs):
    work = tempfile.mkdtemp(prefix="review_import_")
    try:
        folder = os.path.join(work, "set")
        build(src, folder, **kwargs)
        return import_set(folder, set_id, replace)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def import_swaps18(src=None, set_id=None, replace=False, videos=None):
    return import_built(swaps18_folder, src or lab_paths.SWAP_SCAN_CORRECTIONS, set_id, replace, videos=videos)


def import_crops12x(src=None, set_id=None, replace=False, videos=None, stage=None):
    return import_built(crops12x_folder, src or lab_paths.ITEM35_CLIP_VIDEO, set_id, replace, videos=videos, stage=stage)


# ---- clips ----------------------------------------------------------------------------------------------------------

def clip_dir(set_id):
    if not safe(set_id):
        raise KeyError(set_id)
    return os.path.join(lab_paths.REVIEW_CLIP_CACHE, set_id)


def clip_key(set_id, s, item):
    """Changes with what the clip shows (the item, the rows files it draws, the renderer's version)"""
    h = hashlib.sha1(json.dumps([s["renderer"], RENDER_VERSION[s["renderer"]], item.get("title"), item["experiment"], item["frame"],
                                 item["render"]], sort_keys=True).encode())
    for key in ("before", "after"):
        if item["render"].get(key):
            with open(os.path.join(set_dir(set_id), item["render"][key]), "rb") as handle:
                h.update(handle.read())
    return h.hexdigest()[:16]


def clip_state(set_id, s, item):
    """{key, id, seconds, bytes, made, outdated} of the kept clip, or None"""
    try:
        with open(os.path.join(clip_dir(set_id), item["id"] + ".json")) as handle:
            info = json.load(handle)
    except (OSError, ValueError):
        return None
    if not os.path.exists(os.path.join(clip_dir(set_id), item["id"] + ".mp4")):
        return None
    info["outdated"] = info.get("key") != clip_key(set_id, s, item)
    return info


def make_clip(set_id, s, item, position, on_progress=lambda p: None):
    """Draw one clip in a child process (waits for a free slot); its info"""
    from idtrackerai_validator_server.conflict_video import child_env
    from idtrackerai_validator_server.processes import Tail
    folder = clip_dir(set_id)
    os.makedirs(folder, exist_ok=True)
    exp = s["experiments"][item["experiment"]]
    key = clip_key(set_id, s, item)
    rel = to_relpath(item["experiment"])
    with _slots:
        work = tempfile.mkdtemp(prefix=f".work-{item['id']}-", dir=folder)
        try:
            req = {"item": item, "set_dir": set_dir(set_id), "videos": videos_root(),
                   "video_dirs": [os.path.join(videos_root(), rel), os.path.join(lab_paths.FLYHOSTEL_BACKUP, rel)],
                   "chunksize": exp["chunksize"], "framerate": exp["framerate"], "n_animals": exp["n_animals"],
                   "out": os.path.join(work, "clip.mp4"), "position": position, "threads": 2}
            with open(os.path.join(work, "request.json"), "w") as handle:
                json.dump(req, handle)
            process = subprocess.Popen([sys.executable, *(["-s"] if sys.flags.no_user_site else []), "-m", RENDERERS[s["renderer"]],
                                        "request.json"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                       env=child_env(), cwd=work, **new_session())
            tail, result, error = Tail(process.stderr), None, None
            try:
                for line in process.stdout:
                    try:
                        said = json.loads(line)
                    except ValueError:
                        continue
                    if "progress" in said:
                        on_progress(said["progress"])
                    elif "result" in said:
                        result = said["result"]
                    elif "error" in said:
                        error = said["error"]
                code = process.wait()
            finally:
                end_tree(process, 5)
                process.stdout.close()
            if result is None:
                logger.error("%s: %s", RENDERERS[s["renderer"]], tail.text())
                raise RuntimeError(error or f"the clip process ended with exit code {code}: {tail.text()}")
            info = {**result, "key": key, "made": time.time(), "item": item["id"], "id": f"{item['id']}-{key}"}
            os.replace(req["out"], os.path.join(folder, item["id"] + ".mp4"))
            with open(os.path.join(work, "clip.json"), "w") as handle:
                json.dump(info, handle)
            os.replace(os.path.join(work, "clip.json"), os.path.join(folder, item["id"] + ".json"))
            return info
        finally:
            shutil.rmtree(work, ignore_errors=True)


def start_clips(set_id, item_ids, force=False):
    """A job making the clips of these items that are missing or outdated -> (job or None, already being made {item: job id})"""
    from idtrackerai_validator_server.jobs import start_job
    s = read_set(set_id)
    by_id = {x["id"]: x for x in s["items"]}
    order = [x["id"] for x in s["items"]]
    todo, busy = [], {}
    with _lock:
        for iid in item_ids:
            if iid not in by_id:
                raise KeyError(iid)
            job = _making.get((set_id, iid))
            if job is not None and job.status == "running":
                busy[iid] = job.id
                continue
            state = clip_state(set_id, s, by_id[iid])
            if force or state is None or state["outdated"]:
                todo.append(iid)
        if not todo:
            return None, busy

        def work(job):
            failed = []
            for i, iid in enumerate(todo):
                job.update(i, status="running")
                try:
                    make_clip(set_id, s, by_id[iid], [order.index(iid) + 1, len(order)], on_progress=lambda p, i=i: job.update(i, progress=p))
                    job.update(i, status="done", progress=1.0)
                except Exception as error:
                    logger.exception("Clip of %s %s", set_id, iid)
                    job.update(i, status="failed", error=str(error))
                    failed.append(iid)
                finally:
                    with _lock:
                        if _making.get((set_id, iid)) is job:
                            del _making[(set_id, iid)]
            job.result = {"set": set_id, "made": [x for x in todo if x not in failed], "failed": failed}
            if failed:
                raise RuntimeError(f"{len(failed)} clip(s) could not be made: {', '.join(failed)}")

        title = ", ".join(by_id[x].get("title") or x for x in todo) if len(todo) <= 3 else f"{len(todo)} clips"
        job = start_job(f"Review clips: {title} ({set_id})", [f"item {x}" for x in todo], work)
        for iid in todo:
            _making[(set_id, iid)] = job
        return job, busy


# ---- routes ---------------------------------------------------------------------------------------------------------

def _user():
    from flask import session
    if session.get("user"):
        return session["user"]
    try:
        from idtrackerai_validator_server.gdrive_exchange import read_config
        name = read_config()["annotator"]
    except Exception:
        name = None
    return name or username() or "anonymous"


def item_payload(set_id, s, item, latest):
    with _lock:
        job = _making.get((set_id, item["id"]))
    return {**item, "verdict": latest.get(item["id"]), "clip": clip_state(set_id, s, item),
            "making": job.to_dict() if job is not None and job.status == "running" else None}


def register_review_sets(app):
    from flask import jsonify, request, send_file

    def missing(what="no such review set"):
        return jsonify({"error": what}), 404

    @app.route("/api/review_sets", methods=["GET"])
    def review_sets():
        return jsonify({"sets": list_sets(), "folder": root(), "me": _user()})

    @app.route("/api/review_sets/<set_id>", methods=["GET"])
    def review_set(set_id):
        try:
            s = read_set(set_id)
        except KeyError:
            return missing()
        latest = latest_verdicts(set_id)
        out = {k: v for k, v in s.items() if k != "items"}
        out["items"] = [item_payload(set_id, s, x, latest) for x in s["items"]]
        out["counts"] = counts_of(s, latest)
        out["verdicts_csv"] = os.path.join(set_dir(set_id), "verdicts.csv")
        out["me"] = _user()
        return jsonify(out)

    @app.route("/api/review_sets/<set_id>/verdict", methods=["POST"])
    def review_verdict(set_id):
        body = request.get_json(silent=True) or {}
        try:
            line = record(set_id, str(body.get("item", "")), body.get("verdict"), body.get("note"), _user(), body.get("clip"))
        except KeyError:
            return missing("no such review set or item")
        except ValueError as error:
            return jsonify({"error": str(error)}), 400
        s = read_set(set_id)
        latest = latest_verdicts(set_id)
        item = next(x for x in s["items"] if x["id"] == line["item"])
        return jsonify({"saved": line, "item": item_payload(set_id, s, item, latest), "counts": counts_of(s, latest)})

    @app.route("/api/review_sets/<set_id>/history", methods=["GET"])
    def review_history(set_id):
        try:
            read_set(set_id)
        except KeyError:
            return missing()
        return jsonify({"lines": history(set_id, request.args.get("item") or None)})

    @app.route("/api/review_sets/<set_id>/clips", methods=["POST"])
    def review_clips(set_id):
        body = request.get_json(silent=True) or {}
        items = body.get("items")
        if not isinstance(items, list) or not items:
            return jsonify({"error": "items: a list of item ids"}), 400
        try:
            job, busy = start_clips(set_id, [str(x) for x in items], bool(body.get("force")))
        except KeyError:
            return missing("no such review set or item")
        if job is None:
            return jsonify({"job": None, "busy": busy}), 200
        return jsonify({"job": job.to_dict(), "busy": busy}), 202

    def file_in(folder, name):
        if not safe(name):
            return None
        path = os.path.join(folder, name)
        return path if os.path.isfile(path) else None

    @app.route("/api/review_sets/<set_id>/clip/<item_id>.mp4", methods=["GET"])
    def review_clip(set_id, item_id):
        try:
            path = file_in(clip_dir(set_id), item_id + ".mp4")
        except KeyError:
            path = None
        if path is None:
            return missing("no clip of this item yet")
        return send_file(path, mimetype="video/mp4", conditional=True, as_attachment=request.args.get("download") == "1",
                         download_name=f"{set_id}_{item_id}.mp4", max_age=0)

    @app.route("/api/review_sets/<set_id>/file/<kind>/<name>", methods=["GET"])
    def review_file(set_id, kind, name):
        if kind not in ("images", "docs"):
            return missing("no such file")
        try:
            path = file_in(os.path.join(set_dir(set_id), kind), name)
        except KeyError:
            path = None
        if path is None:
            return missing("no such file")
        mimetype = "text/plain; charset=utf-8" if kind == "docs" else None
        return send_file(path, mimetype=mimetype, max_age=3600)

    @app.route("/api/review_sets/<set_id>/verdicts.csv", methods=["GET"])
    def review_verdicts_csv(set_id):
        try:
            s = read_set(set_id)
        except KeyError:
            return missing()
        path = os.path.join(set_dir(set_id), "verdicts.csv")
        if not os.path.exists(path):
            write_csv(set_id, s)
        return send_file(path, mimetype="text/csv", as_attachment=True, download_name=f"{set_id}_verdicts.csv", max_age=0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for name, helptext in (("import-swaps18", "the swap scan of 2026-12 ($SWAP_SCAN_CORRECTIONS)"),
                           ("import-crops12x", "the 55 redone 12X clips of item 35 ($ITEM35_CLIP_VIDEO; new crops in $ITEM35_STAGE)"),
                           ("import", "a folder in the set format (set.json, rows/, ...)")):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("source", nargs="?" if name != "import" else None)
        p.add_argument("--id")
        p.add_argument("--replace", action="store_true", help="import again over a set of the same id, keeping its verdicts")
    sub.add_parser("list")
    c = sub.add_parser("verdicts", help="verdicts.csv of a set")
    c.add_argument("set")
    z = ap.parse_args(argv)
    if z.command in ("import-swaps18", "import-crops12x", "import"):
        fn = {"import-swaps18": import_swaps18, "import-crops12x": import_crops12x, "import": import_set}[z.command]
        s = fn(z.source, z.id, z.replace)
        print(f"imported {s['id']}: {len(s['items'])} items of {len(s['experiments'])} experiments into {set_dir(s['id'])}")
    elif z.command == "list":
        for s in list_sets():
            print(f"{s['id']}\t{s['items']} items\t{s['counts']}\t{s['title']}")
    else:
        path = write_csv(z.set, read_set(z.set))
        with open(path) as handle:
            sys.stdout.write(handle.read())


if __name__ == "__main__":
    main()
