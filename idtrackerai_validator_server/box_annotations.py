"""Box annotations: validation of multi-fly experiments in the app (the "Annotate" tab), CVAT kept as fallback.

A person checks the frames where tracking could be wrong and leaves, on each, one box per fly
labelled with its local identity (1..N, the labels of the CVAT tasks), or a tag (FMB,
NEW-FRAGMENT, CROSSING, the CVAT tag vocabulary of flyhostel's cross_machine_human). Boxes are
kept per experiment in a sidecar database, <basedir>/flyhostel/validation/validator_annotations.db:

    boxes   (frame_number, x0, y0, x1, y1, label)     label "" = not assigned (ignored, as UNASSIGNED in CVAT)
    frames  (frame_number, author, updated, n_boxes)   frames saved by a person: the annotated frames
    log     (t, author, frame_number, boxes JSON)      every save, for audit

Coordinates are those of the original frame (no CVAT resize). flyhostel reads the database with
`integrate-human-annotations --source validator` (flyhostel/data/human_validation/cvat/validator_annotations.py),
which turns each box into the rectangle contour CVAT exports, so the integration is the same.

A frame not saved yet is proposed, when `yolov7-cvat propose` ran on the experiment ("Propose" button: the
detections and identity solver of the CVAT pipeline's `predict --assign` + `complete`, written to the tables
proposal_frames / proposals / proposal_runs of the same database), from those proposals: boxes with the solver's
identity, a note and its confidence, and the frame's flags (what a person has to check, the CVAT issues). Otherwise
from the machine tables (ROI_0 + IDENTITY, never _VAL: the integration crosses the boxes with the machine data):
one box per row, the bounding box of the segmented blob holding its centroid (at least MIN_BOX px) labelled with its
local identity (0 → not assigned).

Frames to check: the failed scenes of the validation pipeline's scene_qc.csv (make-identogram +
auto-annotate-qc, as vsc-scripts' manual/validation/main.sh, made by Prepare scenes; scenes ≤ MAX_SCENE_LENGTH frames
as export-images; the QC tab's runs of bad frames are not used). Plus the unsure chunk boundaries (`unsure_boundaries`): the integration links each
fly of a chunk to the next by its nearest centroid (flyhostel's make_identity_table), which can go wrong when a fly
is missing on either side, jumps, or another fly is almost as close; those boundaries are added as scenes of
2 × BOUNDARY_CONTEXT frames (or their reason appended to a scene that already covers them).

Routes
    GET    /api/annotate/scenes              scenes to check, annotated frames, labels, the database, the frames
                                             still with problems after the last integration (validator_problem_frames.csv),
                                             the checks of the last integrate / save (integration_checks.json, read_checks)
    GET    /api/annotate/frame/<n>           saved boxes or the proposal (?proposal=1: always; =tracking: idtrackerai's,
                                             not the solver's), machine rows, local id → identity, flags
    GET    /api/annotate/boxes?frames=n,n    the same answers of several frames, the first asked first
    POST   /api/annotate/frame/<n>           {"boxes": [{x0, y0, x1, y1, label}]} saves the frame
    DELETE /api/annotate/frame/<n>           the frame is no longer annotated
    POST   /api/annotate/propose             job running `yolov7-cvat propose` (YOLO + identity solver) on the scenes
    POST   /api/annotate/integrate           {"mode": "integrate" | "save", "start_zt", "end_zt", "range",
                                             "allow_fragment_identity_conflicts"}: job running flyhostel's
                                             integrate-human-annotations / save-human-annotations. Without
                                             ZT, integrate covers every tracked chunk (--fn-interval), or the annotated
                                             frames with "range": "annotated"; save writes what was integrated, and
                                             refuses (exit code SAVE_REFUSED) when a fragment carries more than one
                                             identity, unless "allow_fragment_identity_conflicts"
                                             Save first compares what it writes with the _VAL tables
                                             (save_plan): 409 {"drop"} when frames saved there would be lost,
                                             unless "allow_drop"
    GET    /api/annotate/save_plan           ?start_zt=&end_zt=: what save would write and drop
    POST   /api/annotate/integrate/stop      kills the running integration / write of the loaded experiment
"""
import bisect
import csv
import glob
import json
import logging
import os
import re
import sqlite3
import subprocess
import signal
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import cv2
import numpy as np
from flask import Response, jsonify, request, session

from idtrackerai_validator_server import annotate_workers, continuity, links, scene_scorer, tracking_rows, zt_origin
from idtrackerai_validator_server import fragment_labels
from idtrackerai_validator_server.blob_halves import BlobHalves, blob_at, cut, file_contours
from idtrackerai_validator_server.compat import get_number_of_animals
from idtrackerai_validator_server.experiments import is_validated, to_flat
from idtrackerai_validator_server.oscompat import SIGKILL, env_executable, env_path, kill_tree, new_session, posix_relpath, username
from idtrackerai_validator_server.jobs import _jobs, start_job
from idtrackerai_validator_server.exchange_bundle import bundle_info, read_bundle_scenes
from idtrackerai_validator_server import lab_paths

logger = logging.getLogger(__name__)

DB_NAME = "validator_annotations.db"
TAGS = ["FMB", "NEW-FRAGMENT", "CROSSING"]
MIN_BOX = 50               # px: a proposal covers at least the square flyhostel uses for YOLO rows
PAD = 4                    # px around the segmented blob
MAX_SCENE_LENGTH = 5000    # as flyhostel's export-images
VALIDATION_ENV = lab_paths.FLYHOSTEL_VALIDATION_ENV
CONTINUITY_VERSION = 1 if lab_paths.ANNOTATE_CONTINUITY_VERSION == "1" else 2   # continuity proposal by default
SPLIT_MERGED = lab_paths.ANNOTATE_SPLIT_MERGED == "1"   # continuity v2: merged blobs split in two boxes by default
YOLOV7_CVAT = lab_paths.YOLOV7_CVAT

_lock = threading.Lock()
_integrating = {}          # experiment -> job id
_proposing = {}            # experiment -> job id
_preparing = {}            # experiment -> job id
_integration_procs = {}    # experiment -> Popen of the running integrate / save
_stopped = set()           # job ids stopped by a person

# Chunk boundaries the integration may link wrongly (flyhostel's make_identity_table: each fly of the last frame of
# chunk c goes, in local identity order, to the nearest free fly of the first frame of c + 1). Measured on
# FlyHostel1_3X_2026-08-28: the chosen fly is ≤ 13 px away, the next candidate ≥ 76 px further.
BOUNDARY_JUMP_PX = 30      # chosen fly further than this: the fly moved a lot or the link is wrong
BOUNDARY_MARGIN_PX = 50    # second candidate less than this further than the chosen one: ambiguous
BOUNDARY_CONTEXT = 3       # frames shown on each side of the boundary
_boundary_cache = {}       # dbfile -> (mtime, n_animals, [(frame, reason)])
_boundary_running = set()  # dbfiles being checked in the background
PREPARE_VERSION = "v4.0"  # validation_version.txt, as vsc-scripts/manual/validation/main.sh
TIME_WINDOW_LENGTH = 0.002   # make-identogram, as main.sh
PREPARE_JOBS = int(os.environ.get("PREPARE_N_JOBS", "10"))   # auto-annotate-qc cores
# make-identogram draws one mp4 per scene (flyhostel/validation/movies, 5 GB and ~2.4 h of an 18X's Prepare scenes) for
# CVAT's export-images; the Annotate tab reads only scene_qc.csv. --no-videos (flyhostel >= 1b91044) writes
# the scenes' csv / manifest only, which give auto-annotate-qc the same scenes. PREPARE_VIDEOS=1 keeps the videos.
PREPARE_VIDEOS = os.environ.get("PREPARE_VIDEOS", "0") == "1"
# Prepare scenes runs per experiment (one at a time each, any number of experiments at once); each run is
# make-identogram then auto-annotate-qc with PREPARE_JOBS processes. Beyond PREPARE_MAX_RUNNING runs at once the
# others wait for a free slot (stage "waiting for …"): 3 x 10 processes on cv3's 64 cores, often at load 60-160
PREPARE_MAX_RUNNING = max(1, int(os.environ.get("PREPARE_MAX_RUNNING", "3")))
_prepare_slots = threading.BoundedSemaphore(PREPARE_MAX_RUNNING)
_prepare_lock = threading.Lock()   # check + start of a Prepare scenes job of one experiment
_supports_cache = {}       # (executable, mtime) -> bool


def _supports_option(executable, option):
    """Does the executable's --help list option (cached per executable mtime; an older flyhostel lacks it)."""
    try:
        key = (executable, option, os.path.getmtime(executable))
    except OSError:
        return False
    if key not in _supports_cache:
        try:
            out = subprocess.run([executable, "--help"], capture_output=True, text=True, timeout=120,
                                 env=dict(os.environ, PATH=env_path(VALIDATION_ENV))).stdout
            _supports_cache[key] = option in out
        except (OSError, subprocess.SubprocessError):
            _supports_cache[key] = False
    return _supports_cache[key]


def _validation_folder(basedir):
    return os.path.join(basedir, "flyhostel", "validation")


def sidecar_path(basedir):
    return os.path.join(_validation_folder(basedir), DB_NAME)


def _connect(basedir, create=False):
    path = sidecar_path(basedir)
    if not create and not os.path.exists(path):
        return None
    return connect_path(path)


_schemas = {}    # path -> (inode, schema version) found to be as below: a frame's answer need not check it again


def connect_path(path):
    """An annotations database (the sidecar or a copy of it, gdrive_exchange.py), made / upgraded to the schema"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    con = sqlite3.connect(path, timeout=30)
    if _schemas.get(path) == _schema(con, path):
        return con
    con.executescript("""
        CREATE TABLE IF NOT EXISTS boxes (frame_number INTEGER, x0 REAL, y0 REAL, x1 REAL, y1 REAL, label TEXT);
        CREATE INDEX IF NOT EXISTS boxes_fn ON boxes (frame_number);
        CREATE TABLE IF NOT EXISTS frames (frame_number INTEGER PRIMARY KEY, author TEXT, updated REAL, n_boxes INTEGER);
        CREATE TABLE IF NOT EXISTS log (t REAL, author TEXT, frame_number INTEGER, boxes TEXT);
        CREATE TABLE IF NOT EXISTS proposal_frames (frame_number INTEGER PRIMARY KEY, flags TEXT);
        CREATE TABLE IF NOT EXISTS proposals (frame_number INTEGER, x0 REAL, y0 REAL, x1 REAL, y1 REAL, label TEXT,
                                              note TEXT, confidence TEXT);
        CREATE INDEX IF NOT EXISTS proposals_fn ON proposals (frame_number);
        CREATE TABLE IF NOT EXISTS proposal_runs (t REAL, model TEXT, scenes INTEGER, frames INTEGER, summary TEXT);
        CREATE TABLE IF NOT EXISTS accept_batches (id INTEGER PRIMARY KEY, t REAL, author TEXT, note TEXT,
                                                   continuity INTEGER, method TEXT, scenes TEXT, frames INTEGER,
                                                   skipped TEXT, ended REAL, undone REAL);
        CREATE TABLE IF NOT EXISTS accept_frames (batch INTEGER, frame_number INTEGER);
        CREATE INDEX IF NOT EXISTS accept_frames_batch ON accept_frames (batch);
        CREATE TABLE IF NOT EXISTS tracking_batches (id INTEGER PRIMARY KEY, t REAL, author TEXT, after INTEGER,
                                                     first INTEGER, last INTEGER, frames INTEGER, undone REAL);
        CREATE TABLE IF NOT EXISTS tracking_frames (batch INTEGER, frame_number INTEGER, t REAL, prev_author TEXT,
                                                    prev_updated REAL, prev_boxes TEXT);
        CREATE INDEX IF NOT EXISTS tracking_frames_batch ON tracking_frames (batch);
    """ + fragment_labels.SCHEMA)
    # track: id of the track a box belongs to (drawn with "New track": carried to the next frame until hidden), or NULL
    if "track" not in [r[1] for r in con.execute("PRAGMA table_info(boxes)")]:
        con.execute("ALTER TABLE boxes ADD COLUMN track TEXT")
    # fragment: the idtrackerai fragment a box says it is of (the detection's half of a merged blob split in two,
    # whose box may not hold the blob's centroid), or NULL: the row inside the box (box_fragments)
    if "fragment" not in [r[1] for r in con.execute("PRAGMA table_info(boxes)")]:
        con.execute("ALTER TABLE boxes ADD COLUMN fragment INTEGER")
    if "split" not in [r[1] for r in con.execute("PRAGMA table_info(accept_batches)")]:
        con.execute("ALTER TABLE accept_batches ADD COLUMN split INTEGER")
    # kind of a tracking batch: NULL = idtrackerai's boxes to the end of the scene, 'repair' = boxes left behind put back
    # on their flies (stale_boxes.py; labels: those moved, JSON)
    if "kind" not in [r[1] for r in con.execute("PRAGMA table_info(tracking_batches)")]:
        con.execute("ALTER TABLE tracking_batches ADD COLUMN kind TEXT")
        con.execute("ALTER TABLE tracking_batches ADD COLUMN labels TEXT")
    _schemas[path] = _schema(con, path)
    return con


def _schema(con, path):
    """What changes when the file is another one or its tables / columns change"""
    return os.stat(path).st_ino, con.execute("PRAGMA schema_version").fetchone()[0]


BOX_COLUMNS = ("x0", "y0", "x1", "y1", "label", "track", "fragment")


def read_boxes(con, where="", args=()):
    """{frame: [box as saved: x0, y0, x1, y1, label[, track][, fragment]]} of the annotated frames in saving order;
    where: on f.frame_number. Reads an older annotations database (opened read-only, no fragment / track) too."""
    have = {r[1] for r in con.execute("PRAGMA table_info(boxes)")}
    cols = ", ".join(f"b.{c}" if c in have else f"NULL AS {c}" for c in BOX_COLUMNS)
    out = {}
    for fn, *values in con.execute(f"SELECT b.frame_number, {cols} FROM boxes b JOIN frames f ON f.frame_number = "
                                   f"b.frame_number {where} ORDER BY b.frame_number, b.rowid", args):
        out.setdefault(fn, []).append(make_box(values))
    return out


def make_box(values):
    """A box dict of its BOX_COLUMNS (track / fragment only when set)"""
    box = dict(zip(BOX_COLUMNS, values))
    box["label"] = box["label"] or ""
    for key in ("track", "fragment"):
        if box[key] is None or box[key] == "":
            del box[key]
    return box


def insert_boxes(con, frame_number, boxes):
    con.executemany("INSERT INTO boxes (frame_number, x0, y0, x1, y1, label, track, fragment) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    [(frame_number, *(b.get(c) for c in BOX_COLUMNS)) for b in boxes])


def _machine_rows(dbfile, frame_number):
    """idtrackerai's detections of a frame, in in_frame_index order (tracking_rows.py: its block is read once)"""
    return [{"in_frame_index": a, "x": x, "y": y, "fragment": f, "modified": m or 0,
             "local_identity": lid, "identity": ident}
            for a, x, y, f, m, _, lid, ident in tracking_rows.rows_of(dbfile, (frame_number,)).get(frame_number, [])]


def box_fragments(boxes, rows):
    """idtrackerai fragment of each box: the machine row whose centroid is inside the box, nearest its centre,
    one row per box (as the client's fragmentsOf) -> [fragment or None]. Tag boxes (FMB, NEW-FRAGMENT, CROSSING)
    take no row. A row inside a box with a local identity that got no row of its own is one blob holding two
    flies (a crossing): its fragment is given to neither box, or a label given to one fly would be carried
    through the fragment to the other. Except when a box says whose the blob's fragment is ("fragment": the
    detection's half of a merged blob split in two, continuity.linked_rows): that box takes it, the other none."""
    def inside(b, r):
        return b["x0"] <= r["x"] <= b["x1"] and b["y0"] <= r["y"] <= b["y1"]

    def is_lid(b):
        return str(b.get("label") or "").isdigit()

    linked = continuity.linked_rows([{**b, "fragment": None} if b.get("label") in TAGS else b for b in boxes],
                                    [(r["x"], r["y"], None, r.get("fragment")) for r in rows])
    pairs = []
    for i, b in enumerate(boxes):
        if b.get("label") in TAGS or i in linked:
            continue
        for j, r in enumerate(rows):
            if r.get("fragment") is None or not inside(b, r):
                continue
            pairs.append((((r["x"] - (b["x0"] + b["x1"]) / 2) ** 2 + (r["y"] - (b["y0"] + b["y1"]) / 2) ** 2), i, j))
    pairs.sort()
    row_of, used = [linked.get(i) for i in range(len(boxes))], set(linked.values())
    for _, i, j in pairs:
        if row_of[i] is None and j not in used:
            row_of[i] = j
            used.add(j)
    shared = set()
    for i, b in enumerate(boxes):
        if row_of[i] is None and is_lid(b):
            for k, j in enumerate(row_of):
                if j is not None and k not in linked and inside(b, rows[j]):
                    shared.update((i, k))
                    break
    return [None if j is None or i in shared else int(rows[j]["fragment"]) for i, j in enumerate(row_of)]


def tag_fragments(boxes, rows):
    """Fragments a NEW-FRAGMENT tag splits in this frame: per tag box, the machine row whose centroid is inside it,
    nearest its centre (flyhostel's integration gives that fly a new fragment from the tagged frame to the end of the
    chunk)."""
    out = set()
    for b in boxes:
        if b.get("label") != "NEW-FRAGMENT":
            continue
        cx, cy = (b["x0"] + b["x1"]) / 2, (b["y0"] + b["y1"]) / 2
        inside = [r for r in rows if r.get("fragment") is not None
                  and b["x0"] <= r["x"] <= b["x1"] and b["y0"] <= r["y"] <= b["y1"]]
        if inside:
            r = min(inside, key=lambda r: (r["x"] - cx) ** 2 + (r["y"] - cy) ** 2)
            out.add(int(r["fragment"]))
    return out


def segment_key(fragment, frame_number, splits):
    """Key of the stretch of a fragment holding that frame: "<fragment>" up to its first NEW-FRAGMENT tag, then
    "<fragment>@<frame of the last tag at or before it>". Labels are carried within a stretch only.
    splits: {fragment: [frames]}"""
    if fragment is None:
        return None
    start = max((f for f in splits.get(fragment, ()) if f <= frame_number), default=None)
    return str(fragment) if start is None else f"{fragment}@{start}"


def _saved_chunk(con, dbfile, chunk, chunksize, skip=None):
    """Saved boxes of a chunk ({frame: [box]}, but `skip`) and the machine rows of those frames"""
    lo, hi = chunk * chunksize, (chunk + 1) * chunksize
    boxes = read_boxes(con, "WHERE b.frame_number >= ? AND b.frame_number < ?", (lo, hi))
    boxes.pop(skip, None)
    return boxes, _fragment_rows(dbfile, sorted(boxes))


def _fragment_rows(dbfile, frames):
    """{frame: [{x, y, fragment}]} of the machine rows of some frames"""
    return {fn: [{"x": r[tracking_rows.X], "y": r[tracking_rows.Y], "fragment": r[tracking_rows.FRAGMENT]} for r in rows]
            for fn, rows in tracking_rows.rows_of(dbfile, frames).items()}


def _splits(boxes, rows):
    """{fragment: [frames]} of the NEW-FRAGMENT tags of these saved frames"""
    splits = {}
    for fn in sorted(boxes):
        for frag in tag_fragments(boxes[fn], rows.get(fn, [])):
            splits.setdefault(frag, []).append(fn)
    return splits


_chunk_labels = {}   # (sidecar, dbfile, chunk) -> (key, {frame: (updated, its labels, its tags' fragments)}, (labels, splits))


def _frame_labels(boxes, rows):
    """([(fragment, label)], [fragments its NEW-FRAGMENT tags split]) of a saved frame"""
    return ([(frag, b["label"]) for b, frag in zip(boxes, box_fragments(boxes, rows)) if frag is not None and b["label"].isdigit()],
            sorted(tag_fragments(boxes, rows)))


def chunk_fragment_labels(con, dbfile, chunk, chunksize, sidecar):
    """The local identities a person gave in the saved frames of a chunk, per stretch of idtrackerai fragment
    (`segment_key`: the integration spreads each through its fragment, split by NEW-FRAGMENT tags):
    ({key: [(frame_number, label)]}, splits {fragment: [frames]}). Cached until a frame of the chunk is saved or
    unsaved: then only the frames that changed are read again."""
    lo, hi = chunk * chunksize, (chunk + 1) * chunksize
    here = "FROM frames WHERE frame_number >= ? AND frame_number < ?"
    cache_key = (sidecar, dbfile, chunk)
    key = (*con.execute(f"SELECT COUNT(*), MAX(updated), TOTAL(updated), TOTAL(frame_number) {here}", (lo, hi)).fetchone(),
           tracking_rows.stamp(dbfile))
    hit = _chunk_labels.get(cache_key)
    if hit and hit[0] == key:
        return hit[2]
    updated = dict(con.execute(f"SELECT frame_number, updated {here} ORDER BY frame_number", (lo, hi)))
    # read before the frames: a save meanwhile makes the key differ, so it is seen the next time
    known = {fn: f for fn, f in hit[1].items() if updated.get(fn, -1) == f[0]} if hit and hit[0][-1] == key[-1] else {}
    new = [fn for fn in updated if fn not in known]
    for k in range(0, len(new), 500):
        part = new[k:k + 500]
        found = read_boxes(con, f"WHERE b.frame_number IN ({','.join('?' * len(part))})", part)
        rows = _fragment_rows(dbfile, part)
        for fn in part:
            known[fn] = (updated[fn], *_frame_labels(found.get(fn, []), rows.get(fn, [])))
    splits, labels = {}, {}
    for fn in updated:
        for frag in known[fn][2]:
            splits.setdefault(frag, []).append(fn)
    for fn in updated:
        for frag, label in known[fn][1]:
            labels.setdefault(segment_key(frag, fn, splits), []).append((fn, label))
    _chunk_labels[cache_key] = (key, known, (labels, splits))
    return labels, splits


def inherit_labels(boxes, rows, labels, frame_number, splits=None):
    """Boxes of a proposal whose fragment a person labelled in another saved frame of the chunk take that
    label (from the nearest saved frame before, else after), marked inherited = that frame; a local
    identity already on another box swaps with it."""
    if not labels:
        return boxes
    out = [dict(b) for b in boxes]
    splits = dict(splits or {})
    here = tag_fragments(out, rows)     # this frame's own tags (a proposal has none)
    for frag in here:
        splits[frag] = sorted(set(splits.get(frag, [])) | {frame_number})
    for i, frag in enumerate(box_fragments(out, rows)):
        frag = segment_key(frag, frame_number, splits)
        if frag is None or frag not in labels:
            continue
        before = [(fn, lab) for fn, lab in labels[frag] if fn < frame_number]
        after = [(fn, lab) for fn, lab in labels[frag] if fn > frame_number]
        if not before and not after:
            continue
        fn, label = before[-1] if before else after[0]
        old = out[i]["label"]
        if old != label:
            for j, b in enumerate(out):
                if j != i and b["label"] == label:
                    b["label"] = old if old.isdigit() else ""
                    b.pop("inherited", None)
        out[i]["label"] = label
        out[i]["inherited"] = fn
    return out


def fragment_row_labels(rows, labels, splits, frame_number):
    """Each machine row gets the local identity a person gave its fragment stretch in ANOTHER saved frame of the
    chunk ("label", "label_from" = that frame: the last one before, else the first after; the rule label_check's
    simulate follows for flyhostel's integration, which spreads each fragment's label over all its rows). The
    frame's own boxes are left to the client (they may be being edited); rows without get nothing (the integration
    keeps idtrackerai's local identity). In place, -> rows."""
    for r in rows:
        if r.get("fragment") is None:
            continue
        found = [(fn, lab) for fn, lab in labels.get(segment_key(int(r["fragment"]), frame_number, splits), ())
                 if fn != frame_number]
        if not found:
            continue
        before = [x for x in found if x[0] < frame_number]
        r["label_from"], r["label"] = before[-1] if before else found[0]
    return rows


YOLO_SQUARE = 25       # px, half of flyhostel's YOLO_CONTOUR_SIZE: rows made by YOLO are matched with squares (label_check.SQUARE)
OUTLINE_EPSILON = 1.0  # px of approxPolyDP for the outlines sent to the browser


def frame_outlines(state, frame_number):
    """The outlines the integration matches the boxes of a frame with (flyhostel's match_boxes, label_check.exact_match):
    a square of 2 x YOLO_SQUARE around every row when a row of the frame was made by YOLO, else the blobs segmented
    with idtrackerai. -> {"kind": "squares" | "blobs", "outlines": [[[x, y], ...]]}"""
    rows = _machine_rows(state["dbfile"], frame_number)
    if any(r.get("modified") == 1 for r in rows):
        q = YOLO_SQUARE
        return {"kind": "squares", "outlines": [[[r["x"] - q, r["y"] - q], [r["x"] + q, r["y"] - q], [r["x"] + q, r["y"] + q],
                                                  [r["x"] - q, r["y"] + q]] for r in rows]}
    out = []
    for c in state["contours"](frame_number) or []:
        p = np.asarray(c, dtype=np.int32).reshape(-1, 1, 2)
        if len(p) < 3:
            continue
        p = cv2.approxPolyDP(p, OUTLINE_EPSILON, True).reshape(-1, 2)
        out.append(p.tolist())
    return {"kind": "blobs", "outlines": out}


def relabel_by_fragment(boxes, fragments, mapping, displaced=None):
    """Boxes with the labels of `mapping` (segment key -> local identity) on the boxes of those fragment stretches
    (`fragments`: their keys); a local identity already on another box swaps with it (as in the app).
    displaced: a list given gets (box index, label it was given) of the boxes the swaps gave another label.
    -> (boxes, changed)"""
    out = [dict(b) for b in boxes]
    changed = False
    for frag, label in mapping.items():
        if frag not in fragments:
            continue
        i = fragments.index(frag)
        old = out[i]["label"]
        if old == label:
            continue
        for j, b in enumerate(out):
            if j != i and b["label"] == label:
                b["label"] = old if old.isdigit() else ""
                if displaced is not None:
                    displaced.append((j, b["label"]))
        out[i]["label"] = label
        changed = True
    return out, changed


def relabel_chunk(con, dbfile, chunk, chunksize, mapping, skip, author, skip_tags=(), conflicts=None):
    """`mapping` (segment key -> local identity) written into every saved frame of the chunk (but `skip`) holding a
    box of those fragment stretches. skip_tags: the fragments the NEW-FRAGMENT tags of frame `skip` split, as the
    person has it now (maybe not saved yet). -> frames changed

    A box holding a label of the mapping swaps it with the fragment's former label (as in the app). That is a guess:
    it is right only when the fragment's former label is the same in every frame. When the swaps would give one stretch
    (not in the mapping) different labels in different frames, they are not spread: its boxes there are left without
    label ("") and the stretch is added to `conflicts` (a list given: {fragment, labels {label: [frames]}, cleared
    [frames]}). Until v1.38.1 the former label was always
    given: in FlyHostel3_18X_2026-11-23 chunk 72 fragment 6 at 1024597 gave fragment 76 the labels 11 in frame 1027050
    and 16 in 1027051, the two labels fly 6's box had there."""
    boxes, rows = _saved_chunk(con, dbfile, chunk, chunksize, skip=skip)
    if not boxes:
        return []
    splits = _splits(boxes, rows)
    for frag in skip_tags:
        splits[frag] = sorted(set(splits.get(frag, [])) | {skip})
    plan = {}
    for fn, bs in boxes.items():
        keys = [segment_key(f, fn, splits) for f in box_fragments(bs, rows.get(fn, []))]
        displaced = []
        new, did = relabel_by_fragment(bs, keys, mapping, displaced)
        if did:
            plan[fn] = (keys, new, displaced)
    # the labels the swaps would give each stretch not in the mapping, frame by frame
    given = {}
    for fn, (keys, new, displaced) in plan.items():
        for j, label in displaced:
            if keys[j] is not None and keys[j] not in mapping:
                given.setdefault(keys[j], {})[fn] = label
    for key, frames in given.items():
        labels = {}
        for fn, label in frames.items():
            if label.isdigit():
                labels.setdefault(label, []).append(fn)
        if len(labels) < 2:
            continue
        for fn in frames:
            keys, new, _ = plan[fn]
            new[keys.index(key)]["label"] = ""
        logger.warning("Relabel of chunk %s: the swaps would give fragment %s the labels %s; its boxes in frames %s left "
                       "without label", chunk, key, sorted(labels), sorted(frames))
        if conflicts is not None:
            conflicts.append({"fragment": key, "labels": {k: sorted(v) for k, v in sorted(labels.items())}, "cleared": sorted(frames)})
    now, changed = time.time(), []
    for fn, (keys, new, _) in sorted(plan.items()):
        con.execute("DELETE FROM boxes WHERE frame_number = ?", (fn,))
        insert_boxes(con, fn, new)
        con.execute("UPDATE frames SET author = ?, updated = ? WHERE frame_number = ?", (author, now, fn))
        con.execute("INSERT INTO log VALUES (?, ?, ?, ?)", (now, author, fn, json.dumps(new)))
        changed.append(fn)
    return changed


def fragment_events(dbfile, frame_number, chunksize):
    """idtrackerai fragments starting / ending at this frame (not present in the previous / next frame of the
    chunk): where a track was lost or picked up, so where identities switch"""
    frags = {fn: {int(r[tracking_rows.FRAGMENT]) for r in rows if r[tracking_rows.FRAGMENT] is not None}
             for fn, rows in tracking_rows.rows_of(dbfile, range(frame_number - 1, frame_number + 2)).items()}
    here = frags.get(frame_number, set())
    chunk = frame_number // chunksize
    starts = sorted(here - frags.get(frame_number - 1, set())) if (frame_number - 1) // chunksize == chunk else []
    ends = sorted(here - frags.get(frame_number + 1, set())) if (frame_number + 1) // chunksize == chunk else []
    return {"starts": starts, "ends": ends}


_start_hours = {}   # dbfile -> seconds since 00:00 of the first day at frame_time 0 (zt_origin.clock_origin_s)


def _clock(dbfile, frame_number):
    """Seconds since 00:00 of the recording's first day on the clock of the folder names (UTC) at that frame,
    or None: imgstore's frame_time (STORE_INDEX, ms) counts from the folder name's start (zt_origin: flyhostel's
    get_frame_time_origin, the origin of flyhostel's --start-zt / --end-zt), as the Group viewer's ZT. Until
    v1.32.0 date_time floored to the hour: 1 h late for recordings created an hour after their folder's start."""
    try:
        if dbfile not in _start_hours:
            _start_hours[dbfile] = zt_origin.clock_origin_s(dbfile)
        t = tracking_rows.frame_time(dbfile, frame_number)
    except (sqlite3.Error, OSError, TypeError, ValueError) as error:
        logger.warning("No time for frame %s: %s", frame_number, error)
        return None
    return None if t is None else _start_hours[dbfile] + t / 1000


def _clocks(dbfile, frame_numbers):
    """_clock of many frames in few queries: {frame_number: seconds} (frames without time left out)."""
    frames = sorted(set(int(f) for f in frame_numbers))
    if not frames:
        return {}
    first = _clock(dbfile, frames[0])     # also caches the start hour
    if first is None:
        return {}
    out = {}
    try:
        with sqlite3.connect(f"file:{dbfile}?mode=ro", uri=True, timeout=5) as conn:
            for k in range(0, len(frames), 900):
                part = frames[k:k + 900]
                rows = conn.execute(
                    f"SELECT frame_number, frame_time FROM STORE_INDEX WHERE frame_number IN ({','.join('?' * len(part))})",
                    part)
                out.update({fn: _start_hours[dbfile] + t / 1000 for fn, t in rows if t is not None})
    except sqlite3.Error as error:
        logger.warning("No times for the scenes: %s", error)
    return out


_links = OrderedDict()   # (dbfile, its stamp, chunk) -> {local identity: identity}
_links_lock = threading.Lock()


def _concatenation(dbfile, chunk):
    """local identity -> identity in that chunk (kept until the database changes)"""
    key = (dbfile, tracking_rows.stamp(dbfile), chunk)
    hit = _links.get(key)
    if hit is not None:
        return dict(hit)
    con = sqlite3.connect(f"file:{dbfile}?mode=ro", uri=True)
    try:
        rows = con.execute("SELECT local_identity, identity FROM CONCATENATION WHERE chunk = ?", (chunk,)).fetchall()
    except sqlite3.OperationalError as error:
        if "no such table" not in str(error):      # busy: not an answer to keep
            return {}
        rows = []
    except sqlite3.Error:
        return {}
    finally:
        con.close()
    found = {int(lid): int(ident) for lid, ident in rows if lid is not None and ident is not None}
    with _links_lock:
        _links[key] = found
        while len(_links) > 500:
            _links.popitem(last=False)
    return dict(found)


def propose(rows, contours, width, height):
    """One box per machine row: the bounding box of the blob holding its centroid (else the
    nearest within 20 px), at least MIN_BOX px wide and high, labelled with the local identity.
    Flies touching make one blob holding several centroids: each of them gets instead a box centred
    on its centroid, of the median size of the frame's single-fly boxes."""
    polys = [np.asarray(c, dtype=np.float32).reshape((-1, 1, 2)) for c in contours if len(c) >= 3]
    found = []
    for row in rows:
        x, y = float(row["x"]), float(row["y"])
        best, best_d = None, -20.0
        for k, poly in enumerate(polys):
            d = cv2.pointPolygonTest(poly, (x, y), True)
            if d > best_d:
                best, best_d = k, d
        found.append((row, x, y, best))
    holders = {}
    for _, _, _, k in found:
        if k is not None:
            holders[k] = holders.get(k, 0) + 1

    def blob_box(k):
        bx, by, bw, bh = cv2.boundingRect(polys[k].astype(np.int32))
        return bx - PAD, by - PAD, bx + bw + PAD, by + bh + PAD

    single = [blob_box(k) for k, n in holders.items() if n == 1]
    if single:
        fly_w = float(np.median([x1 - x0 for x0, _, x1, _ in single]))
        fly_h = float(np.median([y1 - y0 for _, y0, _, y1 in single]))
    else:
        fly_w = fly_h = float(MIN_BOX)
    boxes = []
    for row, x, y, k in found:
        if k is not None and holders[k] == 1:
            x0, y0, x1, y1 = blob_box(k)
        elif k is not None:
            x0, y0, x1, y1 = x - fly_w / 2, y - fly_h / 2, x + fly_w / 2, y + fly_h / 2
        else:
            x0, y0, x1, y1 = x, y, x, y
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        half_w, half_h = max(x1 - x0, MIN_BOX) / 2, max(y1 - y0, MIN_BOX) / 2
        lid = row["local_identity"]
        boxes.append({
            "x0": max(0.0, cx - half_w), "y0": max(0.0, cy - half_h),
            "x1": min(float(width), cx + half_w), "y1": min(float(height), cy + half_h),
            "label": str(int(lid)) if lid else "",
        })
    return boxes


def split_boxes(x, y, contours, halves, fly_w, fly_h, width, height):
    """Two boxes [(fly, x0, y0, x1, y1)] of a merged blob (continuity.RunV2 splits: halves [(fly, x, y)] either side of
    the centroid (x, y)): the blob holding the centroid cut in two across its major axis, each half's bounding box
    (+ PAD, at least MIN_BOX), the half nearer a fly's point being that fly's; without the blob, boxes of the frame's
    fly size on the points. On 12X (2609 splits of saved frames): median 7.8 px from the person's box, IoU >= 0.5 in
    87 % (the points with fly-size boxes: 75 %; the blob's box for one fly, today: 8 %)."""
    blob = blob_at(contours, x, y)
    parts = cut(blob) if blob is not None else None
    out = []
    if parts is not None:
        parts = parts[:2]
        (lab_a, xa, ya), (lab_b, xb, yb) = halves

        def off(k):      # flies a, b on halves k, 1 - k
            (ax, ay), (bx, by) = parts[k].mean(0), parts[1 - k].mean(0)
            return np.hypot(ax - xa, ay - ya) + np.hypot(bx - xb, by - yb)
        ka = 0 if off(0) <= off(1) else 1
        for lab, q in ((lab_b, parts[1 - ka]), (lab_a, parts[ka])):
            x0, y0 = q.min(0) - PAD
            x1, y1 = q.max(0) + 1 + PAD
            out.append((lab, float(x0), float(y0), float(x1), float(y1)))
    if not out:
        out = [(lab, hx - fly_w / 2, hy - fly_h / 2, hx + fly_w / 2, hy + fly_h / 2) for lab, hx, hy in halves]
    boxes = []
    for lab, x0, y0, x1, y1 in out:
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        hw, hh = max(x1 - x0, MIN_BOX) / 2, max(y1 - y0, MIN_BOX) / 2
        boxes.append((lab, max(0.0, cx - hw), max(0.0, cy - hh), min(float(width), cx + hw), min(float(height), cy + hh)))
    return boxes


def check_boxes(boxes, n_animals):
    """Boxes as stored ({x0, y0, x1, y1, label[, track][, fragment]}), or ValueError."""
    labels = {str(i) for i in range(1, n_animals + 1)} | set(TAGS) | {""}
    out, seen = [], set()
    for box in boxes:
        try:
            x0, y0, x1, y1 = (float(box[k]) for k in ("x0", "y0", "x1", "y1"))
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"bad box {box!r}")
        label = str(box.get("label") or "")
        if label not in labels:
            raise ValueError(f"unknown label {label!r} (local identities 1..{n_animals}, {', '.join(TAGS)})")
        if label.isdigit():
            if label in seen:
                raise ValueError(f"local identity {label} is on two boxes")
            seen.add(label)
        x0, x1 = sorted((x0, x1))
        y0, y1 = sorted((y0, y1))
        if x1 - x0 < 2 or y1 - y0 < 2:
            raise ValueError("a box is too small")
        box_out = {"x0": round(x0, 1), "y0": round(y0, 1), "x1": round(x1, 1), "y1": round(y1, 1), "label": label}
        track = box.get("track")
        if track:
            if not isinstance(track, str) or len(track) > 64:
                raise ValueError(f"bad track {track!r}")
            box_out["track"] = track
        if box.get("fragment") is not None:
            try:
                box_out["fragment"] = int(box["fragment"])
            except (TypeError, ValueError):
                raise ValueError(f"bad fragment {box['fragment']!r}")
        out.append(box_out)
    return out


BUNDLE_ERROR = ("this is a minimal bundle from the Drive exchange (the scene frames only): scenes, proposals and the "
                "integration are made by the publisher on the whole experiment")


def read_scenes(basedir, experiment, n_animals):
    """[{start, length, reason}] of the frames to check, and where they come from."""
    # a minimal bundle of the Drive exchange: the scenes as listed where it was made (boundaries included)
    if bundle_info(basedir) is not None:
        scenes = read_bundle_scenes(basedir)
        if scenes is not None:
            return scenes, {"kind": "bundle", "path": os.path.join(_validation_folder(basedir), "scenes.json")}
    path = os.path.join(_validation_folder(basedir), "scene_qc.csv")
    if os.path.exists(path):
        scenes = []
        with open(path, newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("pass") == "True":
                    continue
                length = int(float(row["length"]))
                if length > MAX_SCENE_LENGTH:
                    continue
                reasons = []
                if row.get("all_valid_ids") == "False":
                    reasons.append("ids missing")
                if row.get("maintains_id") in ("False", "0"):
                    reasons.append("id changes")
                if float(row.get("broken") or 0) > 0:
                    reasons.append("broken")
                if float(row.get("gap_n_frames") or 0) > 0:
                    reasons.append("gap")
                if float(row.get("between_chunks") or 0) > 0:
                    reasons.append("between chunks")
                if float(row.get("n_failed_fragments") or 0) > 0:
                    reasons.append(f"{int(float(row['n_failed_fragments']))} failed fragments")
                # the machine QC index starts a scene 2 frames before its first failure: a failure at frame 0
                # gives a scene at -2, whose frames before 0 do not exist
                start = int(float(row["scene_start"]))
                if start < 0:
                    length += start
                    start = 0
                if length <= 0:
                    continue
                scenes.append({"start": start, "length": length, "reason": ", ".join(reasons)})
        scenes.sort(key=lambda s: s["start"])
        return scenes, {"kind": "scene_qc", "path": path}
    # only the validation pipeline's scenes (Prepare scenes): the QC tab's runs of bad frames are not used
    return [], {"kind": None, "path": None}


def _zt_args(values):
    """(start_zt, end_zt) floats or None from a request's body / args"""
    return tuple(None if values.get(k) in (None, "") else float(values.get(k)) for k in ("start_zt", "end_zt"))


def tracked_frame_range(dbfile):
    """(first, last) frame number with rows in ROI_0, or (None, None). Separate queries, so both use the index."""
    with sqlite3.connect(f"file:{dbfile}?mode=ro", uri=True) as conn:
        first = conn.execute("SELECT MIN(frame_number) FROM ROI_0").fetchone()[0]
        last = conn.execute("SELECT MAX(frame_number) FROM ROI_0").fetchone()[0]
    return first, last


SAVE_PLAN_SPANS = 5          # stretches of lost frames listed (the largest), the rest only counted
_save_plans = OrderedDict()   # (dbfile stamp, feather stamp, range) -> plan


def _write_range(state, start_zt=None, end_zt=None, frames=None):
    """[first, last] (both included) frames save-human-annotations keeps of the integrated feathers, as it selects them:
    with a ZT range the chunks of the range (get_frame_interval: start chunk × chunksize to (end chunk + 1) ×
    chunksize, compared with <=), else the feathers' first to last frame (--frames-from-annotation)"""
    if start_zt is None and end_zt is None:
        return int(frames.min()), int(frames.max())
    from idtrackerai_validator_server.label_check import chunk_range
    first_chunk, last_chunk = chunk_range(state["basedir"], state["dbfile"], state["n_animals"], start_zt, end_zt)
    chunksize = int(state["chunksize"])
    return first_chunk * chunksize, (last_chunk + 1) * chunksize


def _frame_runs(frames, counts):
    """Runs of consecutive frame numbers: [(first, last, n frames, rows)]"""
    if not len(frames):
        return []
    breaks = np.flatnonzero(np.diff(frames) != 1) + 1
    starts = np.concatenate([[0], breaks])
    ends = np.concatenate([breaks, [len(frames)]])
    rows = np.add.reduceat(counts, starts)
    return [(int(frames[a]), int(frames[b - 1]), int(b - a), int(r)) for a, b, r in zip(starts, ends, rows)]


def save_plan(state, start_zt=None, end_zt=None):
    """What Write validated tables (save-human-annotations) would do to the database's validated tables.
    save-human-annotations replaces IDENTITY_VAL / ROI_0_VAL / CONCATENATION_VAL with the integrated feathers of the
    range, so every frame now in IDENTITY_VAL that is not written again is lost (e.g. a ZT 21-21.5 write on top of a
    ZT 12-24 one). Read only. Returns {new: {rows, frames, first, last}, current: {rows, frames, first, last} or None,
    lost: {rows, frames, first, last, first_clock, last_clock, spans [{first, last, frames, rows, first_clock,
    last_clock}] (the largest SAVE_PLAN_SPANS, in frame order), n_spans}, range: [first, last] of the write}."""
    folder = _validation_folder(state["basedir"])
    path = os.path.join(folder, "IDENTITY_VAL.feather")
    if not os.path.exists(path):
        raise FileNotFoundError("integrate first: no IDENTITY_VAL.feather in the validation folder")
    dbfile = state["dbfile"]
    stat = os.stat(path)
    key = (dbfile, tracking_rows.stamp(dbfile), stat.st_mtime_ns, stat.st_size, start_zt, end_zt)
    if key in _save_plans:
        return _save_plans[key]

    import pyarrow.feather as pf
    feather = pf.read_table(path, columns=["frame_number"]).column("frame_number").to_numpy()
    first, last = _write_range(state, start_zt, end_zt, feather) if len(feather) else (None, None)
    kept = feather[(feather >= first) & (feather <= last)] if len(feather) else feather
    new_frames = np.unique(kept)
    plan = {
        "range": [first, last],
        "new": {"rows": int(len(kept)), "frames": int(len(new_frames)),
                "first": int(new_frames[0]) if len(new_frames) else None,
                "last": int(new_frames[-1]) if len(new_frames) else None},
        "current": None, "lost": None,
    }
    with closing(sqlite3.connect(f"file:{dbfile}?mode=ro", uri=True)) as conn:
        has_table = conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'IDENTITY_VAL'").fetchone()
        if has_table:
            # frame -> rows, read on the frame_number index (~7 s for a 12X night of 24.5M rows)
            grouped = np.array(conn.execute(
                "SELECT frame_number, COUNT(*) FROM IDENTITY_VAL GROUP BY frame_number ORDER BY frame_number"
            ).fetchall(), dtype=np.int64).reshape(-1, 2)
    if has_table:
        frames, counts = grouped[:, 0], grouped[:, 1]
        plan["current"] = {"rows": int(counts.sum()), "frames": int(len(frames)),
                           "first": int(frames[0]) if len(frames) else None,
                           "last": int(frames[-1]) if len(frames) else None}
        lost = ~np.isin(frames, new_frames, assume_unique=True)
        if lost.any():
            runs = _frame_runs(frames[lost], counts[lost])
            shown = sorted(sorted(runs, key=lambda r: -r[2])[:SAVE_PLAN_SPANS])
            lost_frames = frames[lost]
            clocks = _clocks(dbfile, [lost_frames[0], lost_frames[-1]] + [f for run in shown for f in run[:2]])
            plan["lost"] = {
                "rows": int(counts[lost].sum()), "frames": int(lost.sum()),
                "first": int(lost_frames[0]), "last": int(lost_frames[-1]),
                "first_clock": clocks.get(int(lost_frames[0])), "last_clock": clocks.get(int(lost_frames[-1])),
                "spans": [{"first": a, "last": b, "frames": n, "rows": r,
                           "first_clock": clocks.get(a), "last_clock": clocks.get(b)} for a, b, n, r in shown],
                "n_spans": len(runs),
            }
    _save_plans[key] = plan
    while len(_save_plans) > 8:
        _save_plans.popitem(last=False)
    return plan


def link_boundary(before, after, n_animals):
    """Reasons ([] if none) why the integration's link of one chunk boundary may be wrong.

    before / after: [(local_identity, x, y)] of the last frame of a chunk / the first of the next (machine tables).
    Same greedy matching as flyhostel's make_identity_table: in local identity order, the nearest free fly.
    """
    reasons = []
    lids_before = sorted(row for row in before if row[0])
    lids_after = [row for row in after if row[0]]
    for name, rows, all_rows in (("last frame", lids_before, before), ("first frame", lids_after, after)):
        lids = [row[0] for row in rows]
        if len(lids) != n_animals or len(set(lids)) != len(lids) or len(all_rows) != len(rows):
            reasons.append(f"{len(set(lids))} of {n_animals} flies identified in the {name}")
    used = set()
    for lid, x, y in lids_before:
        candidates = sorted((float(np.hypot(x - ax, y - ay)), alid) for alid, ax, ay in lids_after if alid not in used)
        if not candidates:
            break
        distance, chosen = candidates[0]
        used.add(chosen)
        if distance > BOUNDARY_JUMP_PX:
            reasons.append(f"fly {lid} → {chosen} {distance:.0f} px away")
        if len(candidates) > 1 and candidates[1][0] - distance < BOUNDARY_MARGIN_PX:
            reasons.append(f"fly {lid}: {chosen} at {distance:.0f} px, {candidates[1][1]} at {candidates[1][0]:.0f} px")
    return reasons


def unsure_boundaries(dbfile, chunksize, n_animals):
    """[(first frame of the chunk after, reasons)] of the tracked chunk boundaries the integration may link wrongly.
    ~20 ms; cached per database mtime."""
    if n_animals < 2:
        return []
    mtime = os.path.getmtime(dbfile)
    cached = _boundary_cache.get(dbfile)
    if cached and cached[0] == mtime and cached[1] == n_animals:
        return cached[2]
    first, last = tracked_frame_range(dbfile)
    out = []
    if first is not None:
        boundaries = [c * chunksize for c in range(first // chunksize + 1, last // chunksize + 1)]
        frames = [f for b in boundaries for f in (b - 1, b)]
        rows = {}
        with sqlite3.connect(f"file:{dbfile}?mode=ro", uri=True) as conn:
            for i in range(0, len(frames), 500):
                part = frames[i:i + 500]
                for fn, lid, x, y in conn.execute(
                        "SELECT r.frame_number, i.local_identity, r.x, r.y FROM ROI_0 r JOIN IDENTITY i "
                        "ON i.frame_number = r.frame_number AND i.in_frame_index = r.in_frame_index "
                        f"WHERE r.frame_number IN ({','.join('?' * len(part))})", part):
                    rows.setdefault(fn, []).append((int(lid or 0), float(x), float(y)))
        for b in boundaries:
            reasons = link_boundary(rows.get(b - 1, []), rows.get(b, []), n_animals)
            if reasons:
                out.append((b, reasons))
    _boundary_cache[dbfile] = (mtime, n_animals, out)
    return out


def unsure_boundaries_async(dbfile, chunksize, n_animals):
    """The cached unsure_boundaries, or None while they are checked in a background thread
    (7-50 s on a database the HDD has not read lately; ~10 ms once its pages are cached)."""
    cached = _boundary_cache.get(dbfile)
    try:
        if cached and cached[0] == os.path.getmtime(dbfile) and cached[1] == n_animals:
            return cached[2]
    except OSError:
        return []
    with _lock:
        if dbfile in _boundary_running:
            return None
        _boundary_running.add(dbfile)

    def work():
        try:
            unsure_boundaries(dbfile, chunksize, n_animals)
        except Exception:
            logger.exception("Could not check the chunk boundaries of %s", dbfile)
            _boundary_cache[dbfile] = (os.path.getmtime(dbfile), n_animals, [])
        finally:
            with _lock:
                _boundary_running.discard(dbfile)

    threading.Thread(target=work, name="boundaries", daemon=True).start()
    return None


_quiet_cache = {}       # dbfile -> (stamp, scene_qc.csv stamp, n_animals, {start: why})
_quiet_running = set()


def quiet_scenes(state, scenes):
    """{scene start: why} of the scenes no person needs to look at (fragment_labels.quiet_scene), one chunk read at a
    time (~0.3 s each, cached per database stamp)"""
    out = {}
    unsure = {b for b, _ in unsure_boundaries(state["dbfile"], state["chunksize"], state["n_animals"])}
    for sc in scenes:
        if sc.get("boundary") is not None:
            continue
        why = fragment_labels.quiet_scene(state["dbfile"], state["chunksize"], state["n_animals"], sc["start"], sc["length"],
                                          unsure)
        if why:
            out[sc["start"]] = why
    return out


def quiet_scenes_async(state, scenes):
    """The cached quiet_scenes, or None while a thread finds them (a few minutes for a whole night of an 18X)"""
    dbfile = state["dbfile"]
    try:
        key = (tracking_rows.stamp(dbfile), _mtime_size(os.path.join(_validation_folder(state["basedir"]), "scene_qc.csv")),
               state["n_animals"])
    except OSError:
        return {}
    cached = _quiet_cache.get(dbfile)
    if cached and cached[0] == key:
        return cached[1]
    with _lock:
        if dbfile in _quiet_running:
            return None
        _quiet_running.add(dbfile)
    scenes = [dict(sc) for sc in scenes]

    def work():
        try:
            _quiet_cache[dbfile] = (key, quiet_scenes(state, scenes))
        except Exception:
            logger.exception("Could not find the scenes without fragment events of %s", dbfile)
            _quiet_cache[dbfile] = (key, {})
        finally:
            with _lock:
                _quiet_running.discard(dbfile)

    threading.Thread(target=work, name="quiet-scenes", daemon=True).start()
    return None


def add_boundary_scenes(scenes, boundaries, chunksize):
    """Scenes plus one per unsure boundary; a scene already holding both sides of a boundary gets its reason."""
    scenes = [dict(sc) for sc in scenes]
    for b, reasons in boundaries:
        reason = f"chunk {b // chunksize - 1}→{b // chunksize} link: " + "; ".join(reasons)
        covering = next((sc for sc in scenes if sc["start"] <= b - 1 and b < sc["start"] + sc["length"]), None)
        if covering is not None:
            covering["reason"] = "; ".join(r for r in (covering.get("reason"), reason) if r)
            covering["boundary"] = b
        else:
            scenes.append({"start": max(0, b - BOUNDARY_CONTEXT), "length": 2 * BOUNDARY_CONTEXT,
                           "reason": reason, "boundary": b})
    scenes.sort(key=lambda sc: sc["start"])
    return scenes


def read_problems(basedir):
    """Frames annotated here that still had a problem after the last integration
    (flyhostel's validator_problem_frames.csv): {mtime, frames: [{frame_number, problems}]} or None."""
    path = os.path.join(_validation_folder(basedir), "validator_problem_frames.csv")
    if not os.path.exists(path):
        return None
    frames = {}
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            frames.setdefault(int(row["frame_number"]), []).append(row["problem"])
    return {"mtime": os.path.getmtime(path),
            "frames": [{"frame_number": fn, "problems": p} for fn, p in sorted(frames.items())]}


# shown at most, of each list of integration_checks.json (the whole lists are in its csv files)
CHECKS_LISTED = 200
# exit code of save-human-annotations when it refuses to write: a fragment carries more than one local identity
SAVE_REFUSED = 2


def read_checks(basedir):
    """The checks of the last integrate / save (flyhostel's integration_checks.json, next to the integrated tables):
    {mtime, label ("integrate-human-annotations" | "save-human-annotations"), ok (no fragment carries more than one
    local identity), first_frame, last_frame, number_of_animals, fragment_conflicts: [{chunk, fragment, identities:
    [{local_identity, rows, majority, first_frame, last_frame}]}], n_fragment_conflicts, missing_stretches:
    [{first_frame, last_frame, frames, chunk, zt_start, zt_end, min_flies, missing}], n_missing_stretches,
    missing_frames} or None (no check yet: a flyhostel before the checks, or never integrated)."""
    path = os.path.join(_validation_folder(basedir), "integration_checks.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path) as handle:
            checks = json.load(handle)
    except (OSError, ValueError) as error:
        logger.warning("Cannot read %s: %s", path, error)
        return None
    checks["mtime"] = os.path.getmtime(path)
    for key in ("fragment_conflicts", "missing_stretches"):
        checks[key] = (checks.get(key) or [])[:CHECKS_LISTED]
    return checks


def exchange_state(basedir):
    """The Drive exchange's local state of the experiment (gdrive_exchange: exchange.json), or None"""
    try:
        with open(os.path.join(_validation_folder(basedir), "exchange.json")) as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def integration_panel(state):
    """What the Annotate tab's "After the last integration" panel shows: `problems`, `checks`, `lasting_swaps` of the
    integration here, or on an annotator's copy of the Drive exchange the ones its publisher sent
    (exchange_problems.py) with `problems_from` (when, by whom, which rows were marked as looked at) and
    `label_check_from` (the publisher's Check labels findings, or None); `exchange` (role, kind) and, for a publisher,
    `problems_sent` (what was sent last) and `label_check_last` (label_check.last_summary: what Send would add)"""
    from idtrackerai_validator_server import exchange_problems
    basedir = state["basedir"]
    exchange = exchange_state(basedir) or {}
    role = exchange.get("role")
    out = {"exchange": {"role": role, "kind": exchange.get("kind")} if role else None}
    sent = exchange_problems.for_annotator(basedir, role)
    if sent is not None:
        lasting = sent.get("lasting")
        out.update(problems=sent.get("problems"), checks=sent.get("checks"),
                   lasting_swaps=None if not lasting else {
                       "validated": False, "result": lasting, "outdated": lasting.get("outdated"), "job": None,
                       "min_lasts_s": lasting.get("min_lasts_s"), "from_publisher": True},
                   label_check_from=sent.get("label_check"),
                   problems_from={**exchange_problems.summary(sent), "publisher": exchange.get("publisher"),
                                  "items": sent.get("items") or [],
                                  "seen": exchange_problems.read_seen(basedir, sent)})
        return out
    out.update(problems=read_problems(basedir), checks=read_checks(basedir), lasting_swaps=_lasting_swaps_state(state))
    if role == "publisher":
        out["problems_sent"] = exchange_problems.summary(exchange_problems.read(basedir))
        try:            # what Send problems to annotators would send of Check labels
            from idtrackerai_validator_server import label_check
            out["label_check_last"] = label_check.last_summary(to_flat(state["experiment"]), state["dbfile"])
        except Exception as error:
            logger.warning("Last Check labels of %s not read: %s", state["experiment"], error)
            out["label_check_last"] = None
    return out


def _lasting_swaps_state(state):
    """The search for lasting swaps of the loaded experiment (lasting_swaps.state_of), None with one fly or when it fails"""
    if int(state["n_animals"]) < 2:
        return None
    try:
        from idtrackerai_validator_server import lasting_swaps
        return lasting_swaps.state_of(state["experiment"], state["dbfile"])
    except Exception as error:
        logger.warning("Lasting swaps of %s: %s", state["experiment"], error)
        return None


# --- validation queue: analyzed experiments without the validated tables, with this person's progress ---
QUEUE_FILE = lab_paths.ANNOTATE_QUEUE_FILE
QUEUE_ORDER = {"in_progress": 0, "to_do": 1, "no_scenes": 2, "annotated": 3}
_progress_cache = {}          # dbfile -> (key, progress)
_progress_lock = threading.Lock()


def _is_mine(author, me):
    """A save of this person: their own, or the labels they carried to other frames ("<me> (fragments of frame N)")"""
    return bool(author) and (author == me or author.startswith(me + " ("))


def _mtime_size(path):
    try:
        stat = os.stat(path)
        return stat.st_mtime, stat.st_size
    except OSError:
        return None


def _stat_pair(path):
    """(mtime, size) of a file, (None, None) when it does not exist: for stamps"""
    return _mtime_size(path) or (None, None)


def experiment_progress(basedir, experiment, n_animals, me):
    """Scenes of an experiment (scene_qc.csv; the chunk boundaries are left out:
    checking them reads the database) and the frames saved in its sidecar: per scene done = every frame
    saved (by anyone), `mine` = frames this person saved. Cached per sidecar / scene_qc.csv mtime and size."""
    sidecar = sidecar_path(basedir)
    key = (_mtime_size(sidecar), _mtime_size(os.path.join(_validation_folder(basedir), "scene_qc.csv")), me)
    with _progress_lock:
        cached = _progress_cache.get(basedir)
    if cached and cached[0] == key:
        return cached[1]
    scenes, source = read_scenes(basedir, experiment, n_animals)
    saved, mine, last_mine = set(), 0, None
    if key[0] is not None:
        try:
            con = sqlite3.connect(f"file:{sidecar}?mode=ro", uri=True, timeout=5)
            try:
                for fn, author, updated in con.execute("SELECT frame_number, author, updated FROM frames"):
                    saved.add(fn)
                    if _is_mine(author, me):
                        mine += 1
                        if updated is not None and (last_mine is None or updated > last_mine):
                            last_mine = updated
            finally:
                con.close()
        except sqlite3.Error as error:
            logger.warning("Cannot read %s: %s", sidecar, error)
    done = sum(all(fn in saved for fn in range(sc["start"], sc["start"] + sc["length"])) for sc in scenes)
    if not scenes:
        status = "no_scenes"
    elif done == len(scenes):
        status = "annotated"
    elif mine:
        status = "in_progress"
    else:
        status = "to_do"
    progress = {"status": status, "scenes": len(scenes), "scenes_done": done, "scene_source": source["kind"],
                "annotated": len(saved), "mine": mine, "last_mine": last_mine}
    with _progress_lock:
        _progress_cache[basedir] = (key, progress)
    return progress


def read_hidden(me):
    try:
        with open(QUEUE_FILE) as handle:
            return set(json.load(handle).get("hidden", {}).get(me, []))
    except (OSError, ValueError):
        return set()


def write_hidden(me, experiment, hidden):
    try:
        with open(QUEUE_FILE) as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        data = {}
    names = set(data.setdefault("hidden", {}).get(me, []))
    (names.add if hidden else names.discard)(experiment)
    data["hidden"][me] = sorted(names)
    os.makedirs(os.path.dirname(QUEUE_FILE), exist_ok=True)
    tmp = QUEUE_FILE + ".tmp"
    with open(tmp, "w") as handle:
        json.dump(data, handle, indent=1)
    os.replace(tmp, QUEUE_FILE)
    return names


def validation_queue(root, me):
    """Every database of index.txt (analyzed) without the validated tables (experiments.VALIDATED_TABLES),
    with its number of animals and this person's progress. ~25 s cold on the HDDs (sqlite_master of
    every database), then cached per file."""
    index = os.path.join(root, "index.txt")
    try:
        with open(index) as handle:
            paths = [line.strip() for line in handle if line.strip()]
    except OSError:
        return [], 0
    hidden = read_hidden(me)
    from idtrackerai_validator_server.gdrive_exchange import read_local    # it imports this module

    def one(relpath):
        path = os.path.normpath(os.path.join(root, relpath))
        try:
            stat = os.stat(path)
        except OSError:
            return None
        if stat.st_size == 0:
            return None
        validated = is_validated(path, stat)
        if validated:
            return None
        experiment = os.path.basename(path)[:-len(".db")] if path.endswith(".db") else os.path.basename(path)
        basedir = os.path.dirname(path)
        try:
            n_animals = get_number_of_animals(experiment)
        except Exception:     # unreadable conf: still listed
            n_animals = None
        item = {"experiment": experiment, "relpath": posix_relpath(basedir, root), "n_animals": n_animals,
                "date": (m.group(1) if (m := re.search(r"(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})", experiment)) else None),
                "db_mtime": stat.st_mtime, "hidden": experiment in hidden, "unreadable": validated is None}
        # Drive exchange of this copy (flyhostel/validation/exchange.json): published from here, or downloaded
        local = read_local(basedir) or {}
        item["exchange"] = {k: local.get(k) for k in ("role", "kind", "published_at", "downloaded_at", "publisher")} \
            if local.get("role") else None
        try:
            item.update(experiment_progress(basedir, experiment, n_animals or 1, me))
        except Exception as error:
            logger.warning("Validation queue: cannot read the scenes of %s: %s", experiment, error)
            item.update({"status": "no_scenes", "scenes": 0, "scenes_done": 0, "annotated": 0, "mine": 0,
                         "last_mine": None, "error": str(error)})
        return item

    with ThreadPoolExecutor(max_workers=16) as pool:
        items = [item for item in pool.map(one, paths) if item is not None]
    items.sort(key=lambda it: (QUEUE_ORDER[it["status"]], -(it["last_mine"] or 0), it["date"] or "", it["experiment"]))
    return items, len(paths)


# --- experiments whose scenes were never prepared: the Annotate tab's "Prepare scenes" card ---
_group_sizes = {}      # arena's database -> (mtime, number of animals)


def scenes_prepared(basedir):
    """What the Prepare scenes button goes by: flyhostel/validation/scene_qc.csv exists"""
    return os.path.exists(os.path.join(_validation_folder(basedir), "scene_qc.csv"))


def _index_paths(root):
    """Databases listed in index.txt (the experiment picker's list), absolute; [] without index"""
    try:
        with open(os.path.join(root, "index.txt")) as handle:
            return [os.path.normpath(os.path.join(root, line.strip())) for line in handle if line.strip()]
    except OSError:
        return []


def _group_size(relpath, dbfile, mtime):
    """The NX of the experiment's name; of an arena, the animals of its own conf (cached per database mtime)"""
    match = re.search(r"/(\d+)X/", f"/{relpath}/")
    size = int(match.group(1)) if match else None
    if "/arenas/" not in relpath:
        return size
    cached = _group_sizes.get(dbfile)
    if cached and cached[0] == mtime:
        return cached[1]
    try:
        size = int(get_number_of_animals(to_flat(relpath)))
    except Exception as error:      # unreadable conf: the recording's NX
        logger.warning("Animals of %s not read: %s", relpath, error)
    _group_sizes[dbfile] = (mtime, size)
    return size


def _prepare_job_summary(relpath):
    """The last Prepare scenes job of an experiment while it runs or when it failed, without its output; else None"""
    job = _jobs.get(str(_preparing.get(relpath)))
    if job is None or job.status == "done":
        return None
    job = job.to_dict()
    return {k: job[k] for k in ("id", "title", "status", "error", "items", "started", "ended")}


def unprepared_experiments(root):
    """(items, groups): the experiments of index.txt with more than one animal, no scenes prepared yet and no
    validated tables (experiments.is_validated, as the validation queue: nothing left to validate), newest first
    ({experiment, relpath, n_animals, date, job}), and how many have more than one animal. Only the databases of those
    without scenes are opened, for their table names (cached per file mtime and size). Minimal bundles of the Drive
    exchange are left out: their scenes are made by the publisher."""
    def one(path):
        try:
            stat = os.stat(path)
        except OSError:
            return None
        basedir = os.path.dirname(path)
        relpath = posix_relpath(basedir, root)
        if stat.st_size == 0:
            return None
        n_animals = _group_size(relpath, path, stat.st_mtime)
        if n_animals is None or n_animals < 2:
            return None
        # a database whose tables cannot be read (None) stays listed, as in the queue
        if scenes_prepared(basedir) or bundle_info(basedir) is not None or is_validated(path, stat):
            return False
        experiment = to_flat(relpath)
        date = re.search(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}", experiment)
        return {"experiment": experiment, "relpath": relpath, "n_animals": n_animals,
                "date": date.group(0) if date else None, "job": _prepare_job_summary(relpath)}

    with ThreadPoolExecutor(max_workers=16) as pool:
        found = [item for item in pool.map(one, _index_paths(root)) if item is not None]
    items = sorted((item for item in found if item), key=lambda it: it["experiment"])
    items.sort(key=lambda it: it["date"] or "", reverse=True)
    return items, len(found)


def listed_state(root, experiment):
    """What Prepare scenes needs of an experiment of index.txt that no view has loaded ({experiment, basedir, dbfile,
    n_animals}, as get_state()'s), None when it is not listed there"""
    flat = to_flat(experiment)
    for path in _index_paths(root):
        relpath = posix_relpath(os.path.dirname(path), root)
        if to_flat(relpath) == flat and os.path.exists(path):
            return {"experiment": relpath, "basedir": os.path.dirname(path), "dbfile": path,
                    "n_animals": _group_size(relpath, path, os.path.getmtime(path))}
    return None


# --- validation queue: metadata of one experiment, shown on hover ---
# per-fly identifiers and bookkeeping, never shown; the rest is shown when it takes more than one value in the sheets
META_SKIP = {"Dropbox_link", "basedir", "row_id", "flyhostel_number", "flyhostel_date", "flyhostel_time", "comment",
             "region_id", "machine_name", "date", "identity", "fly_no", "meta", "reason", "node", "physical_arena",
             "side", "fly_opposite", "GBX_opposite", "number_of_animals", "tube"}
META_FIRST = ("genotype", "sex", "light_cycle", "age_min", "age_max", "incubator", "GBX", "reference_hour")
_varying = {"key": None, "columns": set()}
_meta_cache = {}              # db path -> (mtime, meta)
_meta_lock = threading.Lock()


def varying_columns():
    """Columns of the metadata sheets (latest export of each) taking at least two values, minus META_SKIP;
    cached per file mtime. Empty set (= show every column) when the sheets cannot be read."""
    try:
        from idtrackerai_validator_server.overview import _clean, sheet_files
        files = sorted(sheet_files()[0].values())
        key = tuple((f, os.path.getmtime(f)) for f in files)
    except Exception as error:
        logger.warning("Validation queue: cannot read the metadata sheets: %s", error)
        return set()
    with _meta_lock:
        if _varying["key"] == key:
            return _varying["columns"]
    values = {}
    for path in files:
        with open(path, newline="") as handle:
            for row in csv.DictReader(handle):
                for column, value in row.items():
                    value = _clean(value)
                    if column and value is not None:
                        values.setdefault(column, set()).add(value)
    columns = {c for c, v in values.items() if len(v) > 1 and c not in META_SKIP}
    with _meta_lock:
        _varying.update(key=key, columns=columns)
    return columns


def experiment_meta(root, experiment):
    """Fly metadata of an analyzed experiment (its database's ethoscope_metadata, read as the Overview does:
    light cycle merged): per column [[value, flies]], key columns first, then the ones that vary in the sheets."""
    from idtrackerai_validator_server.experiments import to_relpath
    from idtrackerai_validator_server.overview import _read_experiment
    relpath = os.path.join(to_relpath(experiment), experiment + ".db")
    path = os.path.join(root, relpath)
    mtime = os.path.getmtime(path)
    with _meta_lock:
        cached = _meta_cache.get(path)
    if cached and cached[0] == mtime:
        record = cached[1]
    else:
        record = _read_experiment(root, relpath)
        with _meta_lock:
            _meta_cache[path] = (mtime, record)
    varying = varying_columns()
    counts = {}
    for fly in record["flies"]:
        for column, value in fly.items():
            if column in META_SKIP or column == "arena" or (varying and column not in varying and column not in META_FIRST):
                continue
            counts.setdefault(column, {}).setdefault(value, 0)
            counts[column][value] += 1
    order = [c for c in META_FIRST if c in counts] + sorted(c for c in counts if c not in META_FIRST)
    return {"experiment": experiment, "flies": len(record["flies"]), "arena": record.get("arena"),
            "group_size": record.get("group_size"), "duration_h": record.get("duration_h"), "error": record.get("error"),
            "columns": [[c, sorted(counts[c].items(), key=lambda kv: (-kv[1], kv[0]))] for c in order]}


# --- what the scene proposer looked at: the tracking it read, the database's tracked range, its scenes ---
_input_cache = {}            # feather path -> ((mtime, size), (first, last))


def _feather_range(path):
    """(first, last) frame_number of the tracking data make-identogram wrote and read
    (flyhostel/validation/<experiment>_tracking_data.feather); cached per mtime / size; None without pyarrow."""
    key = _mtime_size(path)
    cached = _input_cache.get(path)
    if cached and cached[0] == key:
        return cached[1]
    try:
        import pyarrow.compute as pc
        import pyarrow.feather as pf
        column = pf.read_table(path, columns=["frame_number"], memory_map=True)["frame_number"]
        bounds = pc.min_max(column)
        result = (int(bounds["min"].as_py()), int(bounds["max"].as_py())) if len(column) else None
    except Exception as error:
        logger.warning("Cannot read the frame range of %s: %s", path, error)
        result = None
    _input_cache[path] = (key, result)
    return result


def scene_coverage(basedir, dbfile, scenes, chunksize):
    """Frames (with their clock) the scene proposer covered: `input` = the tracking data it read, `tracked` = ROI_0's
    range now, `recorded` = the store's index.db, `scenes` = first / last scene of scene_qc.csv, `scene_qc` = when it was made; `untracked_chunks`:
    chunks tracked after the proposer ran (Prepare scenes again)."""
    folder = _validation_folder(basedir)
    feathers = sorted(glob.glob(os.path.join(folder, "*_tracking_data.feather")), key=os.path.getmtime)
    rng = _feather_range(feathers[-1]) if feathers else None
    try:
        tracked = tracked_frame_range(dbfile)
    except sqlite3.Error:
        tracked = (None, None)
    first_scene = scenes[0]["start"] if scenes else None
    last_scene = max((sc["start"] for sc in scenes), default=None)
    frames = [f for f in (*(rng or ()), *tracked, first_scene, last_scene) if f is not None]
    clocks = _clocks(dbfile, frames)

    def span(a, b):
        return None if a is None or b is None else {"first": a, "last": b, "first_clock": clocks.get(a), "last_clock": clocks.get(b)}

    # the recording: the store's own index.db (frame_time on the same clock as the database's STORE_INDEX)
    recorded = None
    try:
        with sqlite3.connect(f"file:{os.path.join(basedir, 'index.db')}?mode=ro", uri=True, timeout=5) as conn:
            first = conn.execute("SELECT frame_number, frame_time FROM frames ORDER BY frame_number LIMIT 1").fetchone()
            last = conn.execute("SELECT frame_number, frame_time FROM frames ORDER BY frame_number DESC LIMIT 1").fetchone()
        if first and last and dbfile in _start_hours:
            recorded = {"first": first[0], "last": last[0],
                        "first_clock": _start_hours[dbfile] + first[1] / 1000 if first[1] is not None else None,
                        "last_clock": _start_hours[dbfile] + last[1] / 1000 if last[1] is not None else None}
    except sqlite3.Error as error:
        logger.warning("Cannot read the recording's index.db: %s", error)
    scene_qc = os.path.join(folder, "scene_qc.csv")
    missing = None
    # older make-identogram versions left out the last chunk: one chunk short is not a sign the scenes are old
    if rng and tracked[1] is not None and chunksize and tracked[1] // chunksize > rng[1] // chunksize + 1:
        missing = [int(rng[1] // chunksize) + 1, int(tracked[1] // chunksize)]
    return {"input": span(*rng) if rng else None,
            "input_path": feathers[-1] if feathers else None,
            "input_mtime": os.path.getmtime(feathers[-1]) if feathers else None,
            "tracked": span(*tracked), "recorded": recorded, "scenes": span(first_scene, last_scene),
            "scene_qc_mtime": os.path.getmtime(scene_qc) if os.path.exists(scene_qc) else None,
            "untracked_chunks": missing,
            "outdated": scenes_outdated(basedir, dbfile, chunksize)}


def scenes_outdated(basedir, dbfile, chunksize):
    """Why scene_qc.csv may be older than the tracking, or None. Quick signs only (the content check of every chunk takes
    minutes): the tracking was concatenated again (idtrackerai/concatenation-overlap.csv, rewritten by every idtrackerai.nf
    run) after the tracking data the scenes were made from was exported, or the database is tracked more than one chunk
    beyond it (older make-identogram versions left out the last chunk: one chunk short is not a sign) or not as far."""
    folder = _validation_folder(basedir)
    scene_qc = os.path.join(folder, "scene_qc.csv")
    if not os.path.exists(scene_qc):
        return None
    feathers = sorted(glob.glob(os.path.join(folder, "*_tracking_data.feather")), key=os.path.getmtime)
    made = os.path.getmtime(feathers[-1]) if feathers else os.path.getmtime(scene_qc)
    overlap = os.path.join(basedir, "idtrackerai", "concatenation-overlap.csv")
    if os.path.exists(overlap) and os.path.getmtime(overlap) > made + 60:
        return (f"the tracking was redone on {time.strftime('%Y-%m-%d %H:%M', time.localtime(os.path.getmtime(overlap)))}, "
                f"after the scenes were made ({time.strftime('%Y-%m-%d %H:%M', time.localtime(made))})")
    rng = _feather_range(feathers[-1]) if feathers else None
    if rng and chunksize:
        try:
            last = tracked_frame_range(dbfile)[1]
        except sqlite3.Error:
            last = None
        # further than the scenes' input (beyond the one-chunk shortfall), or not as far (tracked again over a shorter range)
        if last is not None and (last // chunksize > rng[1] // chunksize + 1 or last // chunksize < rng[1] // chunksize):
            return (f"the database is tracked up to chunk {int(last // chunksize)}, the scenes were made from the tracking "
                    f"up to chunk {int(rng[1] // chunksize)}")
    return None


_scene_cache = {}   # basedir -> ((path, mtime, size), scenes)


def _cached_scenes(basedir, experiment, n_animals):
    """read_scenes, kept while scene_qc.csv is unchanged (the continuity proposal asks for every frame)."""
    path = os.path.join(_validation_folder(basedir), "scene_qc.csv")
    stamp = (path, _mtime_size(path))   # None when there is no scene_qc.csv (no scenes)
    hit = _scene_cache.get(basedir)
    if hit and hit[0] == stamp:
        return hit[1]
    scenes, _ = read_scenes(basedir, experiment, n_animals)
    _scene_cache[basedir] = (stamp, scenes)
    return scenes


def anchor_labels(dbfile, frame_number, n_animals, labels, splits):
    """[label per row] of an idtrackerai anchor frame (all N flies identified) in a person's labels: a row whose
    fragment a person labelled in a saved frame of the chunk takes that label (nearest saved frame before, else after,
    as inherit_labels); the others keep their local identity when no labelled row took it, else get the labels left."""
    rows = _machine_rows(dbfile, frame_number)
    out = [None] * len(rows)
    taken = set()
    for i, r in enumerate(rows):
        key = segment_key(r["fragment"], frame_number, splits)
        given = labels.get(key) if key is not None else None
        if not given:
            continue
        before = [lab for fn, lab in given if fn < frame_number]
        after = [lab for fn, lab in given if fn >= frame_number]
        label = int(before[-1] if before else after[0])
        if label not in taken:
            out[i] = label
            taken.add(label)
    for i, r in enumerate(rows):
        if out[i] is None and r["local_identity"] and r["local_identity"] not in taken:
            out[i] = int(r["local_identity"])
            taken.add(out[i])
    left = [lab for lab in range(1, n_animals + 1) if lab not in taken]
    for i in range(len(rows)):
        if out[i] is None and left:
            out[i] = left.pop(0)
    return out


def continuity_proposal(state, con, frame_number, rows, contours, labels=None, splits=None, version=1, split=None):
    """Boxes of the continuity proposal (continuity.py) of a frame, its flags and anchor, or None (no anchor in the
    chunk). rows: _machine_rows of the frame; con: the sidecar (None when it does not exist); labels, splits:
    chunk_fragment_labels, which put an idtrackerai anchor in the person's labels (anchor_labels). version 2:
    continuity.RunV2 (`?proposal=continuity2`); split (v2; None = SPLIT_MERGED): merged blobs proposed as two boxes,
    the detection's with the blob's `fragment`.
    Returns (boxes, flags, anchor, uncertain: why to look at the frame, None for version 1, swaps: [{"flies", "why"}]
    where split flies may have changed places)."""
    chunk_start = frame_number // state["chunksize"] * state["chunksize"]
    saved_before = None
    if con is not None:
        last = con.execute("SELECT frame_number, updated FROM frames WHERE frame_number >= ? AND frame_number < ? "
                           "ORDER BY frame_number DESC LIMIT 1", (chunk_start, frame_number)).fetchone()
        if last:
            boxes = read_boxes(con, "WHERE b.frame_number = ?", (last[0],)).get(last[0], [])
            saved_before = (last[0], boxes, last[1])
    scenes = _cached_scenes(state["basedir"], state["experiment"], state["n_animals"])
    translate = (lambda fn, _rows: anchor_labels(state["dbfile"], fn, state["n_animals"], labels, splits or {})) \
        if labels else None
    split = SPLIT_MERGED if split is None else bool(split)
    result = continuity.track(state["dbfile"], frame_number, state["chunksize"], state["n_animals"], scenes,
                              saved_before, translate, version=version, split=split and version == 2,
                              halves=BlobHalves(state["contours"], state["dbfile"]))
    if result is None or len(result["rows"]) != len(rows):
        return None
    width, height = state["size"]()
    boxes = propose(rows, contours, width, height)
    for box, (label, note, confidence) in zip(boxes, result["rows"]):
        box["label"] = str(label) if label else ""
        box["note"] = note
        box["confidence"] = confidence
    sizes = [(b["x1"] - b["x0"], b["y1"] - b["y0"]) for b in boxes if b["label"]]
    fly_w, fly_h = (float(np.median([w for w, _ in sizes])), float(np.median([h for _, h in sizes]))) if sizes \
        else (float(MIN_BOX), float(MIN_BOX))
    notches = continuity.notch_centres(state["dbfile"])
    for i, halves in result.get("splits", []):
        (lab_a, _, _), (lab_b, _, _) = halves
        for lab, x0, y0, x1, y1 in split_boxes(rows[i]["x"], rows[i]["y"], contours, halves, fly_w, fly_h, width, height):
            if lab == lab_a:
                boxes[i].update(x0=x0, y0=y0, x1=x1, y1=y1)
                if rows[i]["fragment"] is not None:     # the blob's fragment goes with this half (box_fragments)
                    boxes[i]["fragment"] = int(rows[i]["fragment"])
            else:
                boxes.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1, "label": str(lab_b),
                              "note": f"merged with fly {lab_a}: one blob split in two", "confidence": "medium"})
    for label, x, y, seen in result["ghosts"]:
        where = "at the notch" if continuity._near_notch(notches, x, y) else "where it was last seen"
        boxes.append({"x0": max(0.0, x - fly_w / 2), "y0": max(0.0, y - fly_h / 2),
                      "x1": min(float(width), x + fly_w / 2), "y1": min(float(height), y + fly_h / 2),
                      "label": str(label), "note": f"kept {where}: not detected since frame {seen}",
                      "confidence": "medium"})
    if result["twins"]:       # the same fly detected twice: one box (the fly it hid is among the boxes just added)
        boxes = [b for i, b in enumerate(boxes) if i not in result["twins"]]
    anchor = {"frame_number": result["anchor"], "kind": result["anchor_kind"]}
    return boxes, result["flags"], anchor, result.get("uncertain"), result.get("swaps") or []


EASY_CACHE_DIR = lab_paths.CONTINUITY_CACHE_DIR
_easy_cache = {}     # (dbfile, method, split) -> (stamp, {"scenes": {scene start: why}[, "scores"]})
_easy_running = {}   # (dbfile, method, split) -> (job id, stamp)


EASY_METHOD = lab_paths.ANNOTATE_EASY_METHOD   # default: "rules" (continuity.classify_scenes) or "learned" (scene_scorer)
EASY_METHODS = ("rules", "learned")


def easy_method(asked=None):
    """The easy-scene method of a request (?easy=), else the server's default"""
    return asked if asked in EASY_METHODS else (EASY_METHOD if EASY_METHOD in EASY_METHODS else "rules")


def _easy_stamp(state, method="rules", split=False):
    """What the easy scenes depend on, the database by its file's time and size (_easy_basis: without it)"""
    return [*_easy_basis(state, method, split), "database", *_stat_pair(state["dbfile"])]


def _easy_basis(state, method, split):
    path = os.path.join(_validation_folder(state["basedir"]), "scene_qc.csv")
    stamp = [continuity.CLASSIFY_VERSION, *_stat_pair(path), state["n_animals"], state["chunksize"]]
    if method == "learned":
        # the model; not the sidecar: scores are made with the person's frames saved when they were asked (saving a
        # frame would otherwise start minutes of scoring again)
        stamp += ["learned", *_stat_pair(scene_scorer.model_path(split))]
    if split:
        stamp += ["split", continuity.SPLIT_VERSION]
    return stamp


def _job_halves(state):
    """RunV2's halves for the easy scenes' jobs: outlines read with a reader of their own, not the viewer's"""
    contours = state["contours"]
    if state.get("config"):
        contours = file_contours(state["basedir"], state["experiment"], state["chunksize"], state["config"])
    return BlobHalves(contours, state["dbfile"])


def _learned_easy(state, scenes, progress, split=False):
    """scene_scorer.score_scenes of the loaded experiment, anchors as the continuity2 proposal of each stretch's first
    frame would have them now (split: merged blobs split in two, scored by the model trained on such runs):
    {scene start: {"easy", "why", "p"}}"""
    sidecar = sidecar_path(state["basedir"])
    saved, order = {}, []
    if os.path.exists(sidecar):
        lo, hi = min(sc["start"] for sc in scenes), max(sc["start"] + sc["length"] for sc in scenes)
        lo, hi = lo // state["chunksize"] * state["chunksize"], (hi // state["chunksize"] + 1) * state["chunksize"]
        with closing(sqlite3.connect(f"file:{sidecar}?mode=ro", uri=True)) as con:
            updated = dict(con.execute("SELECT frame_number, updated FROM frames WHERE frame_number >= ? AND frame_number < ?", (lo, hi)))
            saved = read_boxes(con, "WHERE b.frame_number >= ? AND b.frame_number < ?", (lo, hi))
        for fn in updated:
            saved.setdefault(fn, [])
        order = sorted(saved)
    else:
        updated = {}
    chunksize = state["chunksize"]

    def saved_before(first):
        i = bisect.bisect_left(order, first) - 1
        if i >= 0 and order[i] >= first // chunksize * chunksize:
            return order[i], saved[order[i]], updated.get(order[i])
        return None

    def translate(first):
        lo = first // chunksize * chunksize
        labels = {}
        for fn in order[bisect.bisect_left(order, lo):bisect.bisect_left(order, first)]:
            rows = _machine_rows(state["dbfile"], fn)
            for b, frag in zip(saved[fn], box_fragments(saved[fn], rows)):
                if frag is not None and str(b["label"]).isdigit():
                    labels.setdefault(str(frag), []).append((fn, b["label"]))
        if not labels:
            return None
        return lambda fn, _rows: anchor_labels(state["dbfile"], fn, state["n_animals"], labels, {})

    return scene_scorer.score_scenes(state["dbfile"], scenes, chunksize, state["n_animals"], saved_before, translate,
                                     progress=progress, split=split, halves=_job_halves(state) if split else None)


def _classify(state, scenes, method, split, progress=None):
    """{scene start: {"easy", "why"[, "p"]}} of some scenes, by that method"""
    if method == "learned":
        return _learned_easy(state, scenes, progress, split=split)
    return continuity.classify_scenes(state["dbfile"], scenes, state["chunksize"], state["n_animals"], progress=progress,
                                      split=split, halves=_job_halves(state) if split else None)


def classify_part(sent, scenes, method, split, chunks):
    """Worker process: _classify of scenes in these chunks. -> (result, database's stamp, {chunk: content hash})"""
    from idtrackerai_validator_server.annotate_pack import open_state
    state = open_state(sent)
    when = tracking_rows.stamp(state["dbfile"])
    result = _classify(state, scenes, method, split)
    return result, when, {c: tracking_rows.chunk_hash(state["dbfile"], c, state["chunksize"]) for c in chunks}


EASY_PART = 4    # chunks a worker process classifies at a time


def _classify_all(state, scenes, method, split, progress):
    """_classify of every scene in worker processes, some chunks each (the stretches of scenes and what they start from
    are within a chunk): in a thread of the server it took the interpreter from every request for minutes"""
    if state.get("config") is None or not scenes:     # a light state (no outlines to read): here
        return _classify(state, scenes, method, split, progress)
    from idtrackerai_validator_server.annotate_pack import worker_state
    size, by_chunk = state["chunksize"], {}
    for first, last, members in continuity._stretches(scenes):
        by_chunk.setdefault(first // size, []).extend(members)
    chunks = sorted(by_chunk)
    sent = worker_state(state, state["size"]())
    parts = [chunks[k:k + EASY_PART] for k in range(0, len(chunks), EASY_PART)]
    futures = [annotate_workers.jobs.submit(classify_part, sent, [sc for c in part for sc in by_chunk[c]], method, split, part)
               for part in parts]
    result = {}
    try:
        for k, future in enumerate(futures):
            found, when, hashes = future.result()
            result.update(found)
            tracking_rows.note_hashes(state["dbfile"], when, hashes)
            progress((k + 1) / len(futures))
    finally:
        for future in futures:
            future.cancel()
    return result


def easy_scenes_async(state, method=None, split=False):
    """Scenes of scene_qc.csv the continuity proposal should resolve alone, by `method` ("rules":
    continuity.classify_scenes; "learned": scene_scorer.score_scenes; default easy_method()):
    {"method", "scenes": {start: why}, "scores": {start: score} (learned)} when known (memory, else
    $CONTINUITY_CACHE_DIR/<flat>[.learned][.split].json, while the tracking in the database, scene_qc.csv (and the model)
    are unchanged), else
    {"method", "pending": job} with a job classifying them started (minutes), or {"method", "error"} when that job
    failed (not started again until they change) or there is no trained model. split: of the continuity v2 proposals
    with merged blobs split in two (their own runs, model and cache; `split` in the answer)."""
    return {**_easy_scenes(state, easy_method(method), bool(split)), "split": bool(split)}


def _easy_scenes(state, method, split):
    if method == "learned" and scene_scorer.load_model(split=split) is None:
        return {"method": method, "error": f"no scene scorer trained (scripts/train_scene_scorer.py{' --split' if split else ''} "
                                           f"writes {scene_scorer.model_path(split)})"}
    dbfile = state["dbfile"]
    key = (dbfile, method, split)
    stamp = _easy_stamp(state, method, split)
    hit = _easy_cache.get(key)
    if hit and hit[0] == stamp:
        return {"method": method, **hit[1]}
    suffix = (".learned" if method == "learned" else "") + (".split" if split else "")
    path = os.path.join(EASY_CACHE_DIR, f"{to_flat(state['experiment'])}{suffix}.json")
    before, basis = {}, _easy_basis(state, method, split)
    try:
        with open(path) as handle:
            before = saved = json.load(handle)
        if saved.get("stamp") == stamp:
            value = {"scenes": saved["scenes"], **({"scores": saved["scores"]} if "scores" in saved else {})}
            _easy_cache[key] = (stamp, value)
            return {"method": method, **value}
    except (OSError, ValueError):
        pass
    scenes, _ = read_scenes(state["basedir"], state["experiment"], state["n_animals"])
    with _lock:
        job_id, job_stamp = _easy_running.get(key, (None, None))
        running = _jobs.get(str(job_id))
        if running is not None and running.status == "running":
            return {"method": method, "pending": running.to_dict()}
        if running is not None and running.status == "failed" and job_stamp == stamp:
            return {"method": method, "error": running.error or "the classification failed"}

        def work(job):
            job.update(0, status="running")
            chunks = sorted({sc["start"] // state["chunksize"] for sc in scenes})

            def contents(progress):
                out = {}
                for k, c in enumerate(chunks):
                    out[str(c)] = tracking_rows.chunk_hash(dbfile, c, state["chunksize"])
                    progress((k + 1) / len(chunks))
                return out
            value, content, result = None, None, None
            if before.get("basis") == basis and before.get("content"):
                # the database was written since, maybe not its tracking (Write validated tables, metadata)
                content = contents(lambda f: job.update(0, progress=min(0.99, f)))
                if content == before["content"]:
                    value = {k: before[k] for k in ("scenes", "scores") if k in before}
            if value is None:
                result = _classify_all(state, scenes, method, split, lambda f: job.update(0, progress=min(0.99, f)))
                value = {"scenes": {str(start): r["why"] for start, r in result.items() if r["easy"]}}
                if method == "learned":
                    value["scores"] = {str(start): round(r["p"], 4) for start, r in result.items() if r.get("p") is not None}
            _easy_cache[key] = (stamp, value)
            if content is None and state.get("config") is not None:
                content = contents(lambda f: None)
                if _easy_stamp(state, method, split) != stamp:      # written meanwhile: not what it was made from
                    content = None
            tracking_rows.keep_hashes(dbfile)
            try:
                os.makedirs(EASY_CACHE_DIR, exist_ok=True)
                tmp = f"{path}.tmp"
                with open(tmp, "w") as handle:
                    json.dump({"stamp": stamp, "basis": basis, "content": content, **value}, handle)
                os.replace(tmp, path)
            except OSError as error:
                logger.warning("Could not keep the easy scenes in %s: %s", path, error)
            job.result = {"easy": len(value["scenes"]), "scenes": len(scenes), "method": method, "classified": result is not None}
            job.update(0, status="done", progress=1.0)

        job = start_job(f"Easy scenes ({method}{', merged flies split' if split else ''}) of {to_flat(state['experiment'])}", [to_flat(state["experiment"])], work)
        _easy_running[key] = (job.id, stamp)
        return {"method": method, "pending": job.to_dict()}


def _running_job(job_id):
    job = _jobs.get(str(job_id)) if job_id is not None else None
    return job.to_dict() if job is not None and job.status == "running" else None


def integrations_elsewhere(experiment, registry=None):
    """The integrations / writes running for experiments other than this one: [{experiment (flat), job}].
    Each experiment has its own (one at a time per experiment); the Annotate tab names them, never stops them.
    registry: another {experiment: job id} (_preparing: the Prepare scenes jobs)."""
    here = to_flat(experiment)
    out = []
    for other, job_id in list((_integrating if registry is None else registry).items()):
        job = _running_job(job_id)
        if job is not None and to_flat(other) != here:
            out.append({"experiment": to_flat(other), "job": job})
    return sorted(out, key=lambda e: e["experiment"])


def _other_experiment(state, body):
    """409 answer when the request names an experiment that is not the one loaded in its view, else None"""
    named = (body or {}).get("experiment")
    if named and to_flat(named) != to_flat(state["experiment"]):
        return jsonify({"error": "another experiment is loaded", "loaded": to_flat(state["experiment"])}), 409
    return None


def _author():
    """The login user, else the annotator name of the Drive exchange tab (gdrive_exchange.py), else $USER"""
    if session.get("user"):
        return session["user"]
    from idtrackerai_validator_server.gdrive_exchange import read_config
    return read_config()["annotator"] or username() or "anonymous"


TRACKING_BOXES_S = 1.0  # s of one GET /api/annotate/tracking_boxes (the client asks again for the rest)
MAX_SAVE_FRAMES = 1000   # frames of one POST /api/annotate/frames, at most, and asked of GET /api/annotate/boxes
FRAMES_MS = 120          # GET /api/annotate/boxes answers with what it has after this


def write_frames(state, items, note=None, now=None, author=None, batch=None):
    """[(frame, checked boxes)] written in one transaction (a frame twice: the last wins); the responses of
    POST /api/annotate/frames, in order. note: kept in the log's author after the person's name
    ("<me> (<note>)", e.g. an accepted easy scene), the frame's author stays the person.
    batch: the frames are idtrackerai's boxes applied to the rest of a scene ("idtrackerai boxes to the end of the
    scene"): {"id"} of a batch of tracking_batches to add them to, or {"after", "first", "last"} to start one; what
    each frame was before (its boxes, author, time; NULL boxes = not saved) is kept in tracking_frames, in the same
    transaction, for undo_tracking. The log notes "idtrackerai boxes after frame A, batch N"; the responses carry
    "batch". With {"kind": "repair", "labels"} too: boxes left behind put back on their flies (stale_boxes.py; "boxes put
    back on their flies, frames A-B, batch N"). {"expect": {frame: its updated, None = not saved}}: ValueError, nothing
    written, when a frame was saved or unsaved since."""
    author, now = author or _author(), now or time.time()
    with _lock:
        con = _connect(state["basedir"], create=True)
        try:
            with con:
                if batch is not None:
                    batch_id = _tracking_batch(con, batch, author, now, [fn for fn, _ in items])
                    note = tracking_note(*con.execute("SELECT after, id, kind, first, last FROM tracking_batches WHERE id = ?",
                                                      (batch_id,)).fetchone())
                log_author = f"{author} ({note})" if note else author
                for frame_number, boxes in items:
                    con.execute("DELETE FROM boxes WHERE frame_number = ?", (frame_number,))
                    insert_boxes(con, frame_number, boxes)
                    con.execute("INSERT OR REPLACE INTO frames VALUES (?, ?, ?, ?)", (frame_number, author, now, len(boxes)))
                    con.execute("INSERT INTO log VALUES (?, ?, ?, ?)", (now, log_author, frame_number, json.dumps(boxes)))
        finally:
            con.close()
    schedule_swaps(state, {fn // state["chunksize"] for fn, _ in items}, author)
    return [{"frame_number": fn, "chunk": fn // state["chunksize"], "saved": True, "boxes": boxes, "author": author,
             "updated": now, **({"batch": batch_id} if batch is not None else {})} for fn, boxes in items]


# ---- swap completion: the other half of an exchange a person labelled (fragment_labels.py) ---------------------

_swap_pending = {}     # (basedir, dbfile) -> {chunks}
_swap_lock = threading.Lock()


def swaps_of_chunk(state, chunk, author):
    """fragment_labels.complete_swaps of a chunk with its saved labels of now -> (batch or None, n)"""
    fragment_labels.chunk_fragments(state["dbfile"], chunk, state["chunksize"])     # read outside the lock
    with _lock:
        con = _connect(state["basedir"], create=True)
        try:
            with con:
                labels, _ = chunk_fragment_labels(con, state["dbfile"], chunk, state["chunksize"], sidecar_path(state["basedir"]))
                return fragment_labels.complete_swaps(con, state["dbfile"], chunk, state["chunksize"], labels,
                                                      f"{author} (swap completion)")
        finally:
            con.close()


def schedule_swaps(state, chunks, author):
    """complete_swaps of these chunks in a thread (saves do not wait for the chunk's tracking to be read)"""
    if bundle_info(state["basedir"]) is not None or state.get("n_animals", 0) < 2 or not chunks:
        return
    key = (state["basedir"], state["dbfile"])
    with _swap_lock:
        pending = _swap_pending.get(key)
        if pending is not None:
            pending.update(chunks)
            return
        _swap_pending[key] = set(chunks)

    def run():
        while True:
            with _swap_lock:
                todo = _swap_pending.get(key)
                if not todo:
                    _swap_pending.pop(key, None)
                    return
                chunk = todo.pop()
            try:
                batch, n = swaps_of_chunk(state, chunk, author)
                if batch:
                    logger.info("Swap completion of chunk %s: %s fragment label(s), batch %s", chunk, n, batch)
            except Exception as exc:      # never fail a save for it
                logger.warning("Swap completion of chunk %s failed: %s", chunk, exc)
    threading.Thread(target=run, daemon=True, name="swap-completion").start()


def wait_swaps(timeout=30):
    """Wait until no swap completion is pending or running (tests: before their folder is removed) -> True when done"""
    end = time.time() + timeout
    while _swap_pending:
        if time.time() > end:
            return False
        time.sleep(0.02)
    return True


# --- the fragment solver (fragment_solver.py) and the Decisions queue ---------------------------------------

from idtrackerai_validator_server import fragment_solver, lab_paths as _lab_paths   # noqa: E402

FRAGMENT_SOLVER = str(_lab_paths.ANNOTATE_FRAGMENT_SOLVER).strip().lower() not in ("0", "false", "no", "")
_solving = {}          # flat -> job id
_solver_lock = threading.Lock()     # the cache file


def solve_chunk_now(state, chunk):
    """The solver's decisions of one chunk with the labels of now -> (decisions, person fragments, label decisions)"""
    fragment_labels.chunk_fragments(state["dbfile"], chunk, state["chunksize"])     # read outside the lock
    with _lock:
        con = _connect(state["basedir"], create=True)
        try:
            known, split, person = fragment_solver.chunk_known(con, state["dbfile"], chunk, state["chunksize"],
                                                              sidecar_path(state["basedir"]))
            current = {f: v for (_, f), v in fragment_labels.effective(con, chunk, kinds=("solver",)).items()}
        finally:
            con.close()
    decisions = fragment_solver.solve_chunk(state["dbfile"], chunk, state["chunksize"], known, split)
    return decisions, person, fragment_solver.label_decisions(chunk, decisions, person, current)


def _write_solver(state, writes, author, note):
    if not writes:
        return None, 0
    with _lock:
        con = _connect(state["basedir"], create=True)
        try:
            with con:
                return fragment_labels.write_batch(con, "solver", author, writes, note=note,
                                                   params=fragment_solver.SETTING)
        finally:
            con.close()


def _cache_chunk(state, chunk, decisions):
    with _solver_lock:
        cache = fragment_solver.read_cache(state["dbfile"])
        cache.setdefault("chunks", {})[str(chunk)] = fragment_solver.chunk_entry(decisions)
        cache["setting"] = fragment_solver.SETTING
        fragment_solver.write_cache(state["dbfile"], cache)


def solve_chunks(state, chunks, author, progress=None, stop=None):
    """The fragment solver on these chunks: every fragment decided by motion, its autos that change something written
    as ONE `solver` batch of fragment labels (undoable; earlier solver labels it no longer wants cleared in it), the
    asks kept for the Decisions queue. -> {batch, labels, chunks, counts, asks, stopped}"""
    writes, counts, asks, stopped = [], {}, 0, False
    by_chunk = {}
    for i, chunk in enumerate(chunks):
        if stop is not None and stop.is_set():
            stopped = True
            break
        try:
            decisions, _, chunk_writes = solve_chunk_now(state, chunk)
        except Exception as exc:     # a chunk without fragments, ...
            logger.warning("Fragment solver, chunk %s: %s", chunk, exc)
            continue
        writes += chunk_writes
        entry = fragment_solver.chunk_entry(decisions)
        by_chunk[str(chunk)] = entry
        asks += len(entry["asks"])
        for k, n in entry["counts"].items():
            counts[k] = counts.get(k, 0) + n
        if progress:
            progress((i + 1) / max(1, len(chunks)))
    note = f"fragment solver {fragment_solver.SETTING['name']}, {len(by_chunk)} chunks"
    batch, n = _write_solver(state, writes, f"{author} (fragment solver)", note)
    with _solver_lock:
        cache = fragment_solver.read_cache(state["dbfile"])
        cache.setdefault("chunks", {}).update(by_chunk)
        cache["setting"], cache["t"], cache["batch"] = fragment_solver.SETTING, time.time(), batch
        fragment_solver.write_cache(state["dbfile"], cache)
    return {"batch": batch, "labels": n, "chunks": len(by_chunk), "counts": counts, "asks": asks, "stopped": stopped}


def solver_chunks(state, start_zt=None, end_zt=None):
    """The chunks the solver runs on: those of the tab's scenes (scene_qc.csv + unsure boundaries), within the ZT range
    when given"""
    from idtrackerai_validator_server import annotate_pack, label_check
    chunks = sorted(annotate_pack.pack_frames(state))
    if start_zt is not None or end_zt is not None:
        lo, hi = label_check.chunk_range(state["basedir"], state["dbfile"], state["n_animals"], start_zt, end_zt)
        chunks = [c for c in chunks if lo <= c <= hi]
    return chunks


def decisions_queue(state):
    """The asks of the last solver run, minus the fragments a person / a decision / swap completion has labelled since
    and the skipped ones: [{chunk, fragment, first, last, n, lid, guess, margin, candidates, x, y}], the asks by margin
    (largest first), then the fragments without fly"""
    cache = fragment_solver.read_cache(state["dbfile"])
    skipped = cache.get("skipped") or {}
    out = []
    chunks = {int(c): v for c, v in (cache.get("chunks") or {}).items() if v.get("asks")}
    if not chunks:
        return out, cache
    con = _connect(state["basedir"])
    try:
        for chunk in sorted(chunks):
            known = set()
            if con is not None:
                labels, _ = chunk_fragment_labels(con, state["dbfile"], chunk, state["chunksize"], sidecar_path(state["basedir"]))
                known = set(fragment_labels.person_labels(labels)[0])
                known |= {f for (_, f) in fragment_labels.effective(con, chunk, kinds=("decision", "swap"))}
            for a in chunks[chunk]["asks"]:
                if a["fragment"] in known or f"{chunk}:{a['fragment']}" in skipped:
                    continue
                out.append({"chunk": chunk, **{k: a.get(k) for k in ("fragment", "first", "last", "n", "lid", "kind",
                                                                     "guess", "proposed", "margin", "candidates", "x", "y")}})
    finally:
        if con is not None:
            con.close()
    # the likeliest idtrackerai errors first: where it disagrees with a clear motion (margin > 60 px: idtrackerai right
    # 15-19 % of the time in the replay of 2026-12-19; < 10 px: 50-74 %), then the fragments no fly was close enough to
    out.sort(key=lambda a: (a["kind"] != "ask", -(a["margin"] or 0), a["first"]))
    return out, cache


def answer_decision(state, chunk, fragment, label, author):
    """A person's answer of an ask: the fragment's label as a `decision` (priority 3), then the chunk solved again
    (its other asks may follow) -> {batch, solver_batch, asks (of the chunk now)}"""
    frags = fragment_labels.chunk_fragments(state["dbfile"], chunk, state["chunksize"])
    v = frags.get(int(fragment))
    if v is None:
        raise KeyError(fragment)
    with _lock:
        con = _connect(state["basedir"], create=True)
        try:
            with con:
                batch, _ = fragment_labels.write_batch(
                    con, "decision", author,
                    [{"chunk": chunk, "fragment": int(fragment), "first_frame": v["first"], "last_frame": v["last"],
                      "label": str(label), "reason": "Decisions queue"}],
                    note=f"decision chunk {chunk} fragment {fragment}")
        finally:
            con.close()
    decisions, _, writes = solve_chunk_now(state, chunk)
    solver_batch, n = _write_solver(state, writes, f"{author} (fragment solver)",
                                    f"fragment solver {fragment_solver.SETTING['name']}, chunk {chunk} after a decision")
    _cache_chunk(state, chunk, decisions)
    return {"batch": batch, "solver_batch": solver_batch, "solver_labels": n}


def skip_decision(state, chunk, fragment, author, skip=True):
    with _solver_lock:
        cache = fragment_solver.read_cache(state["dbfile"])
        skipped = cache.setdefault("skipped", {})
        key = f"{int(chunk)}:{int(fragment)}"
        if skip:
            skipped[key] = {"by": author, "at": time.time()}
        else:
            skipped.pop(key, None)
        fragment_solver.write_cache(state["dbfile"], cache)


def person_fragments(state, con):
    """chunk -> {fragments a box saved in the chunk labels} (chunk_fragment_labels, cached per chunk), for
    fragment_labels.batch_status: a saved box overrides a fragment label"""
    def of(chunk):
        try:
            labels, _ = chunk_fragment_labels(con, state["dbfile"], chunk, state["chunksize"], sidecar_path(state["basedir"]))
        except Exception as exc:     # never fail the scenes for it
            logger.warning("Saved labels of chunk %s not read: %s", chunk, exc)
            return set()
        return {int(str(k).partition("@")[0]) for k, given in labels.items() if given}
    return of


def fragment_batches_info(state, limit=5, kinds=None):
    """The last fragment label batches (fragment_labels.list_batches, with whether each is still in force) for
    /api/annotate/scenes and /api/annotate/fragment_batches"""
    con = _connect(state["basedir"])
    if con is None:
        return []
    try:
        return fragment_labels.list_batches(con, limit, kinds, person=person_fragments(state, con))
    finally:
        con.close()


def apply_fragment_labels(boxes, rows, auto, person, frame_number, splits):
    """Boxes of a proposal (an unsaved frame) whose fragment has a fragment label (fragment_labels.effective of the
    chunk: {fragment: entry}) and no label a person saved in the chunk (`person`: chunk_fragment_labels' keys) take it,
    marked "auto" {kind, margin, batch, reason}; a local identity already on another box swaps with it."""
    if not auto:
        return boxes
    out = [dict(b) for b in boxes]
    for i, frag in enumerate(box_fragments(out, rows)):
        if frag is None or frag not in auto or frag in splits:
            continue
        if segment_key(frag, frame_number, splits) in person:
            continue
        entry = auto[frag]
        label, old = entry["label"], out[i]["label"]
        if old != label:
            for j, b in enumerate(out):
                if j != i and b["label"] == label:
                    b["label"] = old if old.isdigit() else ""
                    b.pop("inherited", None)
                    b.pop("auto", None)
        out[i]["label"] = label
        out[i].pop("inherited", None)
        out[i]["auto"] = {k: entry[k] for k in ("kind", "margin", "batch", "reason")}
    return out


def auto_row_labels(rows, auto, splits):
    """Machine rows without a person's label (fragment_row_labels) take their fragment's fragment label:
    "label", "label_auto" {kind, margin, batch}. In place."""
    for r in rows:
        frag = r.get("fragment")
        if frag is None or "label" in r or int(frag) not in auto or int(frag) in splits:
            continue
        entry = auto[int(frag)]
        r["label"] = entry["label"]
        r["label_auto"] = {k: entry[k] for k in ("kind", "margin", "batch")}
    return rows


# ---- idtrackerai boxes to the end of the scene: one batch of saves that can be undone ------------------------------

REPAIR = "repair"      # kind of the batches of stale_boxes.py


def tracking_note(after, batch, kind=None, first=None, last=None):
    """Marker of a frame saved by "idtrackerai boxes to the end of the scene" (or by a repair) in the log (after the
    person's name)"""
    if kind == REPAIR:
        return f"boxes put back on their flies, frames {first}-{last}, batch {batch}"
    return f"idtrackerai boxes after frame {after}, batch {batch}"


def _batch_name(kind):
    return "repair" if kind == REPAIR else "idtrackerai boxes batch"


def _tracking_batch(con, batch, author, now, frames):
    """Inside write_frames' transaction: the batch's id (made when batch has no "id"), with what each of `frames`
    is now kept in tracking_frames (a frame already in the batch keeps its first state). ValueError: no such batch,
    or a frame outside the batch's range, or saved since batch["expect"]."""
    if batch.get("expect") is not None:
        now_saved = {fn: con.execute("SELECT updated FROM frames WHERE frame_number = ?", (fn,)).fetchone() for fn in frames}
        changed = [fn for fn in frames if (now_saved[fn][0] if now_saved[fn] else None) != batch["expect"].get(fn)]
        if changed:
            raise ValueError(f"{len(changed)} frame(s) were saved meanwhile (the first: {changed[0]}); nothing was written")
    if batch.get("id") is not None:
        row = con.execute("SELECT id, first, last, undone FROM tracking_batches WHERE id = ?", (int(batch["id"]),)).fetchone()
        if row is None or row[3] is not None:
            raise ValueError(f"no idtrackerai boxes batch {batch['id']} to add frames to")
        batch_id, first, last = row[0], row[1], row[2]
    else:
        after, first, last = int(batch["after"]), int(batch["first"]), int(batch["last"])
        if not after < first <= last:
            raise ValueError("idtrackerai boxes: the frames must come after the current one")
        labels = json.dumps(batch["labels"]) if batch.get("labels") is not None else None
        batch_id = con.execute("INSERT INTO tracking_batches (t, author, after, first, last, frames, kind, labels) "
                               "VALUES (?, ?, ?, ?, ?, 0, ?, ?)",
                               (now, author, after, first, last, batch.get("kind"), labels)).lastrowid
    if any(not first <= fn <= last for fn in frames):
        raise ValueError(f"idtrackerai boxes batch {batch_id}: frames {first}-{last} only")
    known = {fn for (fn,) in con.execute("SELECT frame_number FROM tracking_frames WHERE batch = ?", (batch_id,))}
    rows = []
    for fn in dict.fromkeys(frames):
        if fn in known:
            continue
        meta = con.execute("SELECT author, updated FROM frames WHERE frame_number = ?", (fn,)).fetchone()
        prev = read_boxes(con, "WHERE b.frame_number = ?", (fn,)).get(fn, []) if meta else None
        rows.append((batch_id, fn, now, meta[0] if meta else None, meta[1] if meta else None,
                     json.dumps(prev) if meta else None))
    con.executemany("INSERT INTO tracking_frames VALUES (?, ?, ?, ?, ?, ?)", rows)
    # the time each frame was written with (several requests of one batch: each its own)
    con.executemany("UPDATE tracking_frames SET t = ? WHERE batch = ? AND frame_number = ?",
                    [(now, batch_id, fn) for fn in frames])
    con.execute("UPDATE tracking_batches SET frames = (SELECT COUNT(*) FROM tracking_frames WHERE batch = ?) WHERE id = ?",
                (batch_id, batch_id))
    return batch_id


def tracking_boxes(state, first, last, after=None, budget_s=None):
    """idtrackerai's boxes of frames first..last as the frame's "idtrackerai boxes" button gives them
    (_frame_payload with proposal=tracking: one box per blob with its local identity, then the labels a person gave
    the fragments in the saved frames of the chunk, inherit_labels), except that the frames after `after` up to
    `last` (those being replaced) give no labels: what they hold now is overwritten. -> ({frame: checked boxes},
    {frame: why not}, next frame to ask for or None); with budget_s, stops after that many seconds (one frame at
    least)."""
    keep_out = (after + 1 if after is not None else first, last)
    out, errors, until = {}, {}, None if budget_s is None else time.monotonic() + budget_s
    con = _connect(state["basedir"])
    try:
        for fn in range(first, last + 1):
            if until is not None and out and time.monotonic() > until:
                return out, errors, fn
            try:
                payload = _frame_payload(state, con, fn, "tracking", labels_without=keep_out)
                out[fn] = check_boxes([{k: b[k] for k in BOX_COLUMNS if k in b} for b in payload["boxes"]],
                                      state["n_animals"])
            except (ValueError, KeyError, sqlite3.Error) as exc:
                errors[fn] = str(exc)
    finally:
        if con is not None:
            con.close()
    return out, errors, None


def tracking_batches(state, limit=5, kind=None):
    """The last "idtrackerai boxes" batches (kind REPAIR: the last repairs): id, t, author, after, first, last, frames,
    undone, labels (of a repair), kept (frames still as written by it)"""
    con = _connect(state["basedir"])
    if con is None:
        return []
    try:
        with con:
            out = []
            for bid, t, author, after, first, last, frames, undone, labels in con.execute(
                    "SELECT id, t, author, after, first, last, frames, undone, labels FROM tracking_batches "
                    "WHERE kind IS ? ORDER BY id DESC LIMIT ?", (kind, limit)).fetchall():
                kept = con.execute("SELECT COUNT(*) FROM tracking_frames a JOIN frames f USING (frame_number) "
                                   "WHERE a.batch = ? AND f.updated = a.t", (bid,)).fetchone()[0]
                out.append({"id": bid, "t": t, "author": author, "after": after, "first": first, "last": last,
                            "frames": frames or 0, "undone": undone, "kept": kept,
                            **({"labels": json.loads(labels)} if labels else {})})
            return out
    finally:
        con.close()


def undo_tracking(state, batch, kind=None):
    """Each frame of an "idtrackerai boxes" batch (kind REPAIR: of a repair) still as the batch wrote it (frames.updated =
    its time) goes back to what it was: its boxes, author and time, or not saved; frames saved since are kept. Logged as
    "<me> (undo idtrackerai boxes, batch N)" ("undo boxes put back, batch N"). -> {"batch", "restored", "unsaved", "kept",
    "frames"}; LookupError: no such batch; ValueError: already undone."""
    author, now, name = _author(), time.time(), _batch_name(kind)
    with _lock:
        con = _connect(state["basedir"])
        if con is None:
            raise LookupError(f"no {name} {batch}")
        try:
            with con:
                row = con.execute("SELECT undone FROM tracking_batches WHERE id = ? AND kind IS ?", (batch, kind)).fetchone()
                if row is None:
                    raise LookupError(f"no {name} {batch}")
                if row[0] is not None:
                    raise ValueError(f"{name} {batch} was undone already")
                rows = con.execute("SELECT a.frame_number, a.prev_author, a.prev_updated, a.prev_boxes "
                                   "FROM tracking_frames a JOIN frames f USING (frame_number) "
                                   "WHERE a.batch = ? AND f.updated = a.t ORDER BY a.frame_number", (batch,)).fetchall()
                total = con.execute("SELECT COUNT(*) FROM tracking_frames WHERE batch = ?", (batch,)).fetchone()[0]
                restored, unsaved = [], []
                log_author = f"{author} (undo {'boxes put back' if kind == REPAIR else 'idtrackerai boxes'}, batch {batch})"
                for fn, prev_author, prev_updated, prev_boxes in rows:
                    con.execute("DELETE FROM boxes WHERE frame_number = ?", (fn,))
                    if prev_boxes is None:
                        con.execute("DELETE FROM frames WHERE frame_number = ?", (fn,))
                        unsaved.append(fn)
                    else:
                        boxes = json.loads(prev_boxes)
                        insert_boxes(con, fn, boxes)
                        con.execute("INSERT OR REPLACE INTO frames VALUES (?, ?, ?, ?)", (fn, prev_author, prev_updated, len(boxes)))
                        restored.append(fn)
                    con.execute("INSERT INTO log VALUES (?, ?, ?, ?)", (now, log_author, fn, prev_boxes or "null"))
                con.execute("UPDATE tracking_batches SET undone = ? WHERE id = ?", (now, batch))
        finally:
            con.close()
    # swap labels given because of the batch's boxes go with them
    schedule_swaps(state, {fn // state["chunksize"] for fn in restored + unsaved}, author)
    return {"batch": batch, "restored": len(restored), "unsaved": len(unsaved), "kept": total - len(rows),
            "frames": sorted(restored + unsaved)}


# ---- Accept all easy scenes: their proposals saved in one go, as one batch that can be undone ----------------------

_accepting = {}   # experiment -> job id
_accept_stop = {}  # experiment -> threading.Event


def accept_batches(state, limit=10):
    """The last accept batches of the loaded experiment: id, t, author, note, continuity, method, scenes (count),
    frames (saved), skipped (count), ended, undone, kept (frames still as accepted), split (merged flies split)"""
    con = _connect(state["basedir"])
    if con is None:
        return []
    try:
        with con:
            rows = con.execute("SELECT id, t, author, note, continuity, method, scenes, frames, skipped, ended, undone, split "
                               "FROM accept_batches ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            out = []
            for bid, t, author, note, cont, method, scenes, frames, skipped, ended, undone, split in rows:
                kept = con.execute("SELECT COUNT(*) FROM accept_frames a JOIN frames f USING (frame_number) "
                                   "WHERE a.batch = ? AND f.updated = ?", (bid, t)).fetchone()[0]
                out.append({"id": bid, "t": t, "author": author, "note": note, "continuity": cont, "method": method,
                            "split": bool(split),
                            "scenes": len(json.loads(scenes or "[]")), "frames": frames or 0,
                            "skipped": len(json.loads(skipped or "{}")), "ended": ended, "undone": undone,
                            "kept": kept})
            return out
    finally:
        con.close()


def accept_note(batch, continuity_version_, method, score=None, split=False):
    """Marker of an accepted frame in the log (after the person's name): "accepted easy scene, continuity2,
    learned 0.97, batch 3" ("continuity2 split": with merged flies split in two) """
    parts = ["accepted easy scene", ("continuity" if continuity_version_ == 1 else f"continuity{continuity_version_}")
             + (" split" if split else ""),
             method if score is None else f"{method} {score:.2f}", f"batch {batch}"]
    return ", ".join(parts)


def accept_scenes(state, scenes, version, method, author, get_state=None, stop=None, progress=None,
                  split=False):
    """Save the proposal (frame_payload with this continuity version and split choice) of every frame of `scenes` ([{start, length,
    score?}], in frame order) that nobody saved, through write_frames (one transaction per scene, all with the
    batch's time), as batch rows of accept_batches / accept_frames. get_state(): stops when another experiment gets
    loaded (the proposals read the loaded recording's frames). A scene where split flies may have swapped (a frame's
    "swaps") is skipped whole. Returns {"batch", "frames", "scenes", "skipped"
    {frame: why}, "stopped"}."""
    now = time.time()
    scenes = sorted(scenes, key=lambda sc: int(sc["start"]))
    with _lock:
        con = _connect(state["basedir"], create=True)
        with con:
            cur = con.execute("INSERT INTO accept_batches (t, author, note, continuity, method, scenes, frames, skipped, split) "
                              "VALUES (?, ?, ?, ?, ?, ?, 0, '{}', ?)",
                              (now, author, accept_note(0, version, method, split=split).replace(", batch 0", ""), version,
                               method, json.dumps(scenes), int(bool(split))))
            batch = cur.lastrowid
        con.close()
    total = sum(int(sc["length"]) for sc in scenes) or 1
    seen, saved_n, skipped, stopped = 0, 0, {}, False
    for sc in scenes:
        if (stop is not None and stop.is_set()) or \
                (get_state is not None and (get_state() or {}).get("experiment") != state["experiment"]):
            stopped = True
            break
        start, length = int(sc["start"]), int(sc["length"])
        con = _connect(state["basedir"])
        done = {fn for (fn,) in con.execute("SELECT frame_number FROM frames WHERE frame_number BETWEEN ? AND ?",
                                            (start, start + length - 1))} if con is not None else set()
        if con is not None:
            con.close()
        items, swap = [], None
        for fn in range(start, start + length):
            seen += 1
            if fn in done:
                continue
            try:
                payload = frame_payload(state, fn, None, version, split)
                if payload["saved"]:
                    continue
                if payload["swaps"] and swap is None:
                    swap = f"not accepted, look at frame {fn}: {payload['swaps'][0]['why']}"
                items.append((fn, check_boxes([{k: b[k] for k in BOX_COLUMNS if k in b}
                                               for b in payload["boxes"]], state["n_animals"])))
            except (ValueError, KeyError, sqlite3.Error) as exc:
                skipped[str(fn)] = str(exc)
        if get_state is not None and (get_state() or {}).get("experiment") != state["experiment"]:
            stopped = True     # the proposals of this scene may have read another recording: not written
            break
        if swap is not None:       # easy when classified, but not from today's anchor: nothing of it is written
            skipped.update({str(fn): swap for fn, _ in items})
            items = []
        if items:
            score = sc.get("score")
            write_frames(state, items, note=accept_note(batch, version, method, score, split), now=now, author=author)
            with _lock:
                con = _connect(state["basedir"])
                with con:
                    con.executemany("INSERT INTO accept_frames (batch, frame_number) VALUES (?, ?)",
                                    [(batch, fn) for fn, _ in items])
                    con.execute("UPDATE accept_batches SET frames = frames + ? WHERE id = ?", (len(items), batch))
                con.close()
            saved_n += len(items)
        if progress is not None:
            progress(seen / total)
    with _lock:
        con = _connect(state["basedir"])
        with con:
            con.execute("UPDATE accept_batches SET skipped = ?, ended = ? WHERE id = ?",
                        (json.dumps(skipped), time.time(), batch))
        con.close()
    return {"batch": batch, "frames": saved_n, "scenes": len(scenes), "skipped": skipped, "stopped": stopped}


def undo_accept(state, batch):
    """Unsave the frames of an accept batch still as it saved them (frames.updated = the batch's time); frames
    saved again since are kept. Returns {"batch", "removed", "kept"}; LookupError when there is no such batch."""
    author, now = _author(), time.time()
    with _lock:
        con = _connect(state["basedir"])
        if con is None:
            raise LookupError(f"no accept batch {batch}")
        try:
            with con:
                row = con.execute("SELECT t, undone FROM accept_batches WHERE id = ?", (batch,)).fetchone()
                if row is None:
                    raise LookupError(f"no accept batch {batch}")
                t = row[0]
                frames = [fn for (fn,) in con.execute("SELECT frame_number FROM accept_frames WHERE batch = ?", (batch,))]
                removed = [fn for (fn,) in con.execute(
                    "SELECT a.frame_number FROM accept_frames a JOIN frames f USING (frame_number) "
                    "WHERE a.batch = ? AND f.updated = ?", (batch, t))]
                for fn in removed:
                    con.execute("DELETE FROM boxes WHERE frame_number = ?", (fn,))
                    con.execute("DELETE FROM frames WHERE frame_number = ?", (fn,))
                    con.execute("INSERT INTO log VALUES (?, ?, ?, ?)",
                                (now, f"{author} (undo accepted easy scenes, batch {batch})", fn, "null"))
                con.execute("UPDATE accept_batches SET undone = ? WHERE id = ?", (now, batch))
        finally:
            con.close()
    return {"batch": batch, "removed": len(removed), "kept": len(frames) - len(removed), "frames": removed}


def continuity_version(asked=None, want=None):
    """Tracker of the continuity proposal: 2 for ?proposal=continuity2, else ?continuity= (1 / 2), else the server's
    default (ANNOTATE_CONTINUITY_VERSION)"""
    if want == "continuity2":
        return 2
    try:
        asked = int(asked)
    except (TypeError, ValueError):
        asked = None
    return asked if asked in (1, 2) else CONTINUITY_VERSION


def split_choice(asked, version):
    """Merged blobs split in two boxes: ?split= / "split" of a request (1 / 0, true / false), else the server's default
    (ANNOTATE_SPLIT_MERGED); only continuity v2 does it"""
    if asked is None:
        return SPLIT_MERGED and version == 2
    return str(asked).lower() in ("1", "true") and version == 2


UNCERTAIN_BLOCK = 100     # frames the tracker follows at a time in uncertain_frames (it lets the others in between)
NO_ANCHOR = "no frame to follow identities from in this chunk: idtrackerai's boxes"


def uncertain_frames(state, first, last, split=None, after=None, swaps=None):
    """[[frame, [why]]] of the frames of [first, last] (a scene) nobody saved whose proposal should be looked at, as
    each would open: continuity v2 (split or not) from the frame saved last before it (its `uncertain`); the solver's
    proposal where there is one (its flags); idtrackerai's where the chunk has no anchor. after: only the first such
    frame after it (stops there). swaps: a dict, filled with {frame: [{"flies", "why"}]} of the frames where split flies
    may have swapped, as frame_payload's "swaps". Read only."""
    split = SPLIT_MERGED if split is None else bool(split)
    size, scenes = state["chunksize"], _cached_scenes(state["basedir"], state["experiment"], state["n_animals"])
    begin = first if after is None else max(first, after + 1)
    found = []
    for chunk in range(begin // size, last // size + 1):
        lo, hi = max(begin, chunk * size), min(last, (chunk + 1) * size - 1)
        saved, solver, labels, splits = [], {}, {}, {}
        con = _connect(state["basedir"])
        if con is not None:
            try:
                with con:
                    saved = con.execute("SELECT frame_number, updated FROM frames WHERE frame_number >= ? AND frame_number <= ? "
                                        "ORDER BY frame_number", (chunk * size, hi)).fetchall()
                    solver = {fn: json.loads(flags or "[]") for fn, flags in con.execute(
                        "SELECT frame_number, flags FROM proposal_frames WHERE frame_number >= ? AND frame_number <= ?", (lo, hi))}
                    labels, splits = chunk_fragment_labels(con, state["dbfile"], chunk, size,
                                                           os.path.join(_validation_folder(state["basedir"]), DB_NAME))
                    # the stretches between saved frames, each followed from the one before it
                    before = [r for r in saved if r[0] < lo][-1:]
                    inside = [r for r in saved if r[0] >= lo]
                    edges = [(before[0] if before else None, lo)] + [(r, r[0] + 1) for r in inside]
                    ends = [r[0] - 1 for r in inside] + [hi]
                    boxes = {r[0]: read_boxes(con, "WHERE b.frame_number = ?", (r[0],)).get(r[0], [])
                             for (r, a), b in zip(edges, ends) if r is not None and a <= b}
            finally:
                con.close()
        else:
            edges, ends, boxes = [(None, lo)], [hi], {}
        translate = (lambda fn, _rows: anchor_labels(state["dbfile"], fn, state["n_animals"], labels, splits or {})) \
            if labels else None
        for (row, a), b in zip(edges, ends):
            if a > b:
                continue
            run = None
            if any(fn not in solver for fn in range(a, b + 1)):
                key, make = continuity.anchor_run(state["dbfile"], a, size, state["n_animals"], scenes,
                                                  (row[0], boxes[row[0]], row[1]) if row is not None else None,
                                                  translate, version=2, split=split,
                                                  halves=BlobHalves(state["contours"], state["dbfile"]))
                run = continuity._get_run(key, make) if key is not None else None
            for start in range(a, b + 1, UNCERTAIN_BLOCK):
                end = min(b, start + UNCERTAIN_BLOCK - 1)
                results = {}
                if run is not None:
                    run.follow(end)
                    with run.lock:
                        here = [fn for fn in range(start, end + 1) if fn in run.results]
                        earlier = {fn: continuity.swaps_before_scene(run, fn, scenes) for fn in here}
                        results = {fn: [s["why"] for s in earlier[fn]] + run.results[fn]["uncertain"] for fn in here}
                        if swaps is not None:
                            found_swaps = {fn: earlier[fn] + run.results[fn].get("swaps", []) for fn in here if fn not in solver}
                            swaps.update({fn: s for fn, s in found_swaps.items() if s})
                for fn in range(start, end + 1):
                    why = solver[fn] if fn in solver else [NO_ANCHOR] if run is None else results.get(fn)
                    if why:
                        found.append([fn, why])
                        if after is not None:
                            return found
    return found


def frame_payload(state, frame_number, want=None, continuity=None, split=None):
    """_frame_payload with a connection to the annotations database (None without)"""
    con = _connect(state["basedir"])
    try:
        return _frame_payload(state, con, frame_number, want, continuity, split)
    finally:
        if con is not None:
            con.close()


def _frame_payload(state, con, frame_number, want=None, continuity=None, split=None, labels_without=None):
    """What /api/annotate/frame/<n> answers (want: its ?proposal=): the saved boxes, else the solver's /
    continuity / idtrackerai's proposal, with the machine rows, fragment events and splits, clock, ...
    Also the frames of the Annotate tab's pre-download (annotate_pack.chunk_data). split: ?split= (merged blobs
    split in two boxes by continuity v2; None = SPLIT_MERGED). "uncertain": why a continuity v2 proposal should be
    looked at ([] = it can be accepted as it is; null for other sources)."""
    chunk = frame_number // state["chunksize"]
    rows = _machine_rows(state["dbfile"], frame_number)
    saved, meta, solver, flags = None, None, None, []
    labels, splits, auto = {}, {}, {}
    if con is not None:
        with con:
            auto = {f: v for (_, f), v in fragment_labels.effective(con, chunk).items()}
            meta = con.execute("SELECT author, updated FROM frames WHERE frame_number = ?", (frame_number,)).fetchone()
            if meta:
                saved = read_boxes(con, "WHERE b.frame_number = ?", (frame_number,)).get(frame_number, [])
            pf = con.execute("SELECT flags FROM proposal_frames WHERE frame_number = ?", (frame_number,)).fetchone()
            if pf:
                flags = json.loads(pf[0] or "[]")
                solver = [{"x0": a, "y0": b, "x1": c, "y1": d, "label": lab or "", "note": note or "", "confidence": conf}
                          for a, b, c, d, lab, note, conf in con.execute(
                              "SELECT x0, y0, x1, y1, label, note, confidence FROM proposals WHERE frame_number = ? ORDER BY rowid",
                              (frame_number,))]
            labels, splits = chunk_fragment_labels(con, state["dbfile"], chunk, state["chunksize"], sidecar_path(state["basedir"]))
            if labels_without is not None:
                # (tracking_boxes) the saved frames of this range are being replaced: their labels are not inherited
                a, b = labels_without
                labels = {k: [x for x in v if not a <= x[0] <= b] for k, v in labels.items()}
                labels = {k: v for k, v in labels.items() if v}
                splits = {f: [x for x in v if not a <= x <= b] for f, v in splits.items()}
                splits = {f: v for f, v in splits.items() if v}
    proposal, source = None, None
    anchor, uncertain, swaps = None, None, []
    version = continuity_version(continuity, want)

    def frame_contours():
        try:
            return state["contours"](frame_number)
        except Exception as exc:
            logger.warning("No contours for frame %s: %s", frame_number, exc)
            return []

    if solver is not None and (saved is None or want) and want not in ("tracking", "continuity", "continuity2"):
        proposal, source = solver, "solver"
    elif saved is None or want:
        # continuity (identities followed by position) unless idtrackerai's boxes are asked for; idtrackerai's
        # when it has no anchor in the chunk
        if want != "tracking" and bundle_info(state["basedir"]) is None:
            try:
                found = continuity_proposal(state, con, frame_number, rows, frame_contours(), labels, splits,
                                            version=version, split=split)
            except (sqlite3.Error, ValueError) as exc:
                logger.warning("No continuity proposal for frame %s: %s", frame_number, exc)
                found = None
            if found is not None:
                proposal, flags, anchor, uncertain, swaps = found
                source = "continuity2" if version == 2 else "continuity"
        if proposal is None:
            source = "tracking"
            width, height = state["size"]()
            proposal = propose(rows, frame_contours(), width, height)
    # a person's labels of the fragments in the chunk go first, as for the solver and idtrackerai's; the continuity
    # proposal has them already (its anchor: a saved frame, or idtrackerai's put in them by anchor_labels), and
    # inheriting on top of it would undo what it followed through a crossing (new fragments keep no label)
    if proposal is not None and source not in ("continuity", "continuity2"):
        proposal = inherit_labels(proposal, rows, labels, frame_number, splits)
    # labels of whole fragments (swap completion, solver, decisions) below a person's: what the integration will do
    if proposal is not None and auto:
        proposal = apply_fragment_labels(proposal, rows, auto, labels, frame_number, splits)
    fragment_row_labels(rows, labels, splits, frame_number)
    auto_row_labels(rows, auto, splits)
    return {
        "frame_number": frame_number, "chunk": chunk, "source": source if proposal is not None else "saved",
        "flags": flags, "has_solver": solver is not None, "anchor": anchor, "uncertain": uncertain, "swaps": swaps,
        "saved": saved is not None, "boxes": proposal if proposal is not None else saved,
        "author": meta[0] if meta else None, "updated": meta[1] if meta else None,
        "machine": rows, "concatenation": _concatenation(state["dbfile"], chunk),
        "clock": _clock(state["dbfile"], frame_number),
        "fragment_events": fragment_events(state["dbfile"], frame_number, state["chunksize"]),
        "fragment_splits": {str(f): fs for f, fs in splits.items()},
    }


def register_box_annotations(app, get_state):
    """get_state() -> None (no database) or a dict with experiment, basedir, dbfile, chunksize,
    n_animals, contours(frame_number) -> list, size() -> (width, height)."""

    def state_or_error():
        state = get_state()
        if state is None:
            return None, (jsonify({"error": "load an experiment with a tracking database"}), 400)
        return state, None

    @app.route("/api/annotate/link", methods=["GET"])
    def annotate_link():
        """?frame_number=N[&experiment=E][&tab=annotate|group_viewer]: link opening E (default the loaded one)
        at frame N, with the address this browser used (links.frame_url)."""
        experiment = request.args.get("experiment")
        if not experiment:
            state = get_state()
            if state is None:
                return jsonify({"error": "no experiment given or loaded"}), 400
            experiment = state["experiment"]
        try:
            frame_number = int(request.args["frame_number"])
            url = links.frame_url(experiment, frame_number, tab=request.args.get("tab", "annotate"),
                                  base_url=request.host_url)
        except (KeyError, ValueError) as error:
            return jsonify({"error": f"frame_number (integer) and tab: {error}"}), 400
        return jsonify({"url": url, "experiment": to_flat(experiment), "frame_number": frame_number})

    @app.route("/api/annotate/scenes", methods=["GET"])
    def annotate_scenes():
        state, error = state_or_error()
        if error:
            return error
        scenes, source = read_scenes(state["basedir"], state["experiment"], state["n_animals"])
        bundle = source["kind"] == "bundle"
        if request.args.get("only") == "easy":      # asked every few seconds while they are classified
            wanted = split_choice(request.args.get("split"), continuity_version(request.args.get("continuity")))
            return jsonify({"experiment": state["experiment"],
                            "easy": easy_scenes_async(state, request.args.get("easy"), wanted)
                            if source["kind"] == "scene_qc" and state["n_animals"] > 1 else None,
                            "quiet": quiet_scenes_async(state, scenes)
                            if source["kind"] == "scene_qc" and state["n_animals"] > 1 else {}})
        # scenes the continuity proposal should resolve alone (not for a bundle: no continuity proposal there)
        version = continuity_version(request.args.get("continuity"))
        easy = easy_scenes_async(state, request.args.get("easy"), split_choice(request.args.get("split"), version)) \
            if source["kind"] == "scene_qc" and state["n_animals"] > 1 else None
        # the range the proposer looked at (before the chunk boundaries are added: only scene_qc.csv's scenes)
        coverage = None if bundle or source["kind"] != "scene_qc" else \
            scene_coverage(state["basedir"], state["dbfile"], scenes, state["chunksize"])
        # a bundle's database holds only the scene frames: its boundaries are in scenes.json already
        boundaries = [] if bundle else unsure_boundaries_async(state["dbfile"], state["chunksize"], state["n_animals"])
        scenes = add_boundary_scenes(scenes, boundaries or [], state["chunksize"])
        # boundaries None: still being checked, the client asks again
        source = {**source, "boundaries": None if boundaries is None else len(boundaries)}
        clocks = _clocks(state["dbfile"], [sc["start"] for sc in scenes])
        for sc in scenes:
            sc["clock"] = clocks.get(sc["start"])
        annotated, flagged, proposed, run = [], [], 0, None
        con = _connect(state["basedir"])
        if con is not None:
            with con:
                annotated = [{"frame_number": fn, "author": a, "updated": u, "n_boxes": n}
                             for fn, a, u, n in con.execute("SELECT frame_number, author, updated, n_boxes FROM frames ORDER BY frame_number")]
                flagged = [fn for (fn,) in con.execute(
                    "SELECT frame_number FROM proposal_frames WHERE flags != '[]' ORDER BY frame_number")]
                proposed = con.execute("SELECT COUNT(*) FROM proposal_frames").fetchone()[0]
                last = con.execute("SELECT t, model, scenes, frames, summary FROM proposal_runs ORDER BY t DESC LIMIT 1").fetchone()
                if last:
                    run = {"t": last[0], "model": last[1], "scenes": last[2], "frames": last[3], "summary": json.loads(last[4] or "{}")}
            con.close()
        integration = integration_panel(state)
        return jsonify({
            **integration,
            "experiment": state["experiment"], "n_animals": state["n_animals"], "chunksize": state["chunksize"],
            "labels": [str(i) for i in range(1, state["n_animals"] + 1)], "tags": TAGS,
            "scenes": scenes, "source": source, "annotated": annotated,
            "database": os.path.join(_validation_folder(state["basedir"]), DB_NAME),
            "integrating": _running_job(_integrating.get(state["experiment"])),
            "integrating_elsewhere": integrations_elsewhere(state["experiment"]),
            "flagged": flagged, "proposed_frames": proposed, "proposal_run": run,
            "proposing": _proposing.get(state["experiment"]),
            # the running Prepare scenes job of this experiment (null when none), and those of others (each
            # experiment has its own, any number at once)
            "preparing": _running_job(_preparing.get(state["experiment"])),
            "preparing_elsewhere": integrations_elsewhere(state["experiment"], _preparing),
            "bundle": bundle,
            "coverage": coverage,
            "easy": easy,
            # scenes in which no fragment starts or ends ({start: why}; None while being found): done without a person
            "quiet": quiet_scenes_async(state, [sc for sc in scenes if sc.get("boundary") is None])
            if source["kind"] == "scene_qc" and state["n_animals"] > 1 else {},
            "fragment_batches": fragment_batches_info(state),
            # what the client may choose, and the server's defaults
            "options": {"continuity_default": CONTINUITY_VERSION, "easy_default": easy_method(),
                        "split_default": SPLIT_MERGED,
                        "learned_available": scene_scorer.load_model() is not None,
                        "learned_split_available": scene_scorer.load_model(split=True) is not None},
            "accept_batches": accept_batches(state),
            "tracking_batches": tracking_batches(state),
            "accepting": _running_job(_accepting.get(to_flat(state["experiment"]))),
        })

    @app.route("/api/annotate/queue", methods=["GET"])
    def annotate_queue():
        """The validation queue (validation_queue) of the person asking: `me`, `items`, `analyzed`."""
        me = _author()
        items, analyzed = validation_queue(os.environ["FLYHOSTEL_VIDEOS"], me)
        return jsonify({"me": me, "items": items, "analyzed": analyzed})

    @app.route("/api/annotate/unprepared", methods=["GET"])
    def annotate_unprepared():
        """Experiments of more than one animal without prepared scenes (unprepared_experiments): `items`, `groups`
        (experiments of more than one animal), `max_running` (PREPARE_MAX_RUNNING)"""
        items, groups = unprepared_experiments(os.environ["FLYHOSTEL_VIDEOS"])
        return jsonify({"items": items, "groups": groups, "max_running": PREPARE_MAX_RUNNING})

    @app.route("/api/annotate/queue/meta", methods=["GET"])
    def annotate_queue_meta():
        """?experiment=<flat>: experiment_meta, shown when hovering its row of the validation queue"""
        experiment = to_flat(request.args.get("experiment", ""))
        if not experiment or "/" in experiment or ".." in experiment:
            return jsonify({"error": "experiment required"}), 400
        try:
            return jsonify(experiment_meta(os.environ["FLYHOSTEL_VIDEOS"], experiment))
        except OSError:
            return jsonify({"error": f"no database for {experiment}"}), 404

    @app.route("/api/annotate/queue/hide", methods=["POST"])
    def annotate_queue_hide():
        """{"experiment", "hidden": bool}: take it out of this person's queue (or back in)"""
        body = request.get_json(silent=True) or {}
        if not body.get("experiment"):
            return jsonify({"error": "experiment required"}), 400
        hidden = write_hidden(_author(), to_flat(body["experiment"]), bool(body.get("hidden", True)))
        return jsonify({"hidden": sorted(hidden)})

    @app.route("/api/annotate/frame/<int:frame_number>", methods=["GET"])
    def annotate_frame(frame_number):
        state, error = state_or_error()
        if error:
            return error
        want, asked = request.args.get("proposal"), request.args.get("continuity")
        return jsonify(frame_payload(state, frame_number, want, asked,
                                     split_choice(request.args.get("split"), continuity_version(asked, want))))

    @app.route("/api/annotate/outlines/<int:frame_number>", methods=["GET"])
    def annotate_outlines(frame_number):
        """The outlines a box of this frame is matched with by the integration (frame_outlines): the Annotate tab
        asks for them when a box is drawn or moved, to show which blobs it takes"""
        state, error = state_or_error()
        if error:
            return error
        try:
            return jsonify({"frame_number": frame_number, **frame_outlines(state, frame_number)})
        except LookupError as exc:
            return jsonify({"error": str(exc), "kind": "blobs", "outlines": []}), 404

    @app.route("/api/annotate/boxes", methods=["GET"])
    def annotate_boxes():
        """?frames=n,n,...[&experiment=&continuity=&split=]: {"experiment", "frames": {n: the answer of
        /api/annotate/frame/<n>}} of the first of them, in the order asked, as many as FRAMES_MS allow (one at least);
        the client asks again for the others. 409 when another experiment is loaded."""
        state, error = state_or_error()
        if error:
            return error
        if request.args.get("experiment") and to_flat(request.args["experiment"]) != to_flat(state["experiment"]):
            return jsonify({"error": "another experiment is loaded"}), 409
        try:
            frames = [int(f) for f in request.args["frames"].split(",")]
        except (KeyError, ValueError):
            return jsonify({"error": "frames: frame numbers separated by commas"}), 400
        if not 0 < len(frames) <= MAX_SAVE_FRAMES:
            return jsonify({"error": f"frames: 1 to {MAX_SAVE_FRAMES}"}), 400
        version = continuity_version(request.args.get("continuity"))
        split = split_choice(request.args.get("split"), version)
        out, until = {}, time.monotonic() + FRAMES_MS / 1000
        con = _connect(state["basedir"])
        try:
            for fn in frames:
                try:
                    out[str(fn)] = _frame_payload(state, con, fn, None, version, split)
                except Exception:
                    if not out:
                        raise
                    break         # asked first the next time: its error is its own answer
                if time.monotonic() > until:
                    break
        finally:
            if con is not None:
                con.close()
        return Response(json.dumps({"experiment": state["experiment"], "frames": out}, separators=(",", ":")),
                        mimetype="application/json")

    @app.route("/api/annotate/uncertain", methods=["GET"])
    def annotate_uncertain():
        """Frames of a scene to look at: ?start=&length= (a scene) &continuity=2&split=1|0 [&after=frame]. Nothing is
        written. {"experiment", "frames": [[frame, [why]]], "swaps": {frame: [{"flies", "why"}]}}: the frames nobody
        saved whose proposal is uncertain (uncertain_frames), with after only the next one after it, and those of them
        where split flies may have swapped (Save all stops there until they are checked).
        `frame`: the doubt is about that frame, before the scene. 400 with continuity v1, which does not say."""
        state, error = state_or_error()
        if error:
            return error
        try:
            start, length = int(request.args["start"]), int(request.args["length"])
            after = int(request.args["after"]) if request.args.get("after") else None
        except (KeyError, ValueError):
            return jsonify({"error": "start and length (frames) are needed"}), 400
        if start < 0 or not 0 < length <= MAX_SCENE_LENGTH + 10:
            return jsonify({"error": "not a scene"}), 400
        version = continuity_version(request.args.get("continuity"), None)
        if version != 2:
            return jsonify({"error": "only continuity v2 says which frames it is unsure of"}), 400
        if bundle_info(state["basedir"]) is not None:
            return jsonify({"error": BUNDLE_ERROR}), 400
        swaps = {}
        frames = uncertain_frames(state, start, start + length - 1, split_choice(request.args.get("split"), version), after, swaps)
        return jsonify({"experiment": state["experiment"], "frames": frames, "swaps": {str(fn): s for fn, s in swaps.items()}})

    @app.route("/api/annotate/frame/<int:frame_number>", methods=["POST"])
    def annotate_save(frame_number):
        state, error = state_or_error()
        if error:
            return error
        body = request.get_json(silent=True) or {}
        if body.get("experiment") and to_flat(body["experiment"]) != to_flat(state["experiment"]):
            return jsonify({"error": "another experiment is loaded"}), 409
        try:
            boxes = check_boxes(body.get("boxes") or [], state["n_animals"])
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(write_frames(state, [(frame_number, boxes)])[0])

    @app.route("/api/annotate/frames", methods=["POST"])
    def annotate_save_many():
        """{"experiment", "frames": [{"frame_number", "boxes"}]}: several frames saved in one transaction (one per
        frame cost ~0.1-0.2 s on the HDDs, mostly the journal's syncs: Save all of 368 frames took 79 s).
        "saved": [as POST /api/annotate/frame/<n>], "errors": {frame: text} (those frames not saved, the others are)."""
        state, error = state_or_error()
        if error:
            return error
        body = request.get_json(silent=True) or {}
        if body.get("experiment") and to_flat(body["experiment"]) != to_flat(state["experiment"]):
            return jsonify({"error": "another experiment is loaded"}), 409
        frames = body.get("frames")
        if not isinstance(frames, list) or len(frames) > MAX_SAVE_FRAMES:
            return jsonify({"error": f"frames: a list of at most {MAX_SAVE_FRAMES}"}), 400
        items, errors = [], {}
        for entry in frames:
            try:
                fn = int(entry["frame_number"])
            except (KeyError, TypeError, ValueError):
                return jsonify({"error": f"bad frame {entry!r}"}), 400
            try:
                items.append((fn, check_boxes(entry.get("boxes") or [], state["n_animals"])))
            except ValueError as exc:
                errors[str(fn)] = str(exc)
        batch = body.get("tracking_batch")
        if batch is None:
            return jsonify({"saved": write_frames(state, items) if items else [], "errors": errors})
        # idtrackerai boxes to the end of the scene: kept as one batch that can be undone
        if not isinstance(batch, dict):
            return jsonify({"error": "tracking_batch: {id} or {after, first, last}"}), 400
        if not items:
            return jsonify({"saved": [], "errors": errors, "batch": batch.get("id")})
        batch = {k: batch[k] for k in ("id", "after", "first", "last") if k in batch}
        try:
            saved = write_frames(state, items, batch=batch)
        except (ValueError, TypeError, KeyError) as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify({"saved": saved, "errors": errors, "batch": saved[0]["batch"]})

    @app.route("/api/annotate/tracking_boxes", methods=["GET"])
    def annotate_tracking_boxes():
        """?first=&last=&after=[&experiment=]: idtrackerai's boxes of those frames as the "idtrackerai boxes" button
        gives them (tracking_boxes; the saved frames after `after` give no labels), nothing written: {"experiment",
        "frames": {n: boxes}, "errors": {n: why}, "next": the first frame not done yet (ask again from it) or null},
        as many as TRACKING_BOXES_S allow. 409 another experiment loaded, 400 bad range / minimal bundle."""
        state, error = state_or_error()
        if error:
            return error
        if request.args.get("experiment") and to_flat(request.args["experiment"]) != to_flat(state["experiment"]):
            return jsonify({"error": "another experiment is loaded"}), 409
        if bundle_info(state["basedir"]) is not None:
            return jsonify({"error": BUNDLE_ERROR}), 400
        try:
            first, last = int(request.args["first"]), int(request.args["last"])
            after = int(request.args["after"]) if request.args.get("after") not in (None, "") else None
        except (KeyError, ValueError):
            return jsonify({"error": "first, last (and after): frame numbers"}), 400
        if first > last or last - first >= MAX_SCENE_LENGTH or (after is not None and after >= first):
            return jsonify({"error": f"frames {first}-{last}: a range of at most {MAX_SCENE_LENGTH} frames after `after`"}), 400
        out, errors, nxt = tracking_boxes(state, first, last, after, TRACKING_BOXES_S)
        return jsonify({"experiment": state["experiment"], "frames": {str(k): v for k, v in out.items()},
                        "errors": {str(k): v for k, v in errors.items()}, "next": nxt})

    @app.route("/api/annotate/tracking_boxes/<int:batch>/undo", methods=["POST"])
    def annotate_tracking_undo(batch):
        """{"experiment"}: the frames of that "idtrackerai boxes" batch still as it wrote them go back to what they
        were (undo_tracking); 404 no such batch, 409 undone already / another experiment loaded"""
        state, error = state_or_error()
        if error:
            return error
        body = request.get_json(silent=True) or {}
        if to_flat(body.get("experiment") or "") != to_flat(state["experiment"]):
            return jsonify({"error": "another experiment is loaded"}), 409
        try:
            return jsonify(undo_tracking(state, batch))
        except LookupError as exc:
            return jsonify({"error": str(exc)}), 404
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 409

    @app.route("/api/annotate/relabel_fragments", methods=["POST"])
    def annotate_relabel_fragments():
        """{"experiment", "frame_number", "mapping": {segment key: local identity}, "tags": [fragments]}: the labels a
        person gave those fragment stretches ("<fragment>" or "<fragment>@<frame>", split by NEW-FRAGMENT tags; `tags`:
        the fragments this frame's tags split) in that frame, written into every saved frame of its chunk holding them
        (swapping as in the app). `conflicts`: stretches a swap would have given several labels in the chunk, left without
        label there instead (relabel_chunk)."""
        state, error = state_or_error()
        if error:
            return error
        body = request.get_json(silent=True) or {}
        if body.get("experiment") and to_flat(body["experiment"]) != to_flat(state["experiment"]):
            return jsonify({"error": "another experiment is loaded"}), 409
        try:
            frame_number = int(body["frame_number"])
            mapping = {}
            for f, label in (body.get("mapping") or {}).items():
                frag, _, start = str(f).partition("@")
                mapping[f"{int(frag)}@{int(start)}" if start else str(int(frag))] = str(label)
            tags = [int(f) for f in body.get("tags") or []]
        except (KeyError, TypeError, ValueError):
            return jsonify({"error": "frame_number and mapping {fragment: local identity} needed"}), 400
        valid = {str(i) for i in range(1, state["n_animals"] + 1)}
        if not mapping or any(label not in valid for label in mapping.values()):
            return jsonify({"error": f"local identities are 1..{state['n_animals']}"}), 400
        chunk = frame_number // state["chunksize"]
        with _lock:
            con = _connect(state["basedir"], create=True)
            with con:
                conflicts = []
                changed = relabel_chunk(con, state["dbfile"], chunk, state["chunksize"], mapping, frame_number,
                                        f"{_author()} (fragments of frame {frame_number})", skip_tags=tags, conflicts=conflicts)
            con.close()
        # the other half of the exchange (the frame itself may not be saved yet: its save runs it again)
        swap_batch, swap_n = None, 0
        try:
            swap_batch, swap_n = swaps_of_chunk(state, chunk, _author())
        except Exception as exc:
            logger.warning("Swap completion of chunk %s failed: %s", chunk, exc)
        return jsonify({"chunk": chunk, "mapping": mapping, "changed": changed, "conflicts": conflicts,
                        "swap_batch": swap_batch, "swaps": swap_n})

    @app.route("/api/annotate/frame/<int:frame_number>", methods=["DELETE"])
    def annotate_delete(frame_number):
        state, error = state_or_error()
        if error:
            return error
        author, now = _author(), time.time()
        with _lock:
            con = _connect(state["basedir"])
            if con is not None:
                with con:
                    con.execute("DELETE FROM boxes WHERE frame_number = ?", (frame_number,))
                    con.execute("DELETE FROM frames WHERE frame_number = ?", (frame_number,))
                    con.execute("INSERT INTO log VALUES (?, ?, ?, ?)", (now, author, frame_number, "null"))
                con.close()
        schedule_swaps(state, {frame_number // state["chunksize"]}, author)
        return jsonify({"frame_number": frame_number, "saved": False})

    @app.route("/api/annotate/solve", methods=["GET"])
    def annotate_solve_info():
        """The fragment solver of the loaded experiment: `available` (ANNOTATE_FRAGMENT_SOLVER), `setting`, the last
        run (`t`, `batch`, chunks solved, counts per kind), the running `job`"""
        state, error = state_or_error()
        if error:
            return error
        cache = fragment_solver.read_cache(state["dbfile"])
        counts = {}
        for v in (cache.get("chunks") or {}).values():
            for k, n in (v.get("counts") or {}).items():
                counts[k] = counts.get(k, 0) + n
        return jsonify({"available": FRAGMENT_SOLVER and state["n_animals"] > 1, "setting": fragment_solver.SETTING,
                        "last": {"t": cache.get("t"), "batch": cache.get("batch"), "chunks": len(cache.get("chunks") or {}),
                                 "counts": counts} if cache.get("t") else None,
                        "job": _running_job(_solving.get(to_flat(state["experiment"])))})

    @app.route("/api/annotate/solve", methods=["POST"])
    def annotate_solve():
        """{"experiment", "start_zt", "end_zt"}: job (202) running the fragment solver on the chunks of the scenes (in
        the ZT range): one undoable `solver` batch of fragment labels; result {batch, labels, chunks, counts, asks}.
        409 while one runs / another experiment loaded, 400 one fly / a bundle / off (ANNOTATE_FRAGMENT_SOLVER=0)"""
        state, error = state_or_error()
        if error:
            return error
        body = request.get_json(silent=True) or {}
        if to_flat(body.get("experiment") or "") != to_flat(state["experiment"]):
            return jsonify({"error": "another experiment is loaded"}), 409
        if not FRAGMENT_SOLVER:
            return jsonify({"error": "the fragment solver is off on this server (ANNOTATE_FRAGMENT_SOLVER=0)"}), 400
        if bundle_info(state["basedir"]) is not None:
            return jsonify({"error": BUNDLE_ERROR}), 400
        if state["n_animals"] < 2:
            return jsonify({"error": "one fly: nothing to solve"}), 400
        try:
            start_zt, end_zt = _zt_args(body)
            chunks = solver_chunks(state, start_zt, end_zt)
        except (TypeError, ValueError) as exc:
            return jsonify({"error": f"bad ZT range: {exc}"}), 400
        if not chunks:
            return jsonify({"error": "no scenes in that range"}), 400
        author = _author()
        flat = to_flat(state["experiment"])
        with _lock:
            running = _jobs.get(str(_solving.get(flat)))
            if running is not None and running.status == "running":
                return jsonify({"error": "the fragment solver is running", "job": running.to_dict()}), 409

            def work(job):
                job.update(0, status="running")
                job.result = solve_chunks(state, chunks, author, progress=lambda f: job.update(0, progress=min(0.99, f)))
                job.update(0, status="done", progress=1.0)

            job = start_job(f"Fragment solver on {len(chunks)} chunks of {flat}", ["chunks"], work)
            _solving[flat] = job.id
        return jsonify({"job": job.to_dict()}), 202

    @app.route("/api/annotate/decisions", methods=["GET"])
    def annotate_decisions():
        """The Decisions queue: the fragments the solver could not decide (idtrackerai disagreeing with the motion, or
        no clear fly) and nobody labelled since: `asks` [{chunk, fragment, first, last, n, lid, kind, guess, margin,
        candidates [{label, px, frame, x, y}], x, y}], `skipped` (n), `solved` (the last run's time, null = never)"""
        state, error = state_or_error()
        if error:
            return error
        asks, cache = decisions_queue(state)
        return jsonify({"asks": asks, "skipped": len(cache.get("skipped") or {}), "solved": cache.get("t"),
                        "labels": [str(i) for i in range(1, state["n_animals"] + 1)]})

    @app.route("/api/annotate/decisions", methods=["POST"])
    def annotate_decision():
        """{"experiment", "chunk", "fragment", "label"} -> the fragment's label as a decision (priority above the solver
        and swap completion, below boxes people saved), the chunk solved again; {"skip": true} / {"skip": false} puts
        it aside / back. 404 no such fragment, 400 bad label"""
        state, error = state_or_error()
        if error:
            return error
        body = request.get_json(silent=True) or {}
        if to_flat(body.get("experiment") or "") != to_flat(state["experiment"]):
            return jsonify({"error": "another experiment is loaded"}), 409
        try:
            chunk, fragment = int(body["chunk"]), int(body["fragment"])
        except (KeyError, TypeError, ValueError):
            return jsonify({"error": "chunk and fragment"}), 400
        author = _author()
        if "skip" in body:
            skip_decision(state, chunk, fragment, author, bool(body["skip"]))
            return jsonify({"skipped": bool(body["skip"])})
        label = str(body.get("label") or "")
        if not label.isdigit() or not 1 <= int(label) <= state["n_animals"]:
            return jsonify({"error": f"label is 1..{state['n_animals']}"}), 400
        try:
            return jsonify(answer_decision(state, chunk, fragment, label, author))
        except KeyError:
            return jsonify({"error": f"no fragment {fragment} in chunk {chunk}"}), 404

    @app.route("/api/annotate/fragment_batches", methods=["GET"])
    def annotate_fragment_batches():
        """Batches of fragment labels (fragment_labels.py), newest first: id, t, author, kind (solver / swap /
        decision), note, params, n, undone, chunks, status (in_force / resolved / undone), in_force (rows still in
        force), why (what resolved the others). ?kind= one kind; ?limit= (20)"""
        state, error = state_or_error()
        if error:
            return error
        kinds = [request.args["kind"]] if request.args.get("kind") else None
        return jsonify({"batches": fragment_batches_info(state, int(request.args.get("limit", 20)), kinds)})

    @app.route("/api/annotate/fragment_batches/<int:batch>/undo", methods=["POST"])
    def annotate_fragment_batch_undo(batch):
        """{"experiment"}: the batch's fragment labels stop counting (404 no batch, 409 undone already)"""
        state, error = state_or_error()
        if error:
            return error
        body = request.get_json(silent=True) or {}
        if body.get("experiment") and to_flat(body["experiment"]) != to_flat(state["experiment"]):
            return jsonify({"error": "another experiment is loaded"}), 409
        with _lock:
            con = _connect(state["basedir"], create=True)
            try:
                with con:
                    done = fragment_labels.undo_batch(con, batch)
            except KeyError:
                return jsonify({"error": f"no batch {batch}"}), 404
            except ValueError as exc:
                return jsonify({"error": str(exc)}), 409
            finally:
                con.close()
        return jsonify(done)

    @app.route("/api/annotate/accept_easy", methods=["POST"])
    def annotate_accept_easy():
        """{"experiment", "scenes": [{start, length, score?}], "continuity": 1 | 2, "split": bool, "method": "rules" |
        "learned"}: job (202) saving the proposals of those scenes' frames nobody saved (accept_scenes), as the person, with
        the log marked "accepted easy scene, ..., batch N"; 409 while one runs or when another experiment is
        loaded. The job's result: batch, frames, scenes, skipped {frame: why}, stopped."""
        state, error = state_or_error()
        if error:
            return error
        body = request.get_json(silent=True) or {}
        if to_flat(body.get("experiment") or "") != to_flat(state["experiment"]):
            return jsonify({"error": "another experiment is loaded"}), 409
        if bundle_info(state["basedir"]) is not None:
            return jsonify({"error": BUNDLE_ERROR}), 400
        try:
            scenes = [{"start": int(sc["start"]), "length": int(sc["length"]),
                       **({"score": float(sc["score"])} if sc.get("score") is not None else {})}
                      for sc in body.get("scenes") or []]
        except (KeyError, TypeError, ValueError):
            return jsonify({"error": "scenes: [{start, length, score?}]"}), 400
        if not scenes or any(sc["length"] <= 0 or sc["length"] > MAX_SCENE_LENGTH for sc in scenes):
            return jsonify({"error": "no scenes, or a scene of a bad length"}), 400
        version = continuity_version(body.get("continuity"))
        split = split_choice(body.get("split"), version)
        method = easy_method(body.get("method"))
        author = _author()      # the job's thread has no request (session)
        flat = to_flat(state["experiment"])
        with _lock:
            running = _jobs.get(str(_accepting.get(flat)))
            if running is not None and running.status == "running":
                return jsonify({"error": "easy scenes are being accepted", "job": running.to_dict()}), 409
            stop = threading.Event()
            _accept_stop[flat] = stop

            def work(job):
                job.update(0, status="running")
                result = accept_scenes(state, scenes, version, method, author, get_state=get_state, stop=stop,
                                       progress=lambda f: job.update(0, progress=min(0.99, f)), split=split)
                job.result = result
                job.update(0, status="cancelled" if result["stopped"] else "done", progress=1.0)

            frames = sum(sc["length"] for sc in scenes)
            job = start_job(f"Accept {len(scenes)} easy scenes ({frames} frames) of {flat}", ["frames"], work)
            _accepting[flat] = job.id
        return jsonify({"job": job.to_dict()}), 202

    @app.route("/api/annotate/accept_easy/stop", methods=["POST"])
    def annotate_accept_stop():
        state, error = state_or_error()
        if error:
            return error
        flat = to_flat(state["experiment"])
        running = _jobs.get(str(_accepting.get(flat)))
        if running is None or running.status != "running":
            return jsonify({"error": "no easy scenes being accepted"}), 409
        _accept_stop[flat].set()
        return jsonify({"job": running.to_dict()})

    @app.route("/api/annotate/accept_easy/<int:batch>/undo", methods=["POST"])
    def annotate_accept_undo(batch):
        """{"experiment"}: unsave the frames of that batch still as accepted (undo_accept); 409 while accepting"""
        state, error = state_or_error()
        if error:
            return error
        body = request.get_json(silent=True) or {}
        if to_flat(body.get("experiment") or "") != to_flat(state["experiment"]):
            return jsonify({"error": "another experiment is loaded"}), 409
        running = _jobs.get(str(_accepting.get(to_flat(state["experiment"]))))
        if running is not None and running.status == "running":
            return jsonify({"error": "easy scenes are being accepted: stop it first"}), 409
        try:
            return jsonify(undo_accept(state, batch))
        except LookupError as exc:
            return jsonify({"error": str(exc)}), 404

    @app.route("/api/annotate/propose", methods=["POST"])
    def annotate_propose():
        state, error = state_or_error()
        if error:
            return error
        if bundle_info(state["basedir"]) is not None:
            return jsonify({"error": BUNDLE_ERROR}), 400
        experiment = state["experiment"]
        running = _jobs.get(str(_proposing.get(experiment)))
        if running is not None and running.status == "running":
            return jsonify({"error": "proposals of this experiment are being made", "job": running.to_dict()}), 409
        if not os.path.exists(YOLOV7_CVAT):
            return jsonify({"error": f"{YOLOV7_CVAT} not found (YOLOV7_CVAT)"}), 500
        if not os.path.exists(os.path.join(_validation_folder(state["basedir"]), "scene_qc.csv")):
            return jsonify({"error": "no flyhostel/validation/scene_qc.csv: run make-identogram and auto-annotate-qc first"}), 400
        command = [YOLOV7_CVAT, "propose", "--experiment", to_flat(experiment),
                   "--videos", os.environ["FLYHOSTEL_VIDEOS"],
                   "--db", os.path.join(_validation_folder(state["basedir"]), DB_NAME)]

        def work(job):
            job.update(0, status="running")
            lines = []
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in process.stdout:
                if line.startswith("@@PROGRESS"):
                    job.update(0, progress=min(0.99, float(line.split()[1])))
                    continue
                lines.append(line.rstrip("\n"))
                del lines[:-200]
            code = process.wait()
            summary = next((json.loads(l) for l in reversed(lines) if l.startswith("{")), None)
            job.result = {"command": " ".join(command), "exit_code": code, "tail": lines[-40:], "summary": summary}
            if code != 0:
                job.update(0, status="failed", error=f"exit code {code}")
                raise RuntimeError(f"yolov7-cvat propose ended with exit code {code}")
            job.update(0, status="done", progress=1.0)

        job = start_job(f"YOLO + identity proposals of {to_flat(experiment)}", [to_flat(experiment)], work)
        _proposing[experiment] = job.id
        return jsonify(job.to_dict()), 202

    @app.route("/api/annotate/prepare", methods=["POST"])
    def annotate_prepare():
        """Job making flyhostel/validation/scene_qc.csv: make-identogram then auto-annotate-qc, the first steps of
        vsc-scripts/manual/validation/main.sh (one job item each). An existing scene_qc.csv needs {"force": true}.
        Of the experiment loaded in the view (`experiment` naming another one: 409), or with {"from_list": true} of
        `experiment`, any one of index.txt, loaded or not (the Prepare scenes card)."""
        body = request.get_json(silent=True) or {}
        if body.get("from_list"):
            state = listed_state(os.environ["FLYHOSTEL_VIDEOS"], str(body.get("experiment") or ""))
            if state is None:
                return jsonify({"error": f"{body.get('experiment')} is not in index.txt"}), 404
            if (state["n_animals"] or 0) < 2:
                return jsonify({"error": "one animal: no scenes to prepare"}), 400
        else:
            state, error = state_or_error()
            if error:
                return error
            other = _other_experiment(state, body)
            if other:
                return other
        if bundle_info(state["basedir"]) is not None:
            return jsonify({"error": BUNDLE_ERROR}), 400
        experiment = state["experiment"]
        running = _jobs.get(str(_preparing.get(experiment)))
        if running is not None and running.status == "running":
            return jsonify({"error": "the scenes of this experiment are being prepared", "job": running.to_dict()}), 409
        executables = [env_executable(VALIDATION_ENV, name) for name in ("make-identogram", "auto-annotate-qc")]
        missing = [e for e in executables if not os.path.exists(e)]
        if missing:
            return jsonify({"error": f"{missing[0]} not found (FLYHOSTEL_VALIDATION_ENV)"}), 500
        folder = _validation_folder(state["basedir"])
        if scenes_prepared(state["basedir"]) and not body.get("force"):
            return jsonify({"error": "scene_qc.csv exists already (force to make it again)"}), 409
        flat = to_flat(experiment)
        # make-identogram's video step is joblib with n_jobs=-2 by default (63 workers here): 2026-12-01 they took
        # FlyHostel3_18X past 64 GB and were OOM-killed; capped as auto-annotate-qc
        commands = [
            [executables[0], "--experiment", flat, "--folder", folder, "--time-window-length", str(TIME_WINDOW_LENGTH), "--cache",
             "--n-jobs", str(PREPARE_JOBS)],
            [executables[1], "--experiment", flat, "--folder", folder, "--n-jobs", str(PREPARE_JOBS)],
        ]

        def work(job):
            # one slot of PREPARE_MAX_RUNNING: other experiments' runs beyond it wait here
            if not _prepare_slots.acquire(blocking=False):
                job.update(0, status="running", stage=f"waiting: {PREPARE_MAX_RUNNING} other experiments are "
                                                        f"preparing their scenes (PREPARE_MAX_RUNNING)")
                _prepare_slots.acquire()
                job.update(0, stage=None, stage_since=None)
            try:
                prepare_steps(job)
            finally:
                _prepare_slots.release()

        def prepare_steps(job):
            # every file is written in this experiment's validation folder (cwd, --folder): runs of other experiments
            # at the same time share nothing.
            # make-identogram writes logs/<scene>_<frame>_status.txt relative to its working directory (main.sh runs
            # in vsc-scripts/manual/validation, which has one): here the validation folder
            os.makedirs(os.path.join(folder, "logs"), exist_ok=True)
            with open(os.path.join(folder, "validation_version.txt"), "w") as handle:
                handle.write(PREPARE_VERSION + "\n")
            env = dict(os.environ, PATH=env_path(VALIDATION_ENV))
            if not PREPARE_VIDEOS and _supports_option(executables[0], "--no-videos"):
                commands[0].append("--no-videos")
            tails = []
            # make-identogram --cache reads <flat>_tracking_data.feather whenever it exists, whatever the database: an
            # export older than the database (tracked again since) would give the scenes of the old tracking
            stale = []
            for feather in glob.glob(os.path.join(folder, "*_tracking_data.feather")):
                if os.path.getmtime(feather) < os.path.getmtime(state["dbfile"]):
                    os.remove(feather)
                    stale.append(os.path.basename(feather))
            if stale:
                tails.append({"command": "removed tracking exports older than the database: " + ", ".join(stale),
                              "exit_code": 0, "tail": []})
            for i, command in enumerate(commands):
                job.update(i, status="running")
                lines = []
                process = subprocess.Popen(command, cwd=folder, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                           text=True, bufsize=1)
                for line in process.stdout:
                    lines.append(line.rstrip("\n"))
                    del lines[:-200]
                    job.follow_line(i, line)
                code = process.wait()
                tails.append({"command": " ".join(command), "exit_code": code, "tail": lines[-40:]})
                job.result = {"steps": tails}
                if code != 0:
                    job.update(i, status="failed", error=f"exit code {code}")
                    for j in range(i + 1, len(commands)):
                        job.update(j, status="skipped", error="previous step failed")
                    raise RuntimeError(f"{os.path.basename(command[0])} ended with exit code {code}")
                job.update(i, status="done", progress=1.0)
            scenes, _ = read_scenes(state["basedir"], experiment, state["n_animals"])
            job.result["scenes"] = len(scenes)

        with _prepare_lock:     # two presses at once for the same experiment: one job
            running = _jobs.get(str(_preparing.get(experiment)))
            if running is not None and running.status == "running":
                return jsonify({"error": "the scenes of this experiment are being prepared", "job": running.to_dict()}), 409
            job = start_job(f"Prepare the scenes of {flat}", ["make-identogram", "auto-annotate-qc"], work)
            _preparing[experiment] = job.id
        return jsonify(job.to_dict()), 202

    @app.route("/api/annotate/integrate", methods=["POST"])
    def annotate_integrate():
        state, error = state_or_error()
        if error:
            return error
        if bundle_info(state["basedir"]) is not None:
            return jsonify({"error": BUNDLE_ERROR}), 400
        body = request.get_json(silent=True) or {}
        other = _other_experiment(state, body)
        if other:
            return other
        mode = body.get("mode", "integrate")
        if mode not in ("integrate", "save"):
            return jsonify({"error": "mode is integrate or save"}), 400
        experiment = state["experiment"]
        running = _jobs.get(str(_integrating.get(experiment)))
        if running is not None and running.status == "running":
            return jsonify({"error": "an integration of this experiment is running", "job": running.to_dict()}), 409
        executable = env_executable(VALIDATION_ENV, "integrate-human-annotations" if mode == "integrate" else "save-human-annotations")
        if not os.path.exists(executable):
            return jsonify({"error": f"{executable} not found (FLYHOSTEL_VALIDATION_ENV)"}), 500
        folder = _validation_folder(state["basedir"])
        command = [executable, "--experiment", to_flat(experiment), "--folder", folder]
        if mode == "integrate":
            command += ["--source", "validator"]
        if mode == "save" and body.get("allow_fragment_identity_conflicts"):
            command += ["--allow-fragment-identity-conflicts"]
        range_args = []
        for key, flag in (("start_zt", "--start-zt"), ("end_zt", "--end-zt")):
            if body.get(key) not in (None, ""):
                range_args += [flag, str(float(body[key]))]
        if range_args:
            command += range_args
        elif mode == "save" or body.get("range") == "annotated":
            # save: the range of the integrated feathers
            command += ["--frames-from-annotation"]
        else:
            first, last = tracked_frame_range(state["dbfile"])
            if first is None:
                return jsonify({"error": "nothing tracked in ROI_0"}), 400
            chunksize = state["chunksize"]
            command += ["--fn-interval", str(first // chunksize * chunksize), str((last // chunksize + 1) * chunksize)]
        if mode == "save" and not os.path.exists(os.path.join(folder, "IDENTITY_VAL.feather")):
            return jsonify({"error": "integrate first: no IDENTITY_VAL.feather in the validation folder"}), 400
        if mode == "save" and not body.get("allow_drop"):
            # frames of the validated tables now that this write would not write again: asked first (409 "drop")
            try:
                plan = save_plan(state, *_zt_args(body))
            except Exception as error:      # cannot tell: the client asked already with what it knew
                logger.warning("Write validated tables of %s: what it would drop is not known: %s", experiment, error)
                plan = None
            if plan is not None and plan["lost"]:
                return jsonify({"error": f"this write would drop {plan['lost']['frames']} frames "
                                         f"({plan['lost']['rows']} rows) of the validated tables",
                                "drop": plan}), 409

        # the report prints links to the frames still with problems (links.annotate_url), with the address of this browser
        public_url = request.host_url.rstrip("/")
        who = _author()

        def work(job):
            job.update(0, status="running")
            env = dict(os.environ, PATH=env_path(VALIDATION_ENV),
                       VALIDATOR_PUBLIC_URL=public_url)
            lines = []
            # own session: Stop kills its worker processes too
            process = subprocess.Popen(command, cwd=folder, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, bufsize=1, **new_session())
            _integration_procs[experiment] = process
            for line in process.stdout:
                lines.append(line.rstrip("\n"))
                del lines[:-200]
                # tqdm bars and flyhostel's @@STAGE markers: the step running after the last bar (writing the
                # tables, the report) is named instead of the bar sitting at 99 %
                job.follow_line(0, line)
            code = process.wait()
            _integration_procs.pop(experiment, None)
            stopped = job.id in _stopped
            refused = mode == "save" and code == SAVE_REFUSED and not stopped
            job.result = {"mode": mode, "command": " ".join(command), "exit_code": code, "tail": lines[-60:],
                          "stopped": stopped, "refused": refused, "checks": read_checks(state["basedir"])}
            if stopped:
                job.update(0, status="failed", error="stopped")
                raise RuntimeError("stopped by " + who)
            if refused:
                job.update(0, status="failed", error="refused: a fragment carries more than one identity")
                raise RuntimeError("nothing written: a fragment carries more than one identity (see the checks)")
            if code != 0:
                job.update(0, status="failed", error=f"exit code {code}")
                raise RuntimeError(f"{os.path.basename(executable)} ended with exit code {code}")
            if mode == "save" and int(state["n_animals"]) > 1:
                # the new validated tables: search them for lasting identity swaps (a job of its own, read only)
                try:
                    from idtrackerai_validator_server import lasting_swaps
                    search, _ = lasting_swaps.start_search(state, "after Write validated tables")
                    job.result["lasting_swaps_job"] = search.to_dict()
                except Exception as error:          # the tables are written: a search that cannot start is no failure
                    logger.exception("The search for lasting swaps of %s could not start", experiment)
                    job.result["lasting_swaps_error"] = str(error)
            job.update(0, status="done", progress=1.0)

        title = ("Integrate the boxes of " if mode == "integrate" else "Write the validated tables of ") + to_flat(experiment)
        job = start_job(title, [to_flat(experiment)], work)
        _integrating[experiment] = job.id
        return jsonify(job.to_dict()), 202

    @app.route("/api/annotate/save_plan", methods=["GET"])
    def annotate_save_plan():
        """?start_zt=&end_zt= (as the integrate POST): what Write validated tables would write and drop (save_plan)"""
        state, error = state_or_error()
        if error:
            return error
        try:
            zt = _zt_args(request.args)
        except ValueError:
            return jsonify({"error": "start_zt and end_zt are hours"}), 400
        try:
            plan = save_plan(state, *zt)
        except FileNotFoundError as error:
            return jsonify({"error": str(error)}), 400
        except Exception as error:
            logger.exception("save plan of %s", state["experiment"])
            return jsonify({"error": f"cannot read the tables: {error}"}), 500
        return jsonify(dict(plan, experiment=to_flat(state["experiment"])))

    @app.route("/api/annotate/integrate/stop", methods=["POST"])
    def annotate_integrate_stop():
        """Kill the running integrate / save of the loaded experiment (its whole process group); {"experiment"}:
        409 when another one is loaded in this view. Integrations of other experiments are never touched."""
        state, error = state_or_error()
        if error:
            return error
        other = _other_experiment(state, request.get_json(silent=True))
        if other:
            return other
        experiment = state["experiment"]
        job = _jobs.get(str(_integrating.get(experiment)))
        process = _integration_procs.get(experiment)
        if job is None or job.status != "running" or process is None or process.poll() is not None:
            return jsonify({"error": "no integration of this experiment is running"}), 409
        _stopped.add(job.id)
        try:
            kill_tree(process.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass

        def kill_later():      # workers that ignore SIGTERM
            time.sleep(10)
            if process.poll() is None:
                try:
                    kill_tree(process.pid, SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
        threading.Thread(target=kill_later, daemon=True).start()
        logger.info("Integration job %s of %s stopped by %s", job.id, experiment, _author())
        return jsonify({"stopped": job.id})
