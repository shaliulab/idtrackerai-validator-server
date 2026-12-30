"""Continuity proposal of the Annotate tab: identities followed by position instead of idtrackerai's appearance.

Measured on FlyHostel4_12X_2026-11-15_17-00-00 (3552 frames saved by a person, ZT 11.9–12.4): idtrackerai's local
identities, even mapped per chunk to the person's labels, give 95.4 % of flies / 65.5 % of whole frames right; this
tracker started from the person's labels of a frame gives 98.7 % / 89.5 % (from idtrackerai's first frame: 96.4 % /
74.6 %). The errors left by idtrackerai were neighbouring flies (50–130 px apart) whose identities flip for a few
frames after one of them is not detected for 1–3 frames; two flies present in consecutive frames never swap places.
92 % of the flies a person had to add were within 150 px of a notch (LANDMARKS `notch`: the image is distorted there,
the fly is not segmented or not identified), where it stays: the person's box was a median 11 px from where the fly
was last tracked.

Rules, from an anchor frame to the frame asked, frame by frame in the anchor's chunk:
- anchor: the last frame saved by a person before the frame (its labels), or, if later, the last frame before the
  scenes holding the frame (scene_qc.csv's failures, overlapping / adjacent scenes merged) where idtrackerai
  identified exactly N flies with N distinct local identities, whichever is later; none in the chunk → no proposal.
- each detection (ROI_0 row) gets the fly whose last known position is nearest (one to one, `GATE_PX`).
- a fly not detected keeps its last position. At a notch (≤ `NOTCH_PX` from its centre) it is proposed there, a box
  of the frame's usual size (it sits there, not segmented); a detection near a notch nobody took goes to the fly lost
  at that notch nearest it.
- a detection nobody took elsewhere gets idtrackerai's local identity if that fly is not placed, else no label.
- a second detection on the spot of another one (twin_rows) is ignored: no fly gets it, so the fly missing meanwhile is
  treated as missing instead of taking it.
Boxes take `note` / `confidence` (medium = look at it: identity other than idtrackerai's, fly kept at a notch,
ambiguous match; low = no label) as the solver's, so the tab marks them; frame-level problems are `flags`.
"""
import ast
import bisect
import logging
import math
import os
import sqlite3
import threading
from collections import OrderedDict

import numpy as np
from scipy.optimize import linear_sum_assignment

from idtrackerai_validator_server import tracking_rows

logger = logging.getLogger(__name__)

GATE_PX = 60          # best on the 12X frames (30 px: 71 % of frames right, 60: 89.5 %, 100: 87 %)
NOTCH_PX = 150        # a fly within this of a notch centre is "at the notch"
AMBIGUOUS_PX = 15     # another fly's last position at most this much further than the chosen one: medium
STABLE_FRAMES = 10    # an idtrackerai anchor ends this many consecutive frames with every fly identified, none jumping
MAX_RUNS = 8          # runs kept in memory
TWIN_PX = 3           # two detections this close are one fly detected twice: YOLO's `fly` and `blurry` box of one fly
                      # (100,000 frames of each of 8 group experiments: 639 pairs under 2 px, 2 at 2-3, 10 at 3-8)

_lock = threading.Lock()
_runs = OrderedDict()   # (dbfile, anchor key) -> Run
_notches = {}           # dbfile -> [(cx, cy)]
_anchors = OrderedDict()   # (dbfile, mtime, chunk_start, chunksize, n_animals) -> stable_ends
MAX_ANCHOR_CHUNKS = 200
_anchor_lock = threading.Lock()


def notch_centres(dbfile):
    if dbfile not in _notches:
        out = []
        try:
            with sqlite3.connect(f"file:{dbfile}?mode=ro", uri=True) as con:
                for shape, spec in con.execute("SELECT shape, specification FROM LANDMARKS"):
                    if str(shape).lower() != "notch":
                        continue
                    pts = np.asarray(ast.literal_eval(spec), dtype=float)
                    out.append((float(pts[:, 0].mean()), float(pts[:, 1].mean())))
        except (sqlite3.Error, ValueError, SyntaxError) as error:
            logger.warning("No notches in %s: %s", dbfile, error)
        _notches[dbfile] = out
    return _notches[dbfile]


def _near_notch(notches, x, y):
    return any((x - cx) ** 2 + (y - cy) ** 2 <= NOTCH_PX ** 2 for cx, cy in notches)


def read_rows(dbfile, first, last, fragments=False):
    """{frame: [(x, y, local identity or 0)]} of ROI_0 + IDENTITY, in in_frame_index order (as _machine_rows);
    fragments: (x, y, local identity or 0, fragment or -1, area) instead. From tracking_rows.py's blocks (a whole chunk
    is read directly)."""
    found = tracking_rows.rows_between(dbfile, first, last)
    if fragments:
        return {fn: [(float(x), float(y), int(lid or 0), -1 if frag is None else int(frag), float(area or 0))
                     for _, x, y, frag, _, area, lid, _ in rows] for fn, rows in found.items()}
    return {fn: [(float(x), float(y), int(lid or 0)) for _, x, y, _, _, _, lid, _ in rows] for fn, rows in found.items()}


_merged = OrderedDict()    # id(scenes) -> (scenes, first frames, last frames of the merged scenes, starts of the scenes)


def _merged_scenes(scenes):
    """(first frames, last frames) of the scenes with overlapping / adjacent ones merged, sorted, and the set of the
    scenes' starts. Kept for the last lists asked (the server's is the same object until scene_qc.csv changes)."""
    with _anchor_lock:
        hit = _merged.get(id(scenes))
        if hit is not None and hit[0] is scenes and hit[4] == len(scenes):
            _merged.move_to_end(id(scenes))
            return hit[1:4]
    merged = _stretches(scenes)
    value = ([m[0] for m in merged], [m[1] for m in merged], frozenset(sc["start"] for sc in scenes))
    with _anchor_lock:
        _merged[id(scenes)] = (scenes, *value, len(scenes))
        while len(_merged) > 4:
            _merged.popitem(last=False)
    return value


def stretch_start(scenes, frame_number):
    """First frame of the scenes holding frame_number, overlapping / adjacent scenes merged (frame_number if none)."""
    firsts, lasts, _ = _merged_scenes(scenes)
    i = bisect.bisect_left(firsts, frame_number) - 1
    return firsts[i] if i >= 0 and frame_number <= lasts[i] + 1 else frame_number


def twin_rows(rows, held=()):
    """{index: index of the detection it repeats} of a frame's second detections: rows within TWIN_PX of another one.
    Kept is the one whose idtrackerai fragment is in held (those the flies had in the frame before), else the one with a
    local identity, else the older (lower) fragment, else the first. rows: (x, y, local identity[, fragment, ...])."""
    xs = sorted(r[0] for r in rows)
    if not any(b - a <= TWIN_PX for a, b in zip(xs, xs[1:])):      # nearly every frame
        return {}

    def rank(i):
        r = rows[i]
        fragment = r[3] if len(r) > 3 else None
        known = fragment is not None and fragment >= 0
        return (not (known and fragment in held), not r[2], fragment if known else math.inf, i)
    kept, out = [], {}
    for i in sorted(range(len(rows)), key=rank):
        near = next((j for j in kept if math.hypot(rows[i][0] - rows[j][0], rows[i][1] - rows[j][1]) <= TWIN_PX), None)
        if near is None:
            kept.append(i)
        else:
            out[i] = near
    return out


def without_twins(rows):
    """rows without second detections (twin_rows)"""
    twins = twin_rows(rows)
    return [r for i, r in enumerate(rows) if i not in twins] if twins else rows


def _stable_step(r, run, before, n_animals):
    """(number of stable frames up to this one, its {local identity: position} or None) from those of the frame before;
    r: the frame's rows or None. A frame with a second detection of a fly (twin_rows) is not stable: with N rows one of
    the N flies is missing in it, whatever the identities say."""
    pos = {q[2]: (q[0], q[1]) for q in r} if r and len(r) == n_animals else None
    if pos is not None and (0 in pos or len(pos) != n_animals or twin_rows(r)):
        pos = None
    if pos is None:
        run = 0
    elif run and all(math.hypot(x - before[lid][0], y - before[lid][1]) < GATE_PX for lid, (x, y) in pos.items()):
        run += 1
    else:
        run = 1
    return run, pos


def stable_ends(dbfile, chunk_start, chunksize, n_animals, chunk_rows=None):
    """Sorted frames of the chunk ending STABLE_FRAMES consecutive frames whose rows are exactly n_animals distinct
    non-zero local identities, each within GATE_PX of where it was the frame before: the possible idtrackerai anchors.
    One read of the chunk (~0.3 s), cached per database mtime; chunk_rows: read_rows of the chunk if at hand (the jobs
    going through whole chunks; a frame's proposal looks back block by block: last_stable_end)."""
    try:
        mtime = os.path.getmtime(dbfile)
    except OSError:
        mtime = None
    key = (dbfile, mtime, chunk_start, chunksize, n_animals)
    with _anchor_lock:
        hit = _anchors.get(key)
        if hit is not None:
            _anchors.move_to_end(key)
            return hit
    rows = chunk_rows if chunk_rows is not None else read_rows(dbfile, chunk_start, chunk_start + chunksize - 1)
    ends, run, before = [], 0, None
    for fn in range(chunk_start, chunk_start + chunksize):
        run, before = _stable_step(rows.get(fn), run, before, n_animals)
        if run >= STABLE_FRAMES:
            ends.append(fn)
    with _anchor_lock:
        _anchors[key] = ends
        while len(_anchors) > MAX_ANCHOR_CHUNKS:
            _anchors.popitem(last=False)
    return ends


ANCHOR_BLOCK = 200


def _stable_in(dbfile, first, last, chunk_start, n_animals):
    """The stable ends (as stable_ends) of the frames [first, last] of the chunk starting at chunk_start: each is told
    by its own rows and those of the STABLE_FRAMES - 1 frames before it. Cached until the database changes."""
    key = (dbfile, tracking_rows.stamp(dbfile), first, last, chunk_start, n_animals)
    with _anchor_lock:
        hit = _anchors.get(key)
        if hit is not None:
            _anchors.move_to_end(key)
            return hit
    begin = max(chunk_start, first - STABLE_FRAMES + 1)
    rows = read_rows(dbfile, begin, last)
    ends, run, before = [], 0, None
    for fn in range(begin, last + 1):
        run, before = _stable_step(rows.get(fn), run, before, n_animals)
        if run >= STABLE_FRAMES and fn >= first:
            ends.append(fn)
    with _anchor_lock:
        _anchors[key] = ends
        while len(_anchors) > MAX_ANCHOR_CHUNKS * 10:
            _anchors.popitem(last=False)
    return ends


def last_stable_end(dbfile, before, chunk_start, n_animals):
    """The last of the chunk's stable_ends before a frame, or None: looked for from there back, a block at a time"""
    k = (before - 1) // ANCHOR_BLOCK
    while before > chunk_start and (k + 1) * ANCHOR_BLOCK > chunk_start:
        first, last = max(chunk_start, k * ANCHOR_BLOCK), (k + 1) * ANCHOR_BLOCK - 1
        ends = _stable_in(dbfile, first, last, chunk_start, n_animals)
        i = bisect.bisect_left(ends, before) - 1
        if i >= 0:
            return ends[i]
        k -= 1
    return None


def machine_anchor(dbfile, before, chunk_start, chunksize, n_animals, chunk_rows=None):
    """(frame, rows) of the last frame in [chunk_start, before) ending STABLE_FRAMES consecutive frames with every
    fly identified and none jumping (stable_ends), or (None, None)."""
    if chunk_rows is not None:
        ends = stable_ends(dbfile, chunk_start, chunksize, n_animals, chunk_rows)
        i = bisect.bisect_left(ends, before) - 1
        fn = ends[i] if i >= 0 else None
    else:
        fn = last_stable_end(dbfile, min(before, chunk_start + chunksize), chunk_start, n_animals)
    if fn is None:
        return None, None
    rows = chunk_rows.get(fn) if chunk_rows is not None else read_rows(dbfile, fn, fn).get(fn)
    return fn, rows


LINK_MARGIN = 0.5     # a box's fragment link holds while the detection is inside the box grown by this share of its size


def linked_rows(boxes, rows):
    """{box index: row index} of the boxes saying which idtrackerai fragment they are ("fragment": the detection's half
    of a merged blob split in two, which may not hold the blob's centroid): the row with that fragment, when it is inside
    the box grown by LINK_MARGIN on each side (a box copied or moved elsewhere is linked to nothing). One row per box,
    the nearest first. rows: (x, y, _, fragment, ...)."""
    pairs = []
    for i, b in enumerate(boxes):
        if b.get("fragment") is None:
            continue
        mx, my = LINK_MARGIN * (b["x1"] - b["x0"]), LINK_MARGIN * (b["y1"] - b["y0"])
        for j, r in enumerate(rows):
            if len(r) > 3 and r[3] == b["fragment"] and b["x0"] - mx <= r[0] <= b["x1"] + mx \
                    and b["y0"] - my <= r[1] <= b["y1"] + my:
                pairs.append(((r[0] - (b["x0"] + b["x1"]) / 2) ** 2 + (r[1] - (b["y0"] + b["y1"]) / 2) ** 2, i, j))
    out, used = {}, set()
    for _, i, j in sorted(pairs):
        if i not in out and j not in used:
            out[i] = j
            used.add(j)
    return out


def _box_positions(boxes, rows):
    """{label: (x, y, detected)} of a saved frame: the row inside each labelled box nearest its centre (the linked row
    of a box with a fragment, when rows have fragments), else the box centre (a fly the person drew where nothing was
    detected)."""
    row_of = linked_rows(boxes, rows)
    out, used = {}, set(row_of.values())
    pairs = []
    for i, b in enumerate(boxes):
        if not str(b["label"]).isdigit() or i in row_of:
            continue
        cx, cy = (b["x0"] + b["x1"]) / 2, (b["y0"] + b["y1"]) / 2
        for j, r in enumerate(rows):
            x, y = r[0], r[1]
            if b["x0"] <= x <= b["x1"] and b["y0"] <= y <= b["y1"]:
                pairs.append(((x - cx) ** 2 + (y - cy) ** 2, i, j))
    pairs.sort()
    for _, i, j in pairs:
        if i not in row_of and j not in used:
            row_of[i] = j
            used.add(j)
    for i, b in enumerate(boxes):
        if not str(b["label"]).isdigit():
            continue
        if i in row_of:
            x, y = rows[row_of[i]][:2]
            out[int(b["label"])] = (x, y, True)
        else:
            out[int(b["label"])] = ((b["x0"] + b["x1"]) / 2, (b["y0"] + b["y1"]) / 2, False)
    return out


def _box_fragments(boxes, rows):
    """{label: fragment} of a saved frame's labelled boxes holding a row, or linked to one (rows with fragments,
    read_rows)"""
    linked = linked_rows(boxes, rows)
    out = {int(boxes[i]["label"]): rows[j][3] for i, j in linked.items() if str(boxes[i]["label"]).isdigit()}
    used, pairs = set(linked.values()), []
    for i, b in enumerate(boxes):
        if not str(b["label"]).isdigit() or i in linked:
            continue
        cx, cy = (b["x0"] + b["x1"]) / 2, (b["y0"] + b["y1"]) / 2
        for j, r in enumerate(rows):
            if b["x0"] <= r[0] <= b["x1"] and b["y0"] <= r[1] <= b["y1"]:
                pairs.append(((r[0] - cx) ** 2 + (r[1] - cy) ** 2, i, j))
    pairs.sort()
    done = set()
    for _, i, j in pairs:
        if i not in done and j not in used:
            done.add(i)
            used.add(j)
            out[int(boxes[i]["label"])] = rows[j][3]
    return out


def _dist(p, q):
    return float(np.hypot(p[0] - q[0], p[1] - q[1]))


def _doubt(a, b, why):
    """One place where split flies a and b may have changed places"""
    a, b = sorted((a, b))
    return {"flies": [a, b], "why": f"{a} and {b} {why}"}


class Run:
    """The tracker from one anchor, extended frame by frame; results kept per frame."""

    def __init__(self, dbfile, anchor, kind, start_positions, notches, n_animals):
        self.dbfile, self.anchor, self.kind, self.notches = dbfile, anchor, kind, notches
        self.labels = list(range(1, n_animals + 1))
        # label -> [x, y, last frame detected (None: never in this run), detected in the last frame]
        self.last = {lab: [x, y, anchor, det] for lab, (x, y, det) in start_positions.items()}
        self.upto = anchor
        self.results = {}
        self.lock = threading.RLock()     # one thread follows it at a time

    def follow(self, frame_number):
        """extend up to a frame, FOLLOW_BLOCK frames at a time: thousands of frames can be between it and the anchor, and
        another thread may only need the first of them"""
        while self.upto < frame_number:
            # (asked for again and again, not waited for: who follows it further takes it back at once, and the frame may be
            # there after the first block)
            if not self.lock.acquire(timeout=0.005):
                continue
            try:
                self.extend(min(frame_number, self.upto + FOLLOW_BLOCK))
            finally:
                self.lock.release()

    def extend(self, frame_number, rows=None):
        """rows: read_rows holding the frames after self.upto, when the caller has them."""
        if frame_number <= self.upto:
            return
        if rows is None:
            rows = read_rows(self.dbfile, self.upto + 1, frame_number)
        for fn in range(self.upto + 1, frame_number + 1):
            r = rows.get(fn)
            if r is not None:
                self.results[fn] = self.step(fn, r)
        self.upto = frame_number

    def step(self, fn, rows):
        """The frame's result: {"rows": [(label or None, note, confidence)] in the rows' order, "ghosts", "flags",
        "twins": twin_rows, given to no fly, ...}"""
        twins = twin_rows(rows, self._held())
        if not twins:
            return {**self._step(fn, rows), "twins": {}}
        keep = [i for i in range(len(rows)) if i not in twins]
        res = self._step(fn, [rows[i] for i in keep])
        found = dict(zip(keep, res["rows"]))
        res["rows"] = [found.get(i) or (None, "the same fly detected twice: ignored", None) for i in range(len(rows))]
        if res.get("splits"):
            res["splits"] = [(keep[i], halves) for i, halves in res["splits"]]
        return {**res, "twins": twins}

    def _held(self):
        """idtrackerai fragments of the flies detected in the last frame (known by RunV2 only)"""
        return ()

    def _step(self, fn, rows):
        P = np.array([(x, y) for x, y, _ in rows], dtype=float).reshape(-1, 2)
        L = [lab for lab in self.labels if lab in self.last]
        assigned, info = {}, {}
        if len(P) and L:
            Q = np.array([self.last[lab][:2] for lab in L], dtype=float)
            C = np.hypot(P[:, None, 0] - Q[None, :, 0], P[:, None, 1] - Q[None, :, 1])
            ri, ci = linear_sum_assignment(C)
            others = C.copy()
            others[ri, ci] = np.inf
            second = others.min(axis=1)     # the next fly's distance, per detection
            for i, j in zip(ri.tolist(), ci.tolist()):
                if C[i, j] < GATE_PX:
                    assigned[i] = L[j]
                    info[i] = "ambiguous" if second[i] - C[i, j] < AMBIGUOUS_PX else None
        taken = set(assigned.values())
        # a detection at a notch nobody took: the fly lost at that notch nearest it
        for i, (x, y, _) in enumerate(rows):
            if i in assigned or not _near_notch(self.notches, x, y):
                continue
            lost = [(np.hypot(x - self.last[lab][0], y - self.last[lab][1]), lab) for lab in L
                    if lab not in taken and _near_notch(self.notches, *self.last[lab][:2])]
            lost = [t for t in lost if t[0] < NOTCH_PX]
            if lost:
                lab = min(lost)[1]
                assigned[i] = lab
                taken.add(lab)
                info[i] = "notch"
        # elsewhere: idtrackerai's local identity when that fly is not placed
        for i, (_, _, lid) in enumerate(rows):
            if i not in assigned and lid and lid not in taken:
                assigned[i] = lid
                taken.add(lid)
                info[i] = "new"
        out_rows = []
        for i, (x, y, lid) in enumerate(rows):
            lab = assigned.get(i)
            if lab is None:
                out_rows.append((None, "no fly of the anchor nearby: not labelled", "low"))
                continue
            self.last[lab] = [x, y, fn, True]
            kind = info.get(i)
            if kind == "notch":
                out_rows.append((lab, f"at a notch: fly {lab}, lost there", "medium"))
            elif kind == "new":
                out_rows.append((lab, f"no fly of the anchor nearby: idtrackerai's {lid}", "medium"))
            elif lid != lab:
                out_rows.append((lab, f"continuity: idtrackerai says {lid or 'no identity'}", "medium"))
            elif kind == "ambiguous":
                out_rows.append((lab, "another fly was almost as close", "medium"))
            else:
                out_rows.append((lab, "", None))
        ghosts, lost = [], []
        for lab in self.labels:
            if lab in taken:
                continue
            if lab not in self.last:
                lost.append(f"fly {lab} not placed: not in the anchor frame")
                continue
            x, y, seen, _ = self.last[lab]
            self.last[lab][3] = False
            if _near_notch(self.notches, x, y):
                ghosts.append((lab, x, y, seen))
            else:
                lost.append(f"fly {lab} not detected since frame {seen} (last at {x:.0f}, {y:.0f}): merged with a neighbour?")
        return {"rows": out_rows, "ghosts": ghosts, "flags": lost}


class RunV2(Run):
    """Version 2 of the tracker (`?proposal=continuity2`), chosen on the frames saved in 11 validated experiments (5
    of 12 flies; idtrackerai_validator_server/scene_scorer.py has the evaluation): in the step a person takes
    (proposal from the frame saved before) it needs 40 % fewer edits on 12X than Run (frames entirely right 92.5 →
    96.2 %), and a scene proposed from the frame before it is entirely right in 76 % of them instead of 61 %.
    Changes, each measured on its own:
    - every fly not detected is kept at its last position, not only at a notch (on 12X a third of the flies people
      drew where nothing was detected were away from the notches, all of them in FlyHostel1_12X_2026-11-11:
      touching flies left unsegmented; 12X edits −31 %);
    - gate `GATE` 100 px instead of 60 (fast flies);
    - after the gated match, the detections and flies left are paired without gate up to `LEFTOVER_PX` +
      `LEFTOVER_PER_FRAME` px per frame the fly was not seen (a fly reappearing away from where it was lost; note
      "reappeared", medium), before idtrackerai's local identity is used;
    - a detection continuing the idtrackerai fragment the fly had when last detected costs `FRAG_BONUS` px less (at
      crossings without identity the nearest fly is wrong; when the person's fragment continues and disagrees with
      the nearest fly, the fragment was right 129 times out of 138).
    Rows need fragments (read_rows(..., fragments=True)); 3-tuples work without the fragment bonus."""
    GATE = 100
    LEFTOVER_PX = 200.0
    LEFTOVER_PER_FRAME = 10.0
    FRAG_BONUS = 30.0
    UNCERTAIN_MARGIN_PX = 20.0
    # merged flies (opt-in, `split=True`; docs/annotate_proposals_2026-12.md): a fly not detected whose last position
    # is at most MERGE_NEAR_PX from a detection MERGE_RATIO times the median area of the frame's detections is proposed
    # in that blob: the blob split in two halves MERGE_HALF_K * sqrt(median area) px either side of its centroid, along
    # the line to the lost fly's last position (that half is the lost fly's, the other the detection's fly), and the
    # lost fly's position follows its half
    MERGE_RATIO = 1.6
    MERGE_NEAR_PX = 80.0
    MERGE_HALF_K = 0.67
    # swap check of split flies (_check_swaps), lengths in sqrt(median area) of the frame's detections (~45 px on 12X, a
    # body is ~1.8). Measured 2026-12 on 5 12X experiments (47 fps): a fly followed in one fragment moves 2 px a frame
    # or less (median), 21 px or less in 99 % of the frames of scenes; the halves of a blob 13 px or less in 99 %
    SWAP_JUMP = 0.67            # a split fly moving further than this in a frame (30 px) did not move smoothly
    SWAP_MARGIN = 0.5           # (path exchanged - path kept) / (2 x distance between the two): 1 = only one way is smooth,
                                # 0 = both as good; 0.5 = the line between them turned ~45 degrees in a frame
    SWAP_NEAR = 2.5             # flies this near each other (110 px) can be taken for one another
    SWAP_SAME = 0.25            # two flies' positions this near (11 px) are one spot: as merged
    SWAP_BEFORE = 25            # a jump this many frames or less before the split counts too (0.5 s)
    MIN_ELONGATION = 1.15       # a rounder blob has no long axis: which half is whose cannot be followed

    def __init__(self, dbfile, anchor, kind, start_positions, notches, n_animals, start_frags=None, split=False,
                 halves=None):
        """halves (with split): function (frame, x, y) -> ((x1, y1), (x2, y2), elongation) of the blob at that centroid
        cut in two (blob_halves.py), or None when its outline cannot be had: the halves are then put on the line
        between the two flies and flagged, as a blob that turns cannot be seen without its outline."""
        super().__init__(dbfile, anchor, kind, start_positions, notches, n_animals)
        self.frag = dict(start_frags or {})
        self.split_merged = bool(split)
        self.median_area = None
        self.n_rows = None
        self.halves = halves
        self.own = {}           # split: fly -> (x, y) of its own half while it is in a blob split in two
        self.watched = set()    # split: flies to follow for a swap: split, and not yet alone again
        self.jumps = {}         # split: fly -> (frame, px) of its last move further than SWAP_JUMP
        self.swaps = []         # split: {"frame", "flies", "why"} of every doubtful place so far, in order

    def extend(self, frame_number, rows=None):
        if frame_number <= self.upto:
            return
        if rows is None:
            rows = read_rows(self.dbfile, self.upto + 1, frame_number, fragments=True)
        for fn in range(self.upto + 1, frame_number + 1):
            r = rows.get(fn)
            if r is not None:
                self.results[fn] = self.step(fn, r)
        self.upto = frame_number

    def start_from_boxes(self, boxes, rows):
        """split, anchor saved by a person: a fly whose box is on a merged blob starts at its box's centre, not at the
        blob's centroid (which _box_positions gives the one holding the detection), and is watched from there."""
        areas = [r[4] for r in rows if len(r) > 4 and r[4]]
        if not self.split_merged or len(areas) < 3:
            return
        self.median_area = float(np.median(areas))
        big = [r for r in rows if len(r) > 4 and r[4] >= self.MERGE_RATIO * self.median_area]
        centres = {int(b["label"]): ((b["x0"] + b["x1"]) / 2, (b["y0"] + b["y1"]) / 2)
                   for b in boxes if str(b["label"]).isdigit()}
        for x, y, *_ in big:
            here = [lab for lab, c in centres.items() if lab in self.last and _dist(c, (x, y)) <= self.MERGE_NEAR_PX
                    and (not self.last[lab][3] or self.last[lab][:2] == [x, y])]
            if len(here) >= 2:
                self.own.update({lab: centres[lab] for lab in here})
                self.watched |= set(here)

    def _held(self):
        return {f for lab, f in self.frag.items() if self.last.get(lab, (0, 0, 0, False))[3]}

    def _step(self, fn, rows):
        before = {lab: list(v) for lab, v in self.last.items()}
        before_frag = dict(self.frag)
        was = self._positions() if self.split_merged else None
        if self.own:
            self._use_halves(rows)
        res = self._match(fn, rows)
        areas = [r[4] for r in rows if len(r) > 4 and r[4]]
        if len(areas) >= 3:
            self.median_area = float(np.median(areas))
        res["splits"], res["swaps"] = [], []
        if self.split_merged:
            for k, (lab, _, _, seen) in enumerate(res["ghosts"]):
                if lab in self.own:     # its blob is gone or no longer big enough: kept where its half was
                    self.last[lab][0], self.last[lab][1] = self.own[lab]
                    res["ghosts"][k] = (lab, *self.own[lab], seen)
            self.own = {}
            unseen = []
            res["splits"] = self._split_merged(fn, rows, res, was, unseen)
            res["swaps"] = self._check_swaps(fn, rows, res, was) + unseen
            self.swaps += [{"frame": fn, **s} for s in res["swaps"]]
        res["uncertain"] = [s["why"] for s in res["swaps"]] + self._uncertain(fn, rows, res, before, before_frag)
        self.n_rows = len(rows)
        return res

    def _positions(self):
        """{fly: (x, y)}: where each fly is now, its own half while it is in a split blob"""
        return {lab: self.own.get(lab) or (v[0], v[1]) for lab, v in self.last.items()}

    def _use_halves(self, rows):
        """Flies of a split blob are matched from their halves once the blob came apart (the detection nearest its
        centroid is a single fly's); while it is one blob, from its centroid."""
        big = self.MERGE_RATIO * (self.median_area or np.inf)
        for lab, p in self.own.items():
            x, y = self.last[lab][:2]
            near = min(rows, key=lambda r: (r[0] - x) ** 2 + (r[1] - y) ** 2, default=None)
            if near is not None and near[4] < big:
                self.last[lab][0], self.last[lab][1] = p

    def _match(self, fn, rows):
        P = np.array([(r[0], r[1]) for r in rows], dtype=float).reshape(-1, 2)
        frags = [r[3] if len(r) > 3 else None for r in rows]
        L = [lab for lab in self.labels if lab in self.last]
        assigned, info = {}, {}
        if len(P) and L:
            Q = np.array([self.last[lab][:2] for lab in L], dtype=float)
            D = np.hypot(P[:, None, 0] - Q[None, :, 0], P[:, None, 1] - Q[None, :, 1])
            cost = D.copy()
            if self.FRAG_BONUS:
                # (a fly split from a merged blob: by position only, idtrackerai's fragment of a blob is not one fly's)
                had = [self.frag.get(lab) if self.last[lab][3] and lab not in self.watched else None for lab in L]
                for i, f in enumerate(frags):
                    if f is None or f < 0:
                        continue
                    for j, g in enumerate(had):
                        if g == f:
                            cost[i, j] -= self.FRAG_BONUS
            ri, ci = linear_sum_assignment(cost)
            others = D.copy()
            others[ri, ci] = np.inf
            second = others.min(axis=1)
            for i, j in zip(ri.tolist(), ci.tolist()):
                if D[i, j] < self.GATE:
                    assigned[i] = L[j]
                    info[i] = "ambiguous" if second[i] - D[i, j] < AMBIGUOUS_PX else None
        taken = set(assigned.values())
        for i, r in enumerate(rows):
            if i in assigned or not _near_notch(self.notches, r[0], r[1]):
                continue
            lost = [(np.hypot(r[0] - self.last[lab][0], r[1] - self.last[lab][1]), lab) for lab in L
                    if lab not in taken and _near_notch(self.notches, *self.last[lab][:2])]
            lost = [t for t in lost if t[0] < NOTCH_PX]
            if lost:
                lab = min(lost)[1]
                assigned[i] = lab
                taken.add(lab)
                info[i] = "notch"
        left_rows = [i for i in range(len(rows)) if i not in assigned]
        left_flies = [lab for lab in L if lab not in taken]
        if left_rows and left_flies:
            Q = np.array([self.last[lab][:2] for lab in left_flies], dtype=float)
            Pl = P[left_rows]
            D = np.hypot(Pl[:, None, 0] - Q[None, :, 0], Pl[:, None, 1] - Q[None, :, 1])
            limit = [self.LEFTOVER_PX + self.LEFTOVER_PER_FRAME * (fn - (self.last[lab][2] or fn)) for lab in left_flies]
            ri, ci = linear_sum_assignment(D)
            for a, b in zip(ri.tolist(), ci.tolist()):
                if D[a, b] <= limit[b]:
                    assigned[left_rows[a]] = left_flies[b]
                    taken.add(left_flies[b])
                    info[left_rows[a]] = "leftover"
        for i, r in enumerate(rows):
            lid = r[2]
            if i not in assigned and lid and lid not in taken:
                assigned[i] = lid
                taken.add(lid)
                info[i] = "new"
        out_rows = []
        for i, r in enumerate(rows):
            x, y, lid = r[0], r[1], r[2]
            lab = assigned.get(i)
            if lab is None:
                out_rows.append((None, "no fly of the anchor nearby: not labelled", "low"))
                continue
            self.last[lab] = [x, y, fn, True]
            if frags[i] is not None:
                self.frag[lab] = frags[i]
            kind = info.get(i)
            if kind == "notch":
                out_rows.append((lab, f"at a notch: fly {lab}, lost there", "medium"))
            elif kind == "leftover":
                out_rows.append((lab, f"fly {lab} reappeared away from where it was lost", "medium"))
            elif kind == "new":
                out_rows.append((lab, f"no fly of the anchor nearby: idtrackerai's {lid}", "medium"))
            elif lid != lab:
                out_rows.append((lab, f"continuity: idtrackerai says {lid or 'no identity'}", "medium"))
            elif kind == "ambiguous":
                out_rows.append((lab, "another fly was almost as close", "medium"))
            else:
                out_rows.append((lab, "", None))
        ghosts, lost = [], []
        for lab in self.labels:
            if lab in taken:
                continue
            if lab not in self.last:
                lost.append(f"fly {lab} not placed: not in the anchor frame")
                continue
            x, y, seen, _ = self.last[lab]
            self.last[lab][3] = False
            ghosts.append((lab, x, y, seen))
        return {"rows": out_rows, "ghosts": ghosts, "flags": lost}

    def _split_merged(self, fn, rows, res, was, unseen):
        """[(row, [(fly of the detection, x, y), (lost fly, x, y)])] of the merged blobs split in two; the lost flies
        leave res["ghosts"] and the row's note says it was split (medium). The halves are the blob's own (self.halves),
        each given to the fly that keeps both paths shortest from where they were the frame before (was), so they turn
        with the blob. unseen: gets why a blob's halves cannot be followed."""
        if self.median_area is None or not res["ghosts"]:
            return []
        candidates = []
        for i, r in enumerate(rows):
            if res["rows"][i][0] is None or len(r) < 5 or r[4] < self.MERGE_RATIO * self.median_area:
                continue
            for k, (_, gx, gy, _) in enumerate(res["ghosts"]):
                d = float(np.hypot(gx - r[0], gy - r[1]))
                if d <= self.MERGE_NEAR_PX:
                    candidates.append((d, i, k))
        half = self.MERGE_HALF_K * np.sqrt(self.median_area)
        out, done, used = [], set(), set()
        for _, i, k in sorted(candidates):
            if i in done or k in used:
                continue
            done.add(i)
            used.add(k)
            x, y = rows[i][0], rows[i][1]
            lab_a = res["rows"][i][0]
            lab_b = res["ghosts"][k][0]
            pa, pb = was.get(lab_a, (x, y)), was.get(lab_b, (x, y))
            found = self.halves(fn, x, y) if self.halves is not None else None
            if found is not None:
                ha, hb, elongation = found
                if elongation < self.MIN_ELONGATION:
                    unseen.append(_doubt(lab_a, lab_b, "are in one round blob: which is which cannot be followed"))
            else:
                u = np.array([pb[0] - pa[0], pb[1] - pa[1]], dtype=float)
                if np.hypot(*u) < 3:
                    u = np.array([pb[0] - x, pb[1] - y], dtype=float)
                if np.hypot(*u) < 3:       # both were last seen on the centroid: no side to tell, split sideways
                    u = np.array([1.0, 0.0])
                u *= half / np.hypot(*u)
                ha, hb = (x - u[0], y - u[1]), (x + u[0], y + u[1])
                if self.halves is not None:
                    unseen.append(_doubt(lab_a, lab_b, "are in one blob whose outline was not found: which is which "
                                                       "cannot be checked"))
            if _dist(pa, ha) + _dist(pb, hb) > _dist(pa, hb) + _dist(pb, ha):
                ha, hb = hb, ha
            ha, hb = (float(ha[0]), float(ha[1])), (float(hb[0]), float(hb[1]))
            self.own[lab_a], self.own[lab_b] = ha, hb
            out.append((i, [(lab_a, *ha), (lab_b, *hb)]))
            self.last[lab_b][0], self.last[lab_b][1] = hb
            _, note, _ = res["rows"][i]
            res["rows"][i] = (lab_a, (note + "; " if note else "") + f"merged with fly {lab_b}: split in two", "medium")
        res["ghosts"] = [g for k, g in enumerate(res["ghosts"]) if k not in used]
        return out

    def _check_swaps(self, fn, rows, res, was):
        """[{"flies", "why"}]: a fly that was split from a merged blob may have changed places with another (both named):
        since the frame before (was), it moved further than SWAP_JUMP, or exchanging it with a fly near it would have
        been nearly as smooth (SWAP_MARGIN) or smoother. A fly is watched from the frame its blob is split until it is
        detected with no other watched fly within SWAP_NEAR, so the frames in between with the blob not split, the
        blob coming apart and further splits are all followed; two flies on one spot (idtrackerai lists a merged blob
        twice) once one of them was split, too. A fly that jumped shortly before its blob is split (SWAP_BEFORE) may be
        another fly from the start."""
        if self.median_area is None:
            return []
        unit = float(np.sqrt(self.median_area))
        now = self._positions()
        split = {lab for _, halves in res["splits"] for lab, _, _ in halves}
        why, named = [], set()
        for _, ((a, _, _), (b, _, _)) in res["splits"]:
            for lab in (a, b):
                if lab not in self.watched and fn - self.jumps.get(lab, (-np.inf, 0))[0] <= self.SWAP_BEFORE:
                    at, px = self.jumps[lab]
                    why.append(_doubt(a, b, f"may not be the flies of this blob: {lab} jumped {px:.0f} px at frame {at}, "
                                            "just before"))
                    named.add(frozenset((a, b)))
        for lab, p in now.items():
            if lab in was and _dist(was[lab], p) > self.SWAP_JUMP * unit:
                self.jumps[lab] = (fn, _dist(was[lab], p))
        self.watched |= split
        if not self.watched:
            return []
        for a in sorted(self.watched):
            if a not in was or a not in now:
                continue
            moved = _dist(was[a], now[a])
            near = []
            for b in now:
                if b == a or b not in was:
                    continue
                d0, d1 = _dist(was[a], was[b]), _dist(now[a], now[b])
                if min(d0, d1) > self.SWAP_NEAR * unit:
                    continue
                kept = moved + _dist(was[b], now[b])
                exchanged = _dist(was[a], now[b]) + _dist(was[b], now[a])
                near.append((b, (exchanged - kept) / max(2 * max(d0, d1), 1e-9), max(d0, d1)))
            for b, margin, apart in near:
                if margin < self.SWAP_MARGIN and apart > self.SWAP_SAME * unit and frozenset((a, b)) not in named:
                    named.add(frozenset((a, b)))
                    why.append(_doubt(a, b, "may have swapped after being split"))
            if moved > self.SWAP_JUMP * unit and not any(a in pair for pair in named):
                other = min(near, key=lambda t: min(_dist(was[a], was[t[0]]), _dist(now[a], now[t[0]])), default=None)
                if other is not None:
                    named.add(frozenset((a, other[0])))
                    why.append(_doubt(a, other[0], f"may have swapped after being split: {a} jumped {moved:.0f} px"))
                else:
                    why.append({"flies": [a], "why": f"fly {a}, split from another before, jumped {moved:.0f} px"})
        detected = {lab for lab, _, _ in res["rows"] if lab is not None} - split
        for a in sorted(self.watched - split):
            if a in detected and not any(b != a and _dist(now[a], p) <= self.SWAP_NEAR * unit for b, p in now.items()):
                self.watched.discard(a)
        return why

    def _uncertain(self, fn, rows, res, before, before_frag):
        """Why the proposal of this frame should be looked at ([] = it can be accepted as it is; UNCERTAIN_RULE): a
        fly lost or reappearing, a detection given a fly away from where it was or nobody's, idtrackerai's fragment
        of a fly changing, the number of detections changing, or a detection without identity almost as close to
        two flies (a crossing: second fly at most UNCERTAIN_MARGIN_PX further)."""
        why = []
        flies = {lab: v for lab, v in before.items()}
        for i, (lab, note, _) in enumerate(res["rows"]):
            r = rows[i]
            if lab is None:
                why.append("a detection no fly claimed")
                continue
            if "reappeared" in note:
                why.append(f"fly {lab} reappeared")
            elif note.startswith("no fly of the anchor"):
                why.append(f"fly {lab} placed from idtrackerai")
            b = before.get(lab)
            if b is not None and b[3] and len(r) > 3 and r[3] is not None and r[3] >= 0 \
                    and before_frag.get(lab) is not None and before_frag[lab] != r[3]:
                why.append(f"fly {lab}: new idtrackerai fragment")
            if r[2] == 0 and len(flies) >= 2:
                d = sorted(np.hypot(r[0] - v[0], r[1] - v[1]) for v in flies.values())
                if d[0] < self.GATE and d[1] - d[0] < self.UNCERTAIN_MARGIN_PX:
                    why.append(f"fly {lab}: crossing (no identity, two flies near)")
        for lab, _, _, _ in res["ghosts"]:
            if before.get(lab) and before[lab][3]:
                why.append(f"fly {lab} lost")
        for _, halves in res.get("splits", []):
            lab_b = halves[1][0]
            if before.get(lab_b) and before[lab_b][3]:
                why.append(f"fly {lab_b} lost (merged)")
        if self.n_rows is not None and self.n_rows != len(rows):
            why.append(f"{len(rows)} detections instead of {self.n_rows}")
        return why


def _get_run(key, make):
    with _lock:
        run = _runs.get(key)
        if run is None:
            run = make()
            if run is None:
                return None
            _runs[key] = run
            while len(_runs) > MAX_RUNS:
                _runs.popitem(last=False)
        else:
            _runs.move_to_end(key)
        return run


def anchor_run(dbfile, frame_number, chunksize, n_animals, scenes, saved_before, translate=None, version=1,
               split=False, halves=None):
    """(cache key, make) of the Run the proposal of frame_number starts from (see track), or (None, None)."""
    frame_number, chunksize = int(frame_number), int(chunksize)
    chunk_start = frame_number // chunksize * chunksize
    notches = notch_centres(dbfile)
    start = stretch_start(scenes, frame_number)
    before = min(start, frame_number)
    # (a frame saved in these scenes is after any anchor before them: that one, seconds on a cold disk, is not looked for)
    m_fn, m_rows = (None, None) if saved_before is not None and saved_before[0] >= before else \
        machine_anchor(dbfile, before, chunk_start, chunksize, n_animals)
    v2 = version == 2
    split = bool(split) and v2
    if saved_before is not None and (m_fn is None or saved_before[0] >= m_fn):
        s_fn, boxes, updated = saved_before
        key = (dbfile, version, split, "saved", s_fn, updated)

        def make():
            if v2:
                rows = without_twins(read_rows(dbfile, s_fn, s_fn, fragments=True).get(s_fn, []))
                run = RunV2(dbfile, s_fn, "saved", _box_positions(boxes, rows), notches, n_animals,
                            _box_fragments(boxes, rows), split=split, halves=halves)
                run.start_from_boxes(boxes, rows)
                return run
            rows = without_twins(read_rows(dbfile, s_fn, s_fn).get(s_fn, []))
            return Run(dbfile, s_fn, "saved", _box_positions(boxes, rows), notches, n_animals)
    elif m_fn is not None:
        labels = list(translate(m_fn, m_rows)) if translate is not None else [lid for _, _, lid in m_rows]
        key = (dbfile, version, split, "tracking", m_fn, tuple(labels))

        def make():
            start_positions = {lab: (x, y, True) for (x, y, _), lab in zip(m_rows, labels)}
            if v2:
                rows = read_rows(dbfile, m_fn, m_fn, fragments=True).get(m_fn, [])
                frags = {lab: r[3] for r, lab in zip(rows, labels)} if len(rows) == len(labels) else {}
                return RunV2(dbfile, m_fn, "tracking", start_positions, notches, n_animals, frags, split=split,
                             halves=halves)
            return Run(dbfile, m_fn, "tracking", start_positions, notches, n_animals)
    else:
        return None, None
    return key, make


FOLLOW_BLOCK = 50     # frames a run is extended by at a time: the others are let in between (outlines are read from the video)


def swaps_before_scene(run, frame_number, scenes):
    """Doubtful places (RunV2.swaps) the run went through before the scene starting at frame_number: its flies may be
    swapped from its first frame on, though nothing moves there. `frame`: where (the frame's own doubts have none)."""
    swaps = getattr(run, "swaps", None)
    if not swaps or frame_number not in _merged_scenes(scenes)[2]:
        return []
    return [{"flies": s["flies"], "why": f"{s['why']} (frame {s['frame']}, before this scene)", "frame": s["frame"]}
            for s in swaps if s["frame"] < frame_number][-3:]


def track(dbfile, frame_number, chunksize, n_animals, scenes, saved_before, translate=None, version=1, split=False,
          halves=None):
    """{"rows": [(label or None, note, confidence)] in the frame's row order, "ghosts": [(label, x, y, frame last
    seen)], "flags": [text], "twins": {row: the row it repeats}, "anchor": frame, "anchor_kind": "saved" | "tracking"}
    or None (no anchor in the chunk).

    saved_before: (frame, boxes, updated) of the last frame saved by a person in [chunk start, frame_number), or None.
    translate(frame, rows) -> [label per row]: the person's labels of an idtrackerai anchor's flies (its local
    identities are not the person's when they relabelled the chunk: the run would carry idtrackerai's into the new
    fragments after a crossing, which look like swaps), or None (idtrackerai's local identities).
    version: 1 = Run (the default proposal), 2 = RunV2 (`?proposal=continuity2`).
    split: (version 2) merged blobs split in two (RunV2's "splits": [(row, [(fly, x, y), (lost fly, x, y)])]).
    halves: with split, how the blobs' own halves are found (RunV2.halves, blob_halves.BlobHalves).
    With split, "swaps": [{"flies", "why"}] where split flies may have changed places (also in "uncertain").
    Version 2 also gives "uncertain": why the frame should be looked at ([] = can be accepted as proposed).
    """
    key, make = anchor_run(dbfile, frame_number, chunksize, n_animals, scenes, saved_before, translate, version,
                           split, halves)
    if key is None:
        return None
    run = _get_run(key, make)
    frame_number = int(frame_number)
    run.follow(frame_number)
    result = run.results.get(frame_number)
    if result is None:
        return None
    before = swaps_before_scene(run, frame_number, scenes)
    if before:
        result = {**result, "swaps": before + result["swaps"], "uncertain": [s["why"] for s in before] + result["uncertain"]}
    return {**result, "anchor": run.anchor, "anchor_kind": run.kind}


# ---- easy scenes: what the continuity proposal resolves on its own -------------------------------------------------

CLASSIFY_VERSION = 2    # 2: second detections of a fly ignored (twin_rows)
SPLIT_VERSION = 2    # of everything made with RunV2(split=True): easy scenes, scorer model and its training data, pre-download
EASY_SPLITS = True


def _stretches(scenes):
    """Overlapping / adjacent scenes merged: [(first frame, last frame, [scenes])], in order."""
    out = []
    for sc in sorted(scenes, key=lambda s: s["start"]):
        end = sc["start"] + sc["length"] - 1
        if out and sc["start"] <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], end)
            out[-1][2].append(sc)
        else:
            out.append([sc["start"], end, [sc]])
    return out


def swap_until(run, last):
    """"frame N: why" of the first place up to `last` where split flies may have swapped (RunV2.swaps), or None"""
    return next((f"frame {s['frame']}: {s['why']}" for s in getattr(run, "swaps", ()) if s["frame"] <= last), None)


def classify_scenes(dbfile, scenes, chunksize, n_animals, progress=None, split=False, halves=None):
    """{scene start: {"easy": bool, "why": text}} of how the continuity proposal from idtrackerai's anchor
    (machine_anchor before the merged scenes) goes through each scene. Easy: in every frame each detection gets the
    fly last seen nearest it, agreeing with idtrackerai's local identity where it has one, and the only flies missing
    are kept at a notch; accepting the proposal (Enter) should do. Not easy: no anchor in the chunk, the scenes cross
    a chunk boundary, a fly lost away from the notches, a detection nobody claimed, two flies almost as close, or
    continuity giving an identified detection another fly than idtrackerai (on FlyHostel4_12X_2026-11-15, scenes a
    person saved: 96 % of the frames of easy scenes entirely right, ghosts included; of those with such relabels 47 %).
    ~6 min for its 5820 scenes. progress(fraction) is called after each stretch.
    split: the same rules on the proposal with merged blobs split in two (RunV2(split=True)), which keeps every fly not
    detected: one kept away from the notches is as a fly lost there, a blob split in two is (EASY_SPLITS) not.
    A scene is never easy when split flies may have swapped (RunV2.swaps) in it or anywhere between the anchor and it.
    halves: RunV2's."""
    notches = notch_centres(dbfile)
    stretches = _stretches(scenes)
    out = {}
    chunk, chunk_rows = None, None    # the rows of one chunk at a time: one query instead of several per scene
    for k, (first, last, members) in enumerate(stretches):
        chunk_start = first // chunksize * chunksize
        why = None
        if last // chunksize != first // chunksize:
            why = "crosses a chunk boundary"
        else:
            if chunk != chunk_start:
                chunk, chunk_rows = chunk_start, read_rows(dbfile, chunk_start, chunk_start + chunksize - 1,
                                                           fragments=split)
            m_fn, m_rows = machine_anchor(dbfile, first, chunk_start, chunksize, n_animals, chunk_rows)
            if m_fn is None:
                why = "no frame before it in the chunk with every fly identified"
        if why is None:
            at = {r[2]: (r[0], r[1], True) for r in m_rows}
            if split:
                run = RunV2(dbfile, m_fn, "tracking", at, notches, n_animals, {r[2]: r[3] for r in m_rows}, split=True,
                            halves=halves)
            else:
                run = Run(dbfile, m_fn, "tracking", at, notches, n_animals)
            run.extend(last, chunk_rows)
        for sc in members:
            if why is not None:
                out[sc["start"]] = {"easy": False, "why": why}
                continue
            relabels = notch = n_split = 0
            bad = swap_until(run, sc["start"] + sc["length"] - 1)
            for fn in range(sc["start"], sc["start"] + sc["length"]):
                res = run.results.get(fn)
                if res is None:
                    bad = bad or f"frame {fn} has no detection"
                    continue
                if res["flags"]:
                    bad = bad or f"frame {fn}: {res['flags'][0]}"
                notch += len(res["ghosts"])
                away = [lab for lab, x, y, _ in res["ghosts"] if not _near_notch(notches, x, y)]
                if away:
                    bad = bad or f"frame {fn}: fly {away[0]} not detected, away from the notches"
                n_split += len(res.get("splits") or [])
                for i, (lab, note, confidence) in enumerate(res["rows"]):
                    if i in res["twins"]:
                        continue
                    if "merged with fly" in note:
                        note = note[:note.index("merged with fly")].rstrip("; ")
                        if not EASY_SPLITS:
                            bad = bad or f"frame {fn}: two flies in one blob"
                        confidence = "medium" if note else None
                    if lab is None:
                        bad = bad or f"frame {fn}: a detection no fly claimed"
                    elif note.startswith("at a notch"):
                        notch += 1
                    elif note.startswith("continuity: idtrackerai says no identity"):
                        pass
                    elif note.startswith("continuity:"):
                        relabels += 1
                    elif confidence is not None:
                        bad = bad or f"frame {fn}: {note}"
            if bad is None and relabels:
                bad = f"{relabels} identified detection(s) given another fly than idtrackerai's"
            if bad is not None:
                out[sc["start"]] = {"easy": False, "why": bad}
            else:
                out[sc["start"]] = {"easy": True, "why": f"{notch} fly-frame(s) kept at a notch, "
                                    + (f"{n_split} merged blob(s) split in two, " if n_split else "") + "the rest as idtrackerai"}
        if progress is not None:
            progress((k + 1) / len(stretches))
    return out
