"""Check of the SAVED labels of the Annotate tab before Integrate: places where two flies' labels trade places, and
idtrackerai fragments with two labels. Read only: nothing is ever corrected here.

What the integration does (flyhostel 849e0d2, data/human_validation/cvat: cross_machine_human.py, main.integrate_data), and
so what is simulated here, per chunk:
- a saved box gets the idtrackerai fragment of the blob covering most of it (`match_boxes`: contour_utils.select_by_contour +
  match_candidate_to_machine_row; a fragment on two boxes of one frame: neither);
- FMB: the fragment is another one after that frame; NEW-FRAGMENT: from that frame on, in the tracking too;
- every label a fragment got in any saved frame goes to ALL rows of that fragment in the chunk, so a fragment with two labels
  puts both names on one fly, from its first to its last frame, and the other fly has none;
- per frame and label: the saved box, else the rows the label spread to, else idtrackerai's own local identity (fragments
  nobody labelled);
- between chunks each label goes on with the fly nearest to it in the next chunk's first frame: names that are exchanged (or
  both on one fly) in a chunk's last frame stay so in every later chunk.

Findings: `exchange` (the labels of two or more flies trade places from one frame to the next, the flies did not),
`double` (one fragment, several labels), `same_place` (two labelled boxes on one fly), `beside` (a labelled box holding no
tracked fly's centre that covers most of another fly's blob: the integration's overlap rule gives that fly its label too;
FlyHostel3_18X_2026-11-23 chunk 216, box 17 on fragment 53 in frames 3048631-33) and `empty_box` (a labelled box holding no
tracked fly in at least `EMPTY_MIN_FRAMES` saved frames while a tracked fly next to it has no box: a box left behind). The exchanges are looked for with each fragment's label taken from the last saved
frame before (not all of its labels at once), so a correction that stopped partway shows as an exchange where it stopped."""
import hashlib
import json
import logging
import multiprocessing
import os
import sqlite3
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from idtrackerai_validator_server import lab_paths
from idtrackerai_validator_server.box_annotations import read_boxes, sidecar_path
from idtrackerai_validator_server.experiments import to_flat

logger = logging.getLogger(__name__)

VERSION = 2                # bump when the rules change: results kept on disk are then made again
CACHE_DIR = lab_paths.LABEL_CHECK_CACHE
FINE_FILE = lab_paths.LABEL_CHECK_FINE

WORKERS = max(1, min(4, (os.cpu_count() or 2) // 4))      # processes checking the chunks
IN_PROCESS = 4             # up to this many chunks (a few frames corrected) are done without them

SQUARE = 25                # px, half of flyhostel's YOLO_CONTOUR_SIZE: rows made by YOLO have squares for blobs
MAX_DISTANCE = 20          # flyhostel's MAX_CANDIDATE_TO_BLOB_DISTANCE
MIN_GAIN = 35              # px the paths of the flies get shorter with their labels exchanged
MAX_RATIO = 0.6            # ... to at most this share
WEAK_GAIN, WEAK_RATIO = 10, 0.9    # enough for the other end of a trade found with the two above ...
WEAK_FRAMES = 150          # ... within these frames (flies on top of each other are not far apart)
RETURN_FRAMES = 25         # a trade undone within these frames bit by bit (no single step shows it) is undone
SURE_RATIO = 0.35          # above: the flies move as far as they are apart (jumps): doubtful
SURE_STEP = 45             # px one fly moves with the labels exchanged: more is a jump, doubtful
MAX_GAP = 60               # frames a fly may be unseen before its last place says nothing
FEW = 470                  # frames (10 s): "a few frames"
VERIFY = 8                 # frames per label whose boxes are matched with the real outlines
SAME_PLACE = 0.8           # intersection over union of two labelled boxes: both names on one fly
BESIDE_REACH = 60          # px: a labelled box holding no row's centre is matched with the outlines when a row is this close
EMPTY_NEAR = 60            # px from a labelled box holding no tracked fly to a tracked fly without box: left behind
EMPTY_MIN_FRAMES = 2       # ... in at least this many saved frames (one alone was mostly a blurred fly idtrackerai missed)


# ---- one chunk: what the integration would make of it ---------------------------------------------------------------

def read_machine(con, first, last):
    """Rows of ROI_0 + IDENTITY of [first, last], by frame: frame, x, y, fragment (-1: none), local identity, modified."""
    columns = {r[1] for r in con.execute("PRAGMA table_info(ROI_0)")}
    modified = "modified" if "modified" in columns else "0"
    r = np.array(con.execute(f"SELECT frame_number, in_frame_index, x, y, fragment, {modified} FROM ROI_0 "
                             "WHERE frame_number BETWEEN ? AND ?", (first, last)).fetchall(), dtype=float).reshape(-1, 6)
    i = np.array(con.execute("SELECT frame_number, in_frame_index, local_identity FROM IDENTITY "
                             "WHERE frame_number BETWEEN ? AND ?", (first, last)).fetchall(), dtype=float).reshape(-1, 3)
    rk, ik = r[:, 0] * 1024 + r[:, 1], i[:, 0] * 1024 + i[:, 1]
    order = np.argsort(ik, kind="stable")
    ik, lid = ik[order], np.nan_to_num(i[order, 2])
    at = np.minimum(np.searchsorted(ik, rk), max(len(ik) - 1, 0))
    local = np.where(ik[at] == rk, lid[at], 0) if len(ik) else np.zeros(len(r))
    fragment = np.where(np.isnan(r[:, 4]), -1, r[:, 4])
    out = np.column_stack([r[:, 0], r[:, 2], r[:, 3], fragment, local, np.nan_to_num(r[:, 5])])
    return out[np.argsort(out[:, 0], kind="stable")]


class Machine:
    """The rows of a chunk with quick access to one frame's"""
    def __init__(self, rows, first, length):
        self.rows, self.first = rows, first
        self.starts = np.searchsorted(rows[:, 0], np.arange(first, first + length + 1))

    def at(self, frame):
        k = frame - self.first
        return self.rows[self.starts[k]:self.starts[k + 1]]


def is_label(box):
    return box["label"].isdigit()


def box_gap(box, x, y):
    """px from the box to each point (0 inside)"""
    return np.hypot(np.maximum(0, np.maximum(box["x0"] - x, x - box["x1"])), np.maximum(0, np.maximum(box["y0"] - y, y - box["y1"])))


def centre(box):
    return (box["x0"] + box["x1"]) / 2, (box["y0"] + box["y1"]) / 2


def quick_match(boxes, rows):
    """[row index or None] of each box without looking at the image: the row whose centroid is inside it, when that says it
    all. A blob whose centroid is in two labelled boxes is two flies: its fragment goes to neither."""
    if not len(rows) or not boxes:
        return [None] * len(boxes)
    b = np.array([[q["x0"], q["y0"], q["x1"], q["y1"]] for q in boxes])
    x, y = rows[:, 1], rows[:, 2]
    inside = (x >= b[:, :1]) & (x <= b[:, 2:3]) & (y >= b[:, 1:2]) & (y <= b[:, 3:4])
    labelled = np.array([is_label(q) for q in boxes])
    shared = inside[labelled].sum(0) > 1
    out = []
    for k, q in enumerate(boxes):
        own = np.flatnonzero(inside[k] & (~shared if labelled[k] else True))
        if len(own) > 1:
            cx, cy = centre(q)
            own = own[np.argsort(np.hypot(x[own] - cx, y[own] - cy))]
        out.append(int(own[0]) if len(own) else None)
    return out


def _overlap(box, contour):
    """Share of the box's pixels the outline covers (flyhostel's overlap_fraction of the two)"""
    import cv2
    x0, y0, x1, y1 = (int(box[k]) for k in ("x0", "y0", "x1", "y1"))
    p = np.asarray(contour).reshape(-1, 2).astype(np.int32)
    if p[:, 0].max() < x0 or p[:, 0].min() > x1 or p[:, 1].max() < y0 or p[:, 1].min() > y1:
        return 0.0
    w, h = x1 - x0 + 1, y1 - y0 + 1
    mask = np.zeros((h, w), np.uint8)
    cv2.drawContours(mask, [p - [x0, y0]], -1, 1, -1)
    return round(float(mask.sum()) / (w * h), 3)


def exact_match(boxes, rows, contours):
    """As quick_match with the rule of the integration: the outline covering most of the box, then the row inside it."""
    import cv2
    if len(rows) and (rows[:, 5] == 1).any():
        contours = [np.array([[x - SQUARE, y - SQUARE], [x + SQUARE, y - SQUARE], [x + SQUARE, y + SQUARE], [x - SQUARE, y + SQUARE]])
                    for x, y in rows[:, 1:3]]
    out = []
    for box in boxes:
        scores = np.array([_overlap(box, c) for c in contours] or [0.0])
        best = scores.max()
        if best == 0 or (scores == best).sum() > 1 or not len(rows):
            out.append(None)
            continue
        outline = np.asarray(contours[int(scores.argmax())], dtype=np.float32).reshape(-1, 1, 2)
        d = [cv2.pointPolygonTest(outline, (float(x), float(y)), True) for x, y in rows[:, 1:3]]
        k = int(np.argmax(d))
        out.append(k if d[k] >= -MAX_DISTANCE else None)
    return out


def apply_tags(saved, machine, match):
    """Fragments split by the FMB / NEW-FRAGMENT tags: {fragment: [(first frame of the new piece, in the tracking too)]}"""
    cuts = {}
    for fn in sorted(saved):
        if not any(b["label"] in ("FMB", "NEW-FRAGMENT") for b in saved[fn]):
            continue
        rows = machine.at(fn)
        for box, k in zip(saved[fn], match(fn)):
            if k is None or rows[k, 3] < 0:
                continue
            if box["label"] == "FMB":
                cuts.setdefault(int(rows[k, 3]), []).append((fn + 1, False))
            elif box["label"] == "NEW-FRAGMENT":
                cuts.setdefault(int(rows[k, 3]), []).append((fn, True))
    return {f: sorted(v) for f, v in cuts.items()}


def piece(fragment, fn, cuts, tracking=False):
    """Fragment after the tags: (fragment, number of cuts before fn); tracking: only the cuts the tracking has too"""
    return int(fragment), sum(1 for at, both in cuts.get(int(fragment), ()) if at <= fn and (both or not tracking))


class ChunkCheck:
    def __init__(self, chunk, saved, machine, chunksize, n_animals, contours=None):
        self.chunk, self.saved, self.machine, self.size, self.n = chunk, saved, machine, chunksize, n_animals
        self.first, self.contours = chunk * chunksize, contours
        self._quick, self._exact, self._match, self._beside, self.unverified = {}, {}, {}, {}, False
        self.off_centre = set()         # (frame, box) matched by exact_match only: the box holds no row's centre
        self.frames = sorted(saved)

    # boxes -> fragments
    def quick(self, fn):
        if fn not in self._quick:
            self._quick[fn] = quick_match(self.saved[fn], self.machine.at(fn))
        return self._quick[fn]

    def exact(self, fn):
        """None when the outlines of the frame cannot be had"""
        if fn not in self._exact:
            rows = self.machine.at(fn)
            yolo = len(rows) and (rows[:, 5] == 1).any()
            contours = [] if yolo else None
            if not yolo and self.contours is not None:
                try:
                    contours = self.contours(fn)
                except LookupError as error:
                    logger.warning("Label check: %s", error)
            self._exact[fn] = exact_match(self.saved[fn], rows, contours) if yolo or contours else None
            self.unverified |= self._exact[fn] is None
        return self._exact[fn]

    def beside(self, fn):
        """[None / gap] per box of a saved frame: for a labelled box no tracked row has its centre in (quick_match leaves it
        without a row), e.g. a box left behind next to its fly, the distance in px from the box to the nearest row"""
        if fn not in self._beside:
            rows = self.machine.at(fn)
            x, y = (rows[:, 1], rows[:, 2]) if len(rows) else (np.zeros(0), np.zeros(0))
            out = []
            for b in self.saved[fn]:
                gap = box_gap(b, x, y)
                out.append(float(gap.min()) if is_label(b) and not (gap == 0).any() and len(gap) else
                           float("inf") if is_label(b) and not len(gap) else None)
            self._beside[fn] = out
        return self._beside[fn]

    def match(self, fn):
        """[row or None] per box: quick_match, and for the labelled boxes holding no row's centre the integration's rule
        (exact_match: the outline covering most of the box, then its row within MAX_DISTANCE). quick_match alone missed a box
        drawn beside its fly and lying on another fly's blob, which the integration gives that fly (FH3 18X chunk 216, box 17 on
        fragment 53 in 3048631-3048633: label 17 on fly 5's fragment from 3049441 to 3053749)."""
        if fn not in self._match:
            matched = list(self.quick(fn))
            # the outlines are read only where a fly is close enough to cover most of the box
            beside = [g is not None and g <= BESIDE_REACH for g in self.beside(fn)]
            if any(beside):
                exact = self.exact(fn)
                if exact is not None:
                    for k, b in enumerate(beside):
                        if b and exact[k] is not None:
                            matched[k] = exact[k]
                            self.off_centre.add((fn, k))
            self._match[fn] = matched
        return self._match[fn]

    def labels_of(self, fn, matched):
        """{piece: label} of a saved frame; a fragment on two boxes: neither"""
        rows, seen = self.machine.at(fn), {}
        for box, k in zip(self.saved[fn], matched):
            if k is None or rows[k, 3] < 0 or not is_label(box):
                continue
            seen.setdefault(piece(rows[k, 3], fn, self.cuts), []).append(int(box["label"]))
        return {p: v[0] for p, v in seen.items() if len(v) == 1}

    def find_labels(self):
        """self.tracks: {piece: [(frame, label)]}, the fragments with two labels looked at with the real outlines"""
        self.cuts = apply_tags(self.saved, self.machine, self.quick)
        tracks = {}
        self.beside_labels = {}         # piece -> {frame: label} given by a box beside its fly (off_centre)
        for fn in self.frames:
            matched = self.match(fn)
            found = self.labels_of(fn, matched)
            for p, label in found.items():
                tracks.setdefault(p, []).append((fn, label))
            rows = self.machine.at(fn)
            for k, box in enumerate(self.saved[fn]):
                if (fn, k) in self.off_centre:
                    p = piece(rows[matched[k], 3], fn, self.cuts)
                    if found.get(p) == int(box["label"]):
                        self.beside_labels.setdefault(p, {})[fn] = int(box["label"])
        self.doubtful_pieces = set()
        for p, found in tracks.items():
            labels = {}
            for fn, label in found:
                labels.setdefault(label, []).append(fn)
            if len(labels) < 2:
                continue
            keep = set()
            for label, frames in labels.items():
                # the frames next to the changes first: that is where boxes are drawn around several flies
                some = frames if len(frames) <= VERIFY else [frames[int(i)] for i in np.linspace(0, len(frames) - 1, VERIFY)]
                for fn in some:
                    matched = self.exact(fn)
                    if matched is None:
                        self.doubtful_pieces.add(p)
                        keep.add(label)
                        break
                    if self.labels_of(fn, matched).get(p) == label:
                        keep.add(label)
                        break
            if len(keep) < len(labels):
                tracks[p] = [(fn, label) for fn, label in found if label in keep]
        self.tracks = {p: v for p, v in tracks.items() if v}

    # what each label's fly would be
    def simulate(self):
        """P (frames, labels, 2): where each label is, saved box > label of the fragment (of the last saved frame before) >
        idtrackerai's identity; source: 2, 1, 0 the same way, -1 nowhere"""
        rows, n = self.machine.rows, self.n
        P = np.full((self.size, n + 1, 2), np.nan)
        source = np.full((self.size, n + 1), -1, np.int8)
        k = (rows[:, 0] - self.first).astype(int)
        fragment, lid = rows[:, 3].astype(int), rows[:, 4].astype(int)
        label = np.zeros(len(rows), int)
        spread = np.zeros(len(rows), bool)
        order = np.argsort(fragment, kind="stable")
        bounds = {}
        sorted_fragments = fragment[order]
        for p, found in self.tracks.items():
            if p[0] not in bounds:
                bounds[p[0]] = order[np.searchsorted(sorted_fragments, p[0]):np.searchsorted(sorted_fragments, p[0], "right")]
            at = bounds[p[0]]
            if p[0] in self.cuts:
                at = at[[piece(p[0], fn, self.cuts) == p for fn in rows[at, 0]]]
            frames, labels = np.array([f for f, _ in found]), np.array([v for _, v in found])
            label[at] = labels[np.maximum(np.searchsorted(frames, rows[at, 0], "right") - 1, 0)]
            spread[at] = True
        for mask, value, kind in ((~spread, lid, 0), (spread, label, 1)):
            ok = mask & (value > 0) & (value <= n)
            ok = np.flatnonzero(ok)[::-1]          # the first row of a frame wins
            P[k[ok], value[ok]] = rows[ok, 1:3]
            source[k[ok], value[ok]] = kind
        for fn in self.frames:
            # rows without identity are dropped from a saved frame, the others keep theirs: as the integration
            for box in self.saved[fn]:
                if is_label(box) and int(box["label"]) <= n:
                    P[fn - self.first, int(box["label"])] = centre(box)
                    source[fn - self.first, int(box["label"])] = 2
        self.P, self.source = P, source
        return P, source

    def exchanges(self):
        """[{frame, before, flies, perm {label: label whose place it took}, own, best, step}] where exchanging the labels
        makes the paths of the flies much shorter"""
        from scipy.optimize import linear_sum_assignment
        P, source = self.P[:, 1:], self.source[:, 1:]
        here = ~np.isnan(P[:, :, 0])
        index = np.where(here, np.arange(self.size)[:, None], -1)
        last = np.maximum.accumulate(index, axis=0)
        before = np.vstack([np.full((1, self.n), -1), last[:-1]])     # last frame each label was seen before this one
        columns = np.arange(self.n)
        valid = here & (before >= 0) & (np.arange(self.size)[:, None] - before <= MAX_GAP)
        Q = P[np.maximum(before, 0), columns]
        step = np.where(valid, np.hypot(*(P - Q).transpose(2, 0, 1)), 0)
        out = []
        for k in np.flatnonzero((step > WEAK_GAIN / 2).sum(1) >= 2):
            who = np.flatnonzero(valid[k])
            D = np.hypot(*(P[k, who][None] - Q[k, who][:, None]).transpose(2, 0, 1))      # [was][is]
            was, now = linear_sum_assignment(D)
            moved = [(i, j) for i, j in zip(was, now) if i != j]
            for cycle in _cycles(moved):
                own = sum(D[i, i] for i, _ in cycle)
                steps = [D[i, j] for i, j in cycle]
                if own - sum(steps) < WEAK_GAIN or sum(steps) > WEAK_RATIO * own:
                    continue
                strong = own - sum(steps) >= MIN_GAIN and sum(steps) <= MAX_RATIO * own
                flies = [int(who[i]) + 1 for i, _ in cycle]
                at = [(before[k, f - 1], k) for f in flies]
                kinds = [(int(source[a, f - 1]), int(source[b, f - 1])) for f, (a, b) in zip(flies, at)]
                # between idtrackerai's own names only: the QC tab's identity swaps, here only the other end of a trade
                own_names = all(a == 0 and b == 0 for a, b in kinds)
                out.append({"frame": self.first + int(k), "before": self.first + int(min(a for a, _ in at)), "flies": sorted(flies),
                            "perm": {int(who[i]) + 1: int(who[j]) + 1 for i, j in cycle}, "own": float(own), "best": float(sum(steps)), "strong": bool(strong), "own_names": own_names,
                            "places": Q[k, [who[i] for i, _ in cycle]],
                            "step": float(max(steps)), "saved_before": all(a > 0 for a, _ in kinds),
                            "saved_after": all(b > 0 for _, b in kinds)})
        return out

    def run(self):
        self.find_labels()
        self.simulate()
        return self.entries(_pair(self.exchanges(), self.back))

    def back(self, e):
        """(first, last) frame of a trade whose other end is not one step: the labels are back where they were some frames
        later, or were already so some frames before (e.g. both boxes on one fly in between); None: it lasts"""
        k, flies = e["frame"] - self.first, list(e["perm"])
        now = [e["perm"][f] for f in flies]
        dist = lambda a, b: float(np.hypot(*(a - b).T).sum())
        same = lambda own, swapped: swapped - own >= MIN_GAIN and own <= MAX_RATIO * swapped
        before = self.P[e["before"] - self.first, flies] if e["before"] == e["frame"] - 1 else e["places"]
        after = self.P[k]
        for j in range(1, RETURN_FRAMES + 1):
            if k + j < self.size and same(dist(before, self.P[k + j, flies]), dist(before, self.P[k + j, now])):
                return e["frame"], e["frame"] + j - 1
            if k - 1 - j >= 0 and same(dist(self.P[k - 1 - j, flies], after[flies]), dist(self.P[k - 1 - j, flies], after[now])):
                return e["frame"] - j, e["frame"] - 1
        return None

    def extent(self, p):
        rows = self.machine.rows
        frames = rows[rows[:, 3] == p[0], 0]
        frames = [int(f) for f in frames if p[0] not in self.cuts or piece(p[0], f, self.cuts) == p]
        return frames[0], frames[-1]

    def entries(self, exchanges):
        end = self.first + self.size - 1
        tracked = int(self.machine.rows[-1, 0])
        doubles = {}
        for p, found in self.tracks.items():
            labels = sorted({label for _, label in found})
            if len(labels) > 1:
                changes = [(a, b) for a, b in zip(found, found[1:]) if a[1] != b[1]]
                doubles[p] = {"labels": labels, "changes": changes, "extent": self.extent(p), "found": found}
        beside = self.beside_entries(doubles, tracked)
        explained = {p for e in beside for p in e.pop("pieces")}
        out, used = list(beside), set(explained)
        for x in exchanges:
            first, until = x["frame"], x["until"] if x["until"] is not None else end
            mine = [p for p, d in doubles.items() if set(d["labels"]) <= set(x["flies"])
                    and any(b[0] == first or a[0] < first <= b[0] or (x["until"] is not None and a[0] <= until + 1 <= b[0])
                            for a, b in d["changes"])]
            if mine and set(mine) <= explained:
                continue            # the labels a box beside its fly gave that fragment: the `beside` entry says it
            used.update(mine)
            reach = [doubles[p]["extent"] for p in mine]
            lo, hi = min([first] + [a for a, _ in reach]), max([until] + [b for _, b in reach])
            out.append(self.entry("exchange", x["flies"], first, until, lo, hi, tracked, x["doubtful"],
                                  fragments=[self.fragment_entry(p, doubles[p]) for p in mine], undone=x["until"] is not None,
                                  before=x["before"], saved_after=x["saved_after"], saved_before=x["saved_before"],
                                  own=round(x["own"]), best=round(x["best"])))
        for p, d in doubles.items():
            if p in used:
                continue
            at = d["changes"][0][1][0]
            lo, hi = d["extent"]
            out.append(self.entry("double", d["labels"], at, d["changes"][-1][1][0], lo, hi, tracked, p in self.doubtful_pieces,
                                  fragments=[self.fragment_entry(p, d)], before=d["changes"][0][0][0]))
        out += self.same_place(end, tracked, out)
        out += self.empty_boxes(tracked, out)
        return out

    def empty_boxes(self, tracked, others):
        """Labelled boxes holding no tracked fly while a tracked fly without box is next to them (EMPTY_NEAR): a box left
        behind by its fly (the integration adds it as a fly of its own there, the fly beside it keeps idtrackerai's name).
        Not a box drawn where idtrackerai saw no fly (every detection boxed), nor one the integration matches to that fly."""
        found = {}
        for fn in self.frames:
            beside = [g is not None for g in self.beside(fn)]
            if not any(beside):
                continue
            rows, boxes = self.machine.at(fn), self.saved[fn]
            if not len(rows):
                continue
            x, y = rows[:, 1], rows[:, 2]
            labelled = [b for b in boxes if is_label(b)]
            boxed = np.zeros(len(rows), bool)
            for b in labelled:
                boxed |= (x >= b["x0"]) & (x <= b["x1"]) & (y >= b["y0"]) & (y <= b["y1"])
            matched = self.match(fn)
            for k, b in enumerate(boxes):
                if not beside[k]:
                    continue
                gap = box_gap(b, x, y)
                near = ~boxed & (gap <= EMPTY_NEAR)
                if matched[k] is not None:
                    near[matched[k]] = False
                if near.any():
                    found.setdefault(int(b["label"]), []).append((fn, centre(b)))
        runs = []
        for label, hits in found.items():
            frames = np.array([fn for fn, _ in hits])
            for run in np.split(np.arange(len(hits)), np.flatnonzero(np.diff(frames) > 5) + 1):
                a, b = int(frames[run[0]]), int(frames[run[-1]])
                if len(run) < EMPTY_MIN_FRAMES:
                    continue
                if any(label in e["flies"] and e["first"] <= b and e["last"] >= a and e["kind"] in ("beside", "same_place")
                       and (e["kind"] != "beside" or (e["beside"][0] <= b + 5 and e["beside"][1] >= a - 5)) for e in others):
                    continue
                runs.append({"flies": [label], "a": a, "b": b, "at": np.array(hits[run[0]][1]), "n": len(run)})
        # boxes of several flies left at one place at the same time: one entry
        merged = []
        for r in sorted(runs, key=lambda r: (r["a"], r["flies"])):
            m = next((m for m in merged if m["a"] <= r["b"] and r["a"] <= m["b"] and np.hypot(*(m["at"] - r["at"])) <= 2 * EMPTY_NEAR), None)
            if m is None:
                merged.append(r)
            else:
                m["flies"] += r["flies"]
                m["a"], m["b"], m["n"] = min(m["a"], r["a"]), max(m["b"], r["b"]), max(m["n"], r["n"])
        return [self.entry("empty_box", sorted(m["flies"]), m["a"], m["b"], m["a"], m["b"], tracked, False, before=m["a"] - 1,
                           frames_found=m["n"]) for m in merged]

    def beside_entries(self, doubles, tracked):
        """Fragments with two labels where one of them comes only from boxes beside their fly: the box holds no row's
        centre but covers most of this fly's blob, so the integration gives this fly that name too (and its own fly loses
        it). One entry per such label and run of frames, its scene those frames: where the box is to be moved."""
        out = []
        for p, d in doubles.items():
            given = self.beside_labels.get(p, {})
            centred = {label for fn, label in d["found"] if given.get(fn) != label}
            for label in sorted(set(given.values()) - centred):
                frames = sorted(fn for fn, v in given.items() if v == label)
                for run in np.split(np.array(frames), np.flatnonzero(np.diff(frames) > 5) + 1):
                    a, b = int(run[0]), int(run[-1])
                    lo, hi = d["extent"]
                    others = [v for v in d["labels"] if v != label]
                    out.append(self.entry("beside", [label] + others, a, b, lo, hi, tracked, False,
                                          fragments=[self.fragment_entry(p, d)], before=a - 1, box=label, beside=[a, b],
                                          pieces=[p]))
        return out

    def fragment_entry(self, p, d):
        runs = []
        for fn, label in d["found"]:
            if runs and runs[-1][2] == label:
                runs[-1][1] = fn
                runs[-1][3] += 1
            else:
                runs.append([fn, fn, label, 1])
        return {"fragment": p[0], "piece": p[1], "first": d["extent"][0], "last": d["extent"][1], "runs": runs[:20]}

    def same_place(self, end, tracked, others):
        """Saved frames with two labelled boxes on the same fly (the fly of the other label has none)"""
        found = {}
        for fn in self.frames:
            boxes = [b for b in self.saved[fn] if is_label(b)]
            for i, a in enumerate(boxes):
                for b in boxes[i + 1:]:
                    w = min(a["x1"], b["x1"]) - max(a["x0"], b["x0"])
                    h = min(a["y1"], b["y1"]) - max(a["y0"], b["y0"])
                    if w <= 0 or h <= 0:
                        continue
                    area = [(q["x1"] - q["x0"]) * (q["y1"] - q["y0"]) for q in (a, b)]
                    if w * h / (sum(area) - w * h) >= SAME_PLACE:
                        found.setdefault(tuple(sorted((int(a["label"]), int(b["label"])))), []).append(fn)
        out = []
        for flies, frames in found.items():
            for run in np.split(np.array(frames), np.flatnonzero(np.diff(frames) > 5) + 1):
                a, b = int(run[0]), int(run[-1])
                if not any(e["flies"] == list(flies) and e["first"] <= b and e["last"] >= a for e in others):
                    # the flies may really be on top of each other for a moment: their own rows say so
                    rows = self.machine.at(a)
                    out.append(self.entry("same_place", list(flies), a, b, a, b, tracked, len(rows) < self.n, before=a))
        return out

    def entry(self, kind, flies, frame, until, first, last, tracked, doubtful, fragments=(), **more):
        """first..last: the frames whose names are wrong after Integrate; later: the chunk's last frame is one of them"""
        later = last >= tracked
        length = last - first + 1
        effect = "later" if later else "chunk" if length > FEW else "few"
        e = {"kind": kind, "chunk": self.chunk, "flies": [int(f) for f in flies], "frame": int(frame), "until": int(until),
             "first": int(first), "last": int(last), "frames": int(length), "effect": effect, "doubtful": bool(doubtful),
             "fragments": list(fragments), **more}
        e["sig"] = self.signature(e)
        return e

    def signature(self, e):
        """Of the saved boxes of those flies from the frame before to the end of the effect: "fine" holds while they stay"""
        flies = {str(f) for f in e["flies"]}
        lo, hi = min(e["before"], e["first"]), e["last"]
        digest = hashlib.sha1(f"{e['kind']} {e['chunk']} {e['flies']} {e['frame']}".encode())
        for fn in self.frames:
            if lo <= fn <= hi:
                digest.update(repr((fn, sorted((b["label"], b["x0"], b["y0"], b["x1"], b["y1"]) for b in self.saved[fn]
                                               if b["label"] in flies or b["label"] in ("FMB", "NEW-FRAGMENT")))).encode())
        return digest.hexdigest()[:20]


def _cycles(moved):
    """The pairs (was, now) of an assignment as closed cycles"""
    step, out = dict(moved), []
    while step:
        start = next(iter(step))
        cycle, i = [], start
        while i in step:
            j = step.pop(i)
            cycle.append((i, j))
            i = j
        if i == start:
            out.append(cycle)
    return out


def _pair(events, back=None):
    """Exchanges that are undone by a later one of the same flies become one with `until`, its last frame; until None: to the
    end of the chunk. The weak ones only close a strong one nearby; back(event): see ChunkCheck.back."""
    for e in events:
        e["doubtful"], e["until"], e["listed"] = e["best"] > SURE_RATIO * e["own"] or e["step"] > SURE_STEP, None, not e["own_names"]
    strong = [e for e in events if e["strong"]]
    out, open_ = [], []

    def close(start, stop):
        start["until"] = stop["frame"] - 1
        start["listed"] = start["listed"] or stop["listed"]
        # a short trade undone at once is no jump, however the flies moved at one of its ends
        start["doubtful"] = start["doubtful"] and stop["doubtful"]
        for key in ("own", "best"):
            start[key] = max(start, stop, key=lambda e: e["own"] - e["best"])[key]

    for e in strong:
        inverse = {b: a for a, b in e["perm"].items()}
        match = next((o for o in reversed(open_) if o["perm"] == inverse), None)
        if match is not None:
            open_.remove(match)
            close(match, e)
        else:
            out.append(e)
            open_.append(e)
    weak = [e for e in events if not e["strong"]]
    for e in open_:
        inverse = {b: a for a, b in e["perm"].items()}
        near = [w for w in weak if w["perm"] == inverse and 0 < abs(w["frame"] - e["frame"]) <= WEAK_FRAMES]
        if near:
            w = min(near, key=lambda w: abs(w["frame"] - e["frame"]))
            weak.remove(w)
            start, stop = (w, e) if w["frame"] < e["frame"] else (e, w)
            out[next(i for i, o in enumerate(out) if o is e)] = start
            close(start, stop)
            start["doubtful"] = e["doubtful"]
        elif back is not None:
            found = back(e)
            if found is not None:
                e["before"] = min(e["before"], found[0] - 1)
                e["frame"], e["until"] = found
    return sorted((e for e in out if e["listed"]), key=lambda e: e["frame"])


# ---- a whole experiment ---------------------------------------------------------------------------------------------

ORDER = {"later": 0, "chunk": 1, "few": 2}


def sort_entries(entries):
    return sorted(entries, key=lambda e: (e["doubtful"], ORDER[e["effect"]], -e["frames"], e["frame"]))


def digest_boxes(saved):
    digest = hashlib.sha1()
    for fn in sorted(saved):
        digest.update(repr((fn, [(b["label"], b["x0"], b["y0"], b["x1"], b["y1"]) for b in saved[fn]])).encode())
    return digest.hexdigest()


def database_stamp(dbfile, chunksize, n_animals):
    stat = os.stat(dbfile)
    return [VERSION, stat.st_size, stat.st_mtime, chunksize, n_animals]


def read_saved(sidecar, chunksize):
    """{chunk: {frame: boxes}} of the sidecar, read in one go"""
    con = sqlite3.connect(f"file:{sidecar}?mode=ro", uri=True, timeout=30)
    try:
        saved = read_boxes(con)
        frames = [r[0] for r in con.execute("SELECT frame_number FROM frames")]
    finally:
        con.close()
    out = {}
    for fn in frames:
        out.setdefault(fn // chunksize, {})[fn] = saved.get(fn, [])
    return out


def check_chunk(dbfile, chunk, saved, chunksize, n_animals, contours):
    """Entries of one chunk, as kept"""
    con = sqlite3.connect(f"file:{dbfile}?mode=ro", uri=True, timeout=30)
    try:
        first = chunk * chunksize
        rows = read_machine(con, first, first + chunksize - 1)
    finally:
        con.close()
    out = {"digest": digest_boxes(saved), "entries": []}
    if not len(rows):
        return {**out, "untracked": True}
    one = ChunkCheck(chunk, saved, Machine(rows, first, chunksize), chunksize, n_animals, contours)
    out["entries"] = one.run()
    if one.unverified:
        out["unverified"] = True
    return out


_worker = {}


def _init_worker(source, chunksize, parent):
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    import cv2
    from idtrackerai_validator_server.blob_halves import file_contours
    cv2.setNumThreads(1)
    _worker["contours"] = file_contours(source["basedir"], source["experiment"], chunksize, source["config"])

    def leave():                  # left behind by a server that was killed
        while os.getppid() == parent:
            time.sleep(5)
        os._exit(1)
    if os.name != "nt":
        threading.Thread(target=leave, daemon=True).start()


def _work(args):
    return check_chunk(*args, _worker["contours"])


def check(dbfile, sidecar, chunksize, n_animals, contours=None, kept=None, progress=None, source=None):
    """{chunks: {chunk: {digest, entries}}, ...}: kept = a former result's chunks, used where the saved boxes are the same.
    source (basedir, experiment, config): more than IN_PROCESS chunks are done by WORKERS processes (in the server's own,
    another job reading rows makes it many times slower). Raises when something cannot be read: no result is not a clean one."""
    started = time.time()
    by_chunk = read_saved(sidecar, chunksize)
    chunks = {str(c): old for c, saved in by_chunk.items() for old in [(kept or {}).get(str(c))]
              if old is not None and old["digest"] == digest_boxes(saved) and not old.get("unverified")}
    tasks = [(dbfile, c, by_chunk[c], chunksize, n_animals) for c in sorted(by_chunk) if str(c) not in chunks]

    def done(task, result):
        chunks[str(task[1])] = result
        if progress is not None:
            progress(1 - (len(by_chunk) - len(chunks)) / len(tasks))

    if source is None or len(tasks) <= IN_PROCESS:
        if source is not None:
            from idtrackerai_validator_server.blob_halves import file_contours
            contours = file_contours(source["basedir"], source["experiment"], chunksize, source["config"])
        for task in tasks:
            done(task, check_chunk(*task, contours))
    else:
        context = multiprocessing.get_context("spawn")       # the server has threads: no fork
        with ProcessPoolExecutor(WORKERS, context, _init_worker, (source, chunksize, os.getpid())) as pool:
            futures = {pool.submit(_work, task): task for task in tasks}
            try:
                for future in as_completed(futures):
                    done(futures[future], future.result())
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)
                raise
    return {"chunks": chunks, "made": len(tasks), "seconds": round(time.time() - started, 1),
            "saved_frames": sum(map(len, by_chunk.values())), "checked": time.time()}


# ---- what is kept: results per experiment (memory and disk), findings marked as fine --------------------------------

_results = {}              # flat name -> {stamp, chunks, checked, seconds}
_running = {}              # flat name -> job id
_lock = threading.Lock()
_fine_lock = threading.Lock()
_start_lock = threading.Lock()


def _cache_path(flat):
    return os.path.join(CACHE_DIR, f"{flat}.json")


def _write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp, "w") as handle:
        json.dump(data, handle)
    os.replace(tmp, path)


def kept_result(flat, stamp):
    """The last result of the experiment if it was made from this database, else None"""
    with _lock:
        result = _results.get(flat)
    if result is None:
        try:
            with open(_cache_path(flat)) as handle:
                result = json.load(handle)
        except (OSError, ValueError):
            return None
    return result if result.get("stamp") == stamp else None


def keep_result(flat, result):
    with _lock:
        _results[flat] = result
    try:
        _write_json(_cache_path(flat), result)
    except OSError as error:
        logger.warning("Label check of %s not kept on disk: %s", flat, error)


def _last(flat):
    """The last result of the experiment whatever its database (memory, else the cache file), or None"""
    with _lock:
        result = _results.get(flat)
    if result is not None:
        return result
    path = _cache_path(flat)
    try:
        stat = os.stat(path)
    except OSError:
        return None
    key = (stat.st_mtime_ns, stat.st_size)
    if _disk.get(flat, (None,))[0] != key:
        try:
            with open(path) as handle:
                _disk[flat] = (key, json.load(handle))
        except (OSError, ValueError):
            return None
    return _disk[flat][1]


_disk = {}                 # flat name -> ((mtime_ns, size), result) of the cache file


def _matches(result, dbfile):
    """Was the result made from this database as it is now (and by this VERSION of the check)?"""
    stamp = result.get("stamp") or []
    try:
        stat = os.stat(dbfile)
    except OSError:
        return False
    return len(stamp) == 5 and stamp[:3] == [VERSION, stat.st_size, stat.st_mtime]


def last_summary(flat, dbfile):
    """For the Annotate tab's Send problems to annotators: the last Check labels of the experiment, {checked,
    n (findings not marked fine), database_changed} or None when it never ran. Reads no saved boxes (cheap)"""
    result = _last(flat)
    if result is None:
        return None
    fine = read_fine(flat)
    n = sum(1 for c in result["chunks"].values() for e in c["entries"] if e["sig"] not in fine)
    return {"checked": result.get("checked"), "n": n, "database_changed": not _matches(result, dbfile)}


def last_findings(flat, dbfile, basedir):
    """The findings of the last Check labels of the experiment, as the Drive exchange sends them to the annotators
    (exchange_problems.py): {checked, current (made from exactly the boxes saved now), saved_frames, chunks,
    entries (payload's, those marked fine left out)}; None when it never ran or the database changed since (its
    findings point at fragments of another tracking)"""
    result = _last(flat)
    if result is None or not _matches(result, dbfile):
        return None
    chunksize, n_animals = result["stamp"][3], result["stamp"][4]
    sidecar = sidecar_path(basedir)
    try:
        current = os.path.exists(sidecar) and is_current(result, read_saved(sidecar, chunksize))
    except (sqlite3.Error, OSError) as problem:
        logger.warning("Saved boxes of %s not read: %s", flat, problem)
        current = False
    shown = payload({"experiment": flat, "dbfile": dbfile, "basedir": basedir, "n_animals": n_animals}, result)
    keep = ("sig", "kind", "chunk", "flies", "frame", "until", "first", "last", "before", "effect", "doubtful", "what", "reach", "clock")
    return {"checked": shown["checked"], "current": bool(current), "saved_frames": shown["saved_frames"], "chunks": shown["chunks"],
            "entries": [{k: e[k] for k in keep} for e in shown["entries"] if not e["fine"]]}


def is_current(result, by_chunk):
    """Was this result made from exactly these saved boxes? Their content is compared, never a time"""
    chunks = result["chunks"]
    return set(chunks) == {str(c) for c in by_chunk} and all(chunks[str(c)]["digest"] == digest_boxes(v) for c, v in by_chunk.items())


def read_fine(flat):
    """{sig: {by, at, text}} of the findings people marked as fine in the experiment"""
    try:
        with open(FINE_FILE) as handle:
            return json.load(handle).get(flat, {})
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as error:
        logger.warning("%s cannot be read: %s", FINE_FILE, error)     # then nothing is hidden
        return {}


def write_fine(flat, sig, value):
    """value None: no longer fine. A file that cannot be read is not written over (raises)"""
    with _fine_lock:
        try:
            with open(FINE_FILE) as handle:
                data = json.load(handle)
        except FileNotFoundError:
            data = {}
        mine = data.setdefault(flat, {})
        if value is None:
            mine.pop(sig, None)
        else:
            mine[sig] = value
        if not mine:
            del data[flat]
        _write_json(FINE_FILE, data)


# ---- in words -------------------------------------------------------------------------------------------------------

def _and(names):
    names = [str(n) for n in names]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def duration(seconds):
    if seconds is None:
        return None
    if seconds < 1:
        return "under 1 s"
    return f"{seconds:.0f} s" if seconds < 90 else f"{seconds / 60:.0f} min"


def describe(e, seconds=None):
    """(what is wrong, how far it goes) of an entry"""
    flies = _and(e["flies"])
    n = lambda k: f"{k:,} frame" + ("" if k == 1 else "s")
    if e["kind"] == "exchange":
        pair = len(e["flies"]) == 2
        what = f"Flies {flies} " + ("swap labels" if pair else "have their labels mixed up") + f" at frame {e['frame']:,}: "
        what += "each label jumps to where the other fly was. " if pair else "the labels jump from fly to fly. "
        if e["undone"]:
            what += f"They are back after frame {e['until']:,}."
        else:
            what += "They do not change back in this chunk, so the labels before or after that frame are on the wrong flies."
        if not e["saved_after"]:
            what += " From there on the names are idtrackerai's own: nobody saved these flies' tracks there."
        if e["fragments"]:
            what += " Integrate also takes the labels of " + _and([f"fragment f{f['fragment']}" for f in e["fragments"]]) \
                    + " from both sides and puts both names on the same fly."
    elif e["kind"] == "double":
        f = e["fragments"][0]
        runs = "; ".join(f"{label} in " + (f"{a:,}" if a == b else f"{a:,}–{b:,}") for a, b, label, _ in f["runs"][:4])
        what = (f"One fly has the labels {flies}: idtrackerai's fragment f{f['fragment']} is the same fly from frame {f['first']:,} to "
                f"{f['last']:,}, and its saved boxes say {runs}{' …' if len(f['runs']) > 4 else ''}. Integrate puts every one of these names "
                "on it, and the other fly loses its own there.")
    elif e["kind"] == "beside":
        f = e["fragments"][0]
        a, b = e["beside"]
        others = _and([v for v in e["flies"] if v != e["box"]])
        where = f"frame {a:,}" if a == b else f"frames {a:,}–{b:,}"
        what = (f"The box of fly {e['box']} in {where} is beside its fly: no tracked fly has its centre in it, but it covers "
                f"most of another fly, idtrackerai's fragment f{f['fragment']} (frames {f['first']:,} to {f['last']:,}, "
                f"saved as {others} elsewhere). Integrate gives that fly the name {e['box']} too, and fly {e['box']} loses "
                f"its own. Move the box onto fly {e['box']}, or delete it if the fly is not there.")
    elif e["kind"] == "empty_box":
        where = f"frame {e['frame']:,}" if e["frame"] == e["until"] else f"frames {e['frame']:,}–{e['until']:,}"
        one = len(e["flies"]) == 1
        what = (f"The box{'' if one else 'es'} of fl{'y' if one else 'ies'} {flies} hold{'s' if one else ''} no tracked fly in "
                f"{where}, while a tracked fly next to {'it' if one else 'them'} has no box: "
                f"{'the box may have been' if one else 'they may have been'} left behind. Integrate adds "
                f"{'it as a fly of its own' if one else 'each as a fly of its own'} there and the fly beside keeps "
                f"idtrackerai's name. Move {'the box onto its fly' if one else 'the boxes onto their flies'}.")
    else:
        what = f"The boxes of flies {flies} are on the same fly; the other one has no box."
    length = n(e["frames"]) + (f" ({duration(seconds)})" if seconds is not None else "")
    if e["effect"] == "later":
        reach = f"to the end of the chunk and on into the later chunks, until something else corrects it ({length} in this chunk)"
    elif e["effect"] == "chunk":
        reach = f"{length}, inside this chunk"
    else:
        reach = f"a few frames: {length}" if e["frames"] > 1 else "1 frame"
    return what, reach


def why_doubtful(e):
    if not e["doubtful"]:
        return None
    if e["kind"] == "exchange":
        return "the flies move about as far as they are apart here, so it may be a real jump"
    if e["kind"] == "double":
        return "the image could not be read to check which fly the boxes are on"
    return "the tracking sees one fly less here: they may really be on top of each other"


# ---- routes ---------------------------------------------------------------------------------------------------------

_ranges = {}


def chunk_range(basedir, dbfile, n_animals, start_zt, end_zt):
    """(first, last) chunk of the ZT range, with the functions integrate-human-annotations uses"""
    key = (dbfile, os.stat(dbfile).st_mtime, start_zt, end_zt)     # the metadata's reference_hour may be edited
    if key not in _ranges:
        from flyhostel.utils.utils import get_chunk_range_from_zt, load_reference_hour
        zt0 = load_reference_hour(dbfile, 0 if n_animals == 1 else 1)
        _ranges[key] = tuple(int(c) for c in get_chunk_range_from_zt(basedir, zt0, start_zt=start_zt, end_zt=end_zt))
    return _ranges[key]


def payload(state, result, start_zt=None, end_zt=None):
    """What the client shows: every entry in words, worst first, with fine / inside the range"""
    from idtrackerai_validator_server.box_annotations import _clocks
    flat = to_flat(state["experiment"])
    entries = sort_entries([e for c in result["chunks"].values() for e in c["entries"]])
    fine = read_fine(flat) if entries else {}
    clocks = _clocks(state["dbfile"], [f for e in entries for f in (e["frame"], e["first"], e["last"])]) if entries else {}
    chunks, range_error = None, None
    if start_zt is not None or end_zt is not None:
        try:
            chunks = chunk_range(state["basedir"], state["dbfile"], state["n_animals"], start_zt, end_zt)
        except Exception as error:       # then every entry counts as inside
            logger.warning("Chunks of ZT %s-%s: %s", start_zt, end_zt, error)
            range_error = str(error) or type(error).__name__
    out = []
    for e in entries:
        a, b = clocks.get(e["first"]), clocks.get(e["last"])
        what, reach = describe(e, b - a if a is not None and b is not None and e["frames"] > 1 else None)
        out.append({"sig": e["sig"], "kind": e["kind"], "chunk": e["chunk"], "flies": e["flies"], "frame": e["frame"], "until": e["until"],
                    "first": e["first"], "last": e["last"], "before": e["before"], "effect": e["effect"], "doubtful": why_doubtful(e),
                    "what": what, "reach": reach, "clock": clocks.get(e["frame"]), "fine": fine.get(e["sig"]),
                    "inside": chunks is None or chunks[0] <= e["chunk"] <= chunks[1]})
    return {"experiment": flat, "entries": out, "chunks": len(result["chunks"]), "saved_frames": result["saved_frames"],
            "untracked": sorted(int(c) for c, v in result["chunks"].items() if v.get("untracked")),
            "range": list(chunks) if chunks else None, "range_error": range_error, "checked": result["checked"], "seconds": result["seconds"]}


def register_label_check(app, get_state):
    from flask import jsonify, request
    from idtrackerai_validator_server.box_annotations import _author, _running_job
    from idtrackerai_validator_server.exchange_bundle import bundle_info
    from idtrackerai_validator_server.jobs import start_job

    def loaded(body):
        state = get_state()
        if state is None:
            return None, (jsonify({"error": "load an experiment with a tracking database"}), 400)
        asked = body.get("experiment")
        if asked and to_flat(asked) != to_flat(state["experiment"]):
            return None, (jsonify({"error": f"{asked} is no longer the loaded experiment"}), 409)
        return state, None

    @app.route("/api/annotate/label_check", methods=["POST"])
    def label_check():
        """{experiment, start_zt, end_zt, force}: 200 {result} when the boxes saved now have been checked, else 202 {job}
        checking them (ask again when it ends: what was saved meanwhile is then checked too)."""
        body = request.get_json(silent=True) or {}
        state, error = loaded(body)
        if error:
            return error
        if bundle_info(state["basedir"]) is not None:
            return jsonify({"error": "this is a minimal bundle from Drive: it has the tracking of its scenes only. The check runs where the "
                                     "whole experiment is, before Integrate"}), 400
        try:
            zt = [None if body.get(k) in (None, "") else float(body[k]) for k in ("start_zt", "end_zt")]
        except (TypeError, ValueError):
            return jsonify({"error": "start_zt and end_zt are hours"}), 400
        flat, dbfile, sidecar = to_flat(state["experiment"]), state["dbfile"], sidecar_path(state["basedir"])
        chunksize, n_animals = state["chunksize"], state["n_animals"]
        if not os.path.exists(sidecar):
            return jsonify({"error": "no saved frames in this experiment"}), 400
        stamp = database_stamp(dbfile, chunksize, n_animals)
        with _start_lock:
            running = _running_job(_running.get(flat))
            if running is not None:
                return jsonify({"job": running}), 202
            kept = None if body.get("force") else kept_result(flat, stamp)
            try:
                current = kept is not None and is_current(kept, read_saved(sidecar, chunksize))
            except (sqlite3.Error, OSError) as problem:
                return jsonify({"error": f"the saved boxes cannot be read: {problem}"}), 500
            if current:
                return jsonify({"result": payload(state, kept, *zt)})
            source = {"basedir": state["basedir"], "experiment": state["experiment"], "config": state["config"]}

            def work(job):
                job.update(0, status="running")
                try:
                    result = check(dbfile, sidecar, chunksize, n_animals, kept=kept["chunks"] if kept else None,
                                   progress=lambda p: job.update(0, progress=min(p, 0.99)), source=source)
                except Exception as error:
                    job.update(0, status="failed", error=str(error))
                    raise
                keep_result(flat, {"stamp": stamp, **result})
                job.result = {"entries": sum(len(c["entries"]) for c in result["chunks"].values()), "checked_chunks": result["made"]}
                job.update(0, status="done", progress=1.0)

            job = start_job(f"Check the saved labels of {flat}", [flat], work)
            _running[flat] = job.id
        return jsonify({"job": job.to_dict()}), 202

    @app.route("/api/annotate/label_check/fine", methods=["POST"])
    def label_check_fine():
        """{experiment, sig, fine}: a finding is fine (hidden until the boxes there change) / is not. `sigs` for several (a scene
        of the video of doubtful scenes, conflict_video.py)"""
        body = request.get_json(silent=True) or {}
        state, error = loaded(body)
        if error:
            return error
        sig = body.get("sig")
        sigs = body.get("sigs") if sig is None else [sig]
        if not isinstance(sigs, list) or not sigs or not all(isinstance(s, str) and s for s in sigs):
            return jsonify({"error": "sig missing"}), 400
        flat = to_flat(state["experiment"])
        value = {"by": _author(), "at": time.time()} if body.get("fine", True) else None
        try:
            for s in sigs:
                write_fine(flat, s, value)
        except (OSError, ValueError) as problem:
            return jsonify({"error": f"could not write {FINE_FILE}: {problem}"}), 500
        return jsonify({"sig": sig, "fine": value})
