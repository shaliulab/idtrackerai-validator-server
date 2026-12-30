"""Annotate tab: saved boxes left behind by their flies, and their repair from two frames a person checked.

"Copy region forward" (and other copies) puts the same rectangles in many frames. When a fly walks off meanwhile, its box
stays where it was, empty, for the rest of the copy, while the tracker has the fly somewhere else, without a label. These
stretches took ~20 of the 89 minutes of annotating FlyHostel1_12X_2026-12-18_17-00-00, one frame at a time.

find(): the stretches of a chunk. A box is *left behind* (stale) in a saved frame when its rectangle is the same in at
least REPEAT_FRAMES saved frames in a row, it holds no detection of its own, and the tracker has every fly of the group
detected apart in that frame (else the box may well be where a fly nobody detected sits). The flies concerned are then the
detections without a label. A stretch follows each of them by its idtrackerai fragment and goes on only while all of them
are safe to follow (`Chunk.why_not`): the fragment is there, no other detection within NEAR_PX, no jump over STEP_PX, no blob
as big as two flies, no tag of a person on it. So it stops at splits and collisions, and at a complete saved frame that
names the flies otherwise. It never leaves the chunk (fragments and local identities are the chunk's).

The two *ends* of a stretch are the frames a person checks: the nearest saved frame before / after it in which each fly
concerned has its own labelled box ("saved"); without one, the first / last frame of the stretch itself, its flies named as
in the other end ("followed") or, when neither end has one, by the nearest left-behind box ("guess").

plan(): what the repair would write, nothing written: with the names the person confirmed at both ends (they must be the
same, else ValueError), in every saved frame between them the boxes left behind go to their fly's detection: onto the
unlabelled box that is there (its rectangle kept), else a new box of the size of the fly's nearest box. Everything else stays
as saved: boxes on their own detection, labels / tags / unlabelled boxes of other flies, frames not saved. A box of a fly
concerned that is on another fly, or was drawn or moved by hand in that frame only (not a copy), stays too, and the frame
says so in `skipped`: no fly loses a name it had.

Nothing is written before the person accepts the preview (apply(): the boxes it was made from must still be the saved ones);
the whole repair is one batch, undone in one step (box_annotations.write_frames / undo_tracking, kind "repair")."""
import hashlib
import json
import logging
import math
import threading
import time

import numpy as np

from idtrackerai_validator_server import box_annotations as ba
from idtrackerai_validator_server import continuity, tracking_rows
from idtrackerai_validator_server.experiments import to_flat

logger = logging.getLogger(__name__)

REPEAT_FRAMES = 3      # saved frames in a row with the same rectangle: a copy
SAME_PX = 0.5          # each side of the rectangle, at most
NEAR_PX = 35           # another detection nearer than this: the fragments may have changed flies there
STEP_PX = 25           # a fly moving more from one frame to the next: the same
MERGED = continuity.RunV2.MERGE_RATIO    # x the median area of the frame's blobs: two flies in one
MIN_FRAMES = 5         # frames with boxes left behind: fewer are as fast by hand
REACH = 500            # frames, from the boxes left behind to the saved frame checked before / after them, at most (~10 s)
SCAN_S = 1.0           # s of one GET /api/annotate/stale_boxes (the client asks again from `next`)
SIZE = 80.0            # px, side of a new box when no box of the frame says better


def _centre(b):
    return (b["x0"] + b["x1"]) / 2, (b["y0"] + b["y1"]) / 2


def _is_label(b):
    return str(b.get("label") or "").isdigit()


def _same(a, b):
    return all(abs(a[k] - b[k]) <= SAME_PX for k in ("x0", "y0", "x1", "y1"))


class View:
    """What the boxes of a saved frame say of its detections (rows: (x, y, local identity, fragment, area), second
    detections left out). own: {label: row index}, each labelled box with the detection inside it nearest its centre, one
    to one; box: {label: box index}; loose: labels whose box has none; free: rows without a labelled box."""

    def __init__(self, boxes, rows):
        self.boxes, self.rows = boxes, rows
        self.box = {b["label"]: i for i, b in enumerate(boxes) if _is_label(b)}
        self.own = self._match(sorted(self.box.values()), range(len(rows)))
        self.own = {boxes[i]["label"]: j for i, j in self.own.items()}
        self.loose = [label for label in self.box if label not in self.own]
        taken = set(self.own.values())
        self.free = [j for j in range(len(rows)) if j not in taken]
        self.label_of = {j: label for label, j in self.own.items()}

    def _match(self, indices, rows):
        """{box index: row index}: the row a box is linked to by its fragment (half of a merged blob), else inside it"""
        linked = {i: j for i, j in continuity.linked_rows(self.boxes, self.rows).items() if i in indices and j in rows}
        pairs, out, used = [], dict(linked), set(linked.values())
        for i in indices:
            b = self.boxes[i]
            cx, cy = _centre(b)
            for j in rows:
                x, y = self.rows[j][:2]
                if b["x0"] <= x <= b["x1"] and b["y0"] <= y <= b["y1"]:
                    pairs.append(((x - cx) ** 2 + (y - cy) ** 2, i, j))
        for _, i, j in sorted(pairs):
            if i not in out and j not in used:
                out[i] = j
                used.add(j)
        return out

    def blank_on(self, j):
        """Index of the unlabelled box on row j (nearest centre), or None"""
        x, y = self.rows[j][:2]
        found = [((x - _centre(b)[0]) ** 2 + (y - _centre(b)[1]) ** 2, i) for i, b in enumerate(self.boxes)
                 if not (b.get("label") or "") and b["x0"] <= x <= b["x1"] and b["y0"] <= y <= b["y1"]]
        return min(found)[1] if found else None


class Chunk:
    """The saved frames of a chunk and its tracking. saved: {frame: [box]}; rows_between(first, last) -> {frame: [rows
    (x, y, local identity, fragment, area)]} (all the detections); size: (width, height) of the frames."""

    def __init__(self, saved, rows_between, first, last, n_animals, size=None):
        self.saved, self.first, self.last, self.n, self.size = saved, first, last, n_animals, size or (math.inf, math.inf)
        self._read, self._rows, self._views = rows_between, {}, {}
        self.repeats = repeated(saved)

    def rows(self, fn):
        if fn not in self._rows:
            a = max(self.first, fn - fn % 200)
            b = min(self.last, a - a % 200 + 199)
            got = self._read(a, b)
            for k in range(a, b + 1):
                self._rows[k] = continuity.without_twins(got.get(k, []))
        return self._rows[fn]

    def view(self, fn):
        if fn not in self._views:
            self._views[fn] = View(self.saved[fn], self.rows(fn))
        return self._views[fn]

    def row_of(self, fragment, fn):
        if not self.first <= fn <= self.last:
            return None
        found = [j for j, r in enumerate(self.rows(fn)) if r[3] == fragment]
        return found[0] if len(found) == 1 else None

    def stale(self, fn):
        """Labels of a saved frame whose box was left behind"""
        if not any((fn, b.get("label")) in self.repeats for b in self.saved[fn]) or len(self.rows(fn)) != self.n:
            return []
        v = self.view(fn)
        return [label for label in v.loose if (fn, label) in self.repeats]

    def why_not(self, fragment, fn, before=None):
        """None when the fly can be followed by its fragment through frame fn (coming from frame `before`), else why not"""
        if not self.first <= fn <= self.last:
            return "the chunk ends"
        rows = self.rows(fn)
        j = self.row_of(fragment, fn)
        if j is None:
            return f"idtrackerai's fragment {fragment} is not there"
        x, y, _, _, area = rows[j]
        near = min((math.hypot(x - r[0], y - r[1]) for k, r in enumerate(rows) if k != j), default=math.inf)
        if near < NEAR_PX:
            return "another fly is too close"
        areas = [r[4] for r in rows if r[4]]
        if area and len(areas) > 2 and area >= MERGED * float(np.median(areas)):
            return "one blob as big as two flies"
        if before is not None:
            k = self.row_of(fragment, before)
            if k is not None and math.hypot(x - self.rows(before)[k][0], y - self.rows(before)[k][1]) > STEP_PX:
                return "a fly jumps"
        for b in self.saved.get(fn, ()):
            if b.get("label") and not _is_label(b) and b["x0"] <= x <= b["x1"] and b["y0"] <= y <= b["y1"]:
                return f"a {b['label']} tag"
        return None

    def blocked(self, fragments, fn, before=None):
        return next((why for why in (self.why_not(f, fn, before) for f in sorted(fragments)) if why), None)

    def names(self, fragments, fn):
        """{fragment: label} when each of them has its own labelled box in the saved frame fn, else None"""
        if fn not in self.saved:
            return None
        v = self.view(fn)
        out = {}
        for f in fragments:
            j = self.row_of(f, fn)
            if j is None or j not in v.label_of:
                return None
            out[f] = v.label_of[j]
        return out


def repeated(saved):
    """{(frame, label)} whose rectangle is the same in at least REPEAT_FRAMES saved frames in a row (frames in between
    without the label or not saved end the row)"""
    out, open_ = set(), {}      # label -> (its box, [frames])

    def close(label):
        _, frames = open_.pop(label)
        if len(frames) >= REPEAT_FRAMES:
            out.update((fn, label) for fn in frames)
    for fn in sorted(saved):
        here = {b["label"]: b for b in saved[fn] if _is_label(b)}
        for label in list(open_):
            box, frames = open_[label]
            if label not in here or frames[-1] != fn - 1 or not _same(box, here[label]):
                close(label)
        for label, b in here.items():
            if label in open_:
                open_[label][1].append(fn)
            else:
                open_[label] = (b, [fn])
    for label in list(open_):
        close(label)
    return out


def _assign(chunk, fragments, fn):
    """{fragment: label} of a frame of the stretch without complete names: the labels its boxes give, the others by the
    nearest left-behind box, then the labels missing in the frame in order"""
    v, out = chunk.view(fn), {}
    todo = []
    for f in fragments:
        j = chunk.row_of(f, fn)
        if j in v.label_of:
            out[f] = v.label_of[j]
        else:
            todo.append((f, v.rows[j]))
    loose = sorted(set(v.loose) - set(out.values()))
    pairs = sorted((math.hypot(r[0] - _centre(v.boxes[v.box[label]])[0], r[1] - _centre(v.boxes[v.box[label]])[1]), f, label)
                   for f, r in todo for label in loose)
    for _, f, label in pairs:
        if f not in out and label not in out.values():
            out[f] = label
    missing = [str(i) for i in range(1, chunk.n + 1) if str(i) not in v.box]
    for f, _ in todo:
        if f not in out:
            out[f] = missing.pop(0) if missing else ""
    return out


def find(chunk):
    """The stretches of a chunk, in order: [{"first", "last" (first / last frame with a box left behind), "start", "end"
    (the frames of the two ends), "frames" (how many saved frames have one), "labels", "fragments", "ends": [{"frame",
    "kind": saved / followed / guess, "names": {fragment: label}}] * 2, "agree", "stops": [before, after]: where the flies can
    no longer be followed, {"frame", "why"}, or None}]"""
    stale = [fn for fn in sorted(chunk.saved) if chunk.stale(fn)]
    out, k = [], 0
    while k < len(stale):
        fn = stale[k]
        v = chunk.view(fn)
        flies = {v.rows[j][3] for j in v.free if v.rows[j][3] is not None and v.rows[j][3] >= 0}
        flies = {f for f in flies if chunk.why_not(f, fn) is None}
        if not flies:
            k += 1
            continue
        # back to the last frame that names them
        start, why_before = None, None
        g = fn - 1
        while g >= fn - REACH:
            why = chunk.blocked(flies, g, g + 1)
            if why:
                why_before = {"frame": g, "why": why}
                break
            if chunk.names(flies, g) is not None:
                start = g
                break
            g -= 1
        # on through the frames that have boxes left behind
        frames, labels, named = [fn], set(chunk.stale(fn)), chunk.names(flies, start) if start is not None else None
        end, why_after, g, begin = None, None, fn, start if start is not None else fn
        rest = stale[k + 1:]
        while True:
            if not rest and (end is not None or g >= frames[-1] + REACH):
                break
            g += 1
            why = chunk.blocked(flies, g, g - 1)
            if why:
                why_after = {"frame": g, "why": why}
                break
            if g not in chunk.saved:
                continue
            if rest and g == rest[0]:
                w = chunk.view(g)
                more = {w.rows[j][3] for j in w.free if w.rows[j][3] is not None and w.rows[j][3] >= 0} - flies
                more = {f for f in more if chunk.why_not(f, g) is None}
                if more and not _joins(chunk, more, begin, g, start):
                    why_after = {"frame": g, "why": "another fly is concerned from here on"}
                    break
                if more:
                    flies |= more
                    named = chunk.names(flies, start) if start is not None else None
                    end = None
                frames.append(rest.pop(0))
                labels |= set(chunk.stale(g))
                end = None
                continue
            here = chunk.names(flies, g)
            if here is None:
                continue
            if end is None:
                end = g
            if named is not None and here != named:      # the flies are named otherwise from here on
                end = g
                break
            named = here
            if not rest:
                break
            if rest[0] > g + 1 and any(chunk.blocked(flies, m, m - 1) for m in range(g + 1, rest[0] + 1)):
                break
        k += len(frames)
        if len(frames) < MIN_FRAMES:
            continue
        out.append(_stretch(chunk, frames, flies, labels, start, end, why_before if start is None else None,
                            why_after if end is None else None))
    return out


def _joins(chunk, flies, begin, fn, start):
    """Can these flies be followed from the beginning of the stretch too (and has its first end a name for them)?"""
    if any(chunk.blocked(flies, m, m - 1 if m > begin else None) for m in range(begin, fn + 1)):
        return False
    return start is None or chunk.names(flies, start) is not None


def _stretch(chunk, frames, flies, labels, start, end, why_before, why_after):
    a, b = start if start is not None else frames[0], end if end is not None else frames[-1]
    names = [chunk.names(flies, start) if start is not None else None, chunk.names(flies, end) if end is not None else None]
    kinds = ["saved" if n is not None else None for n in names]
    if names[0] is None and names[1] is None:
        names[0], kinds[0] = _assign(chunk, sorted(flies), a), "guess"
    for i in (0, 1):
        if names[i] is None:
            names[i], kinds[i] = dict(names[1 - i]), "followed" if kinds[1 - i] == "saved" else "guess"
    return {"first": frames[0], "last": frames[-1], "start": a, "end": b, "frames": len(frames),
            "labels": sorted(labels | set(names[0].values()) | set(names[1].values()), key=lambda s: int(s or 0)),
            "fragments": sorted(flies),
            "ends": [{"frame": fn, "kind": kind, "names": {str(f): n for f, n in sorted(name.items())}}
                     for fn, kind, name in zip((a, b), kinds, names)],
            "agree": names[0] == names[1], "stops": [why_before, why_after]}


def check_names(chunk, start, end, ends):
    """{fragment: label} of the two ends as the person confirmed them, or ValueError (they differ, a label twice, a fly
    that cannot be followed from one to the other)"""
    names = []
    for given in ends:
        try:
            names.append({int(f): str(label) for f, label in given.items()})
        except (AttributeError, TypeError, ValueError):
            raise ValueError("ends: {fragment: local identity} of the first and of the last frame")
    if len(names) != 2 or not names[0]:
        raise ValueError("the flies of the first and of the last frame are needed")
    valid = {str(i) for i in range(1, chunk.n + 1)}
    for fn, given in zip((start, end), names):
        if not set(given.values()) <= valid:
            raise ValueError(f"frame {fn}: name every fly (1 to {chunk.n})")
        if len(set(given.values())) < len(given):
            raise ValueError(f"frame {fn}: two flies have the same name")
    if names[0] != names[1]:
        other = sorted({x for f in names[0] for x in (names[0][f], names[1].get(f)) if x and names[0][f] != names[1].get(f)},
                       key=int)
        raise ValueError(f"the first and the last frame do not give the same names (flies {', '.join(other)}): one of them "
                         "is wrong, or the flies changed detection in between; nothing can be repaired from them")
    if not chunk.first <= start < end <= chunk.last:
        raise ValueError(f"frames {start} to {end}: not a stretch of the chunk")
    for fn in range(start, end + 1):
        why = chunk.blocked(names[0], fn, fn - 1 if fn > start else None)
        if why:
            raise ValueError(f"the flies cannot be followed through frame {fn}: {why}")
    return names[0]


def plan(chunk, start, end, ends):
    """What the repair writes, from the names confirmed at both ends (check_names): {"names", "frames": {frame: {"boxes":
    the frame's boxes after it, "moved": [{"label", "from": rectangle or None, "to": rectangle}]}}, "skipped": {frame:
    [why]}}. Frames that need nothing are in neither."""
    names = check_names(chunk, start, end, ends)
    sizes = _sizes(chunk, names, start, end)
    frames, skipped = {}, {}
    for fn in sorted(f for f in chunk.saved if start <= f <= end):
        v, why = chunk.view(fn), []
        row = {label: chunk.row_of(f, fn) for f, label in names.items()}
        todo = {label for label, j in row.items() if v.own.get(label) != j}
        for label in sorted(todo, key=int):
            if label in v.own and v.own[label] not in row.values():      # a copied box on a fly at rest is right there
                todo.discard(label)
                why.append(f"box {label} is on another fly")
            elif label in v.box and (fn, label) not in chunk.repeats:
                todo.discard(label)
                why.append(f"box {label} was put there in this frame only")
        # a detection another box holds is free only if that box goes away too
        while True:
            held = sorted((label for label in todo if v.label_of.get(row[label], label) not in todo | {label}), key=int)
            if not held:
                break
            for label in held:
                todo.discard(label)
                why.append(f"box {v.label_of[row[label]]} is on the fly named {label}")
        if why:
            skipped[fn] = why
        if not todo:
            continue
        fragment = {label: f for f, label in names.items()}
        boxes = [dict(b) for i, b in enumerate(v.boxes)]
        gone, moved = {v.box[label] for label in todo if label in v.box}, []
        for label in sorted(todo, key=int):
            j, old = row[label], v.box.get(label)
            blank = v.blank_on(j)
            if blank is not None:
                boxes[blank]["label"] = label
                to = boxes[blank]
            else:
                to = {**_place(v.rows[j], sizes(fragment[label], fn), chunk.size), "label": label}
                boxes.append(to)
            moved.append({"label": label, "from": _rect(v.boxes[old]) if old is not None else None, "to": _rect(to)})
        frames[fn] = {"boxes": [b for i, b in enumerate(boxes) if i not in gone], "moved": moved}
    return {"names": {str(f): label for f, label in names.items()}, "frames": frames, "skipped": skipped}


def _rect(b):
    return [b[k] for k in ("x0", "y0", "x1", "y1")]


def _place(row, size, frame):
    """A box on a detection, of the given (width, height, centre - detection), within the frame (its width, height)"""
    w, h, dx, dy = size
    cx, cy = row[0] + dx, row[1] + dy
    return {"x0": round(max(0.0, cx - w / 2), 1), "y0": round(max(0.0, cy - h / 2), 1),
            "x1": round(min(frame[0], cx + w / 2), 1), "y1": round(min(frame[1], cy + h / 2), 1)}


def _sizes(chunk, names, start, end):
    """-> size(fragment, frame): (width, height, centre - detection) of the box that fly has (labelled or not) in the
    nearest saved frame of the stretch, else the median size of the first frame's boxes"""
    known = {f: [] for f in names}
    for fn in sorted(f for f in chunk.saved if start <= f <= end):
        v = chunk.view(fn)
        for f in names:
            j = chunk.row_of(f, fn)
            i = v.box[v.label_of[j]] if j in v.label_of else v.blank_on(j)
            if i is None or (j in v.label_of and (fn, v.label_of[j]) in chunk.repeats):
                continue         # a copied box may be off its fly
            b = v.boxes[i]
            cx, cy = _centre(b)
            known[f].append((fn, (b["x1"] - b["x0"], b["y1"] - b["y0"], cx - v.rows[j][0], cy - v.rows[j][1])))
    boxes = [b for fn in (start, end) for b in chunk.saved.get(fn, ()) if _is_label(b)]
    usual = (SIZE, SIZE, 0.0, 0.0) if not boxes else \
        (*(float(np.median([b[k + "1"] - b[k + "0"] for b in boxes])) for k in "xy"), 0.0, 0.0)
    return lambda f, fn: min(known[f], key=lambda s: abs(s[0] - fn))[1] if known[f] else usual


def signature(saved, start, end, stamp=None):
    """Hash of the saved boxes of [start, end] (and of the database's stamp): an answer is only applied to the boxes it
    was made from"""
    frames = [[fn, [[b.get(k) for k in ("x0", "y0", "x1", "y1", "label", "track", "fragment")] for b in saved[fn]]]
              for fn in sorted(saved) if start <= fn <= end]
    return hashlib.sha1(json.dumps([frames, stamp]).encode()).hexdigest()[:20]


def read_rows(dbfile):
    """rows_between of Chunk from the tracking database"""
    T = tracking_rows

    def rows_between(first, last):
        return {fn: [(r[T.X], r[T.Y], r[T.LOCAL], r[T.FRAGMENT], r[T.AREA]) for r in rows]
                for fn, rows in T.rows_between(dbfile, first, last).items()}
    return rows_between


# ---- of the loaded experiment ---------------------------------------------------------------------------------------

_found = {}            # (sidecar, dbfile, chunk) -> (key, [stretch])
_found_lock = threading.Lock()


def _open(state, con, chunk):
    """Chunk of the frames saved now"""
    size, n = state["chunksize"], state["n_animals"]
    saved = ba.read_boxes(con, "WHERE b.frame_number >= ? AND b.frame_number < ?", (chunk * size, (chunk + 1) * size))
    return Chunk(saved, read_rows(state["dbfile"]), chunk * size, (chunk + 1) * size - 1, n)


def _with_flies(chunk, stretch):
    """The stretch with, per end, the frame's boxes and where the flies concerned are: "flies" [{"fragment", "label", "x",
    "y", "box": the rectangle of its own box, else the one the repair would put there}]"""
    names = {int(f): n for f, n in stretch["ends"][0]["names"].items()}
    sizes = _sizes(chunk, names, stretch["start"], stretch["end"])
    ends = []
    for end in stretch["ends"]:
        fn, v, flies = end["frame"], chunk.view(end["frame"]), []
        for f, label in end["names"].items():
            j = chunk.row_of(int(f), fn)
            i = v.box[v.label_of[j]] if j in v.label_of else v.blank_on(j)
            at = v.boxes[i] if i is not None else _place(v.rows[j], sizes(int(f), fn), chunk.size)
            flies.append({"fragment": int(f), "label": label, "x": v.rows[j][0], "y": v.rows[j][1], "box": _rect(at)})
        ends.append({**end, "flies": flies, "boxes": v.boxes})
    return {**stretch, "ends": ends}


def of_chunk(state, con, chunk):
    """find() of a chunk with the boxes saved now, kept until a frame of it is saved / unsaved or the database written"""
    size, name = state["chunksize"], (ba.sidecar_path(state["basedir"]), state["dbfile"], chunk)
    key = (*con.execute("SELECT COUNT(*), MAX(updated), TOTAL(updated) FROM frames WHERE frame_number >= ? AND frame_number < ?",
                        (chunk * size, (chunk + 1) * size)).fetchone(), tracking_rows.stamp(state["dbfile"]))
    with _found_lock:
        if _found.get(name, (None,))[0] == key:
            return _found[name][1]
    c = _open(state, con, chunk)
    stretches = [{**_with_flies(c, s), "chunk": chunk} for s in find(c)] if c.repeats else []
    if stretches:
        clocks = ba._clocks(state["dbfile"], [s["first"] for s in stretches])
        stretches = [{**s, "clock": clocks.get(s["first"])} for s in stretches]
    with _found_lock:
        _found[name] = (key, stretches)
    return stretches


def scan(state, chunks=None, start=0, budget_s=None):
    """(stretches, next chunk to ask for or None) of these chunks, else of every chunk with saved frames from `start`"""
    until, out = None if budget_s is None else time.monotonic() + budget_s, []
    con = ba._connect(state["basedir"]) if state["n_animals"] > 1 else None
    if con is None:
        return [], None
    try:
        if chunks is None:
            chunks = [c for (c,) in con.execute("SELECT DISTINCT frame_number / ? FROM frames WHERE frame_number >= ? ORDER BY 1",
                                                (state["chunksize"], start * state["chunksize"]))]
        for k, chunk in enumerate(chunks):
            if k and until is not None and time.monotonic() > until:
                return out, chunk
            out += of_chunk(state, con, chunk)
    finally:
        con.close()
    return out, None


def preview(state, start, end, ends):
    """plan() on the boxes saved now, with "sig" (apply() takes it back) and "expect" ({frame: updated}); ValueError"""
    if start // state["chunksize"] != end // state["chunksize"]:
        raise ValueError(f"frames {start} to {end}: not in one chunk")
    con = ba._connect(state["basedir"])
    if con is None:
        raise ValueError("no frame is saved")
    try:
        with con:
            chunk = _open(state, con, start // state["chunksize"])
            updated = dict(con.execute("SELECT frame_number, updated FROM frames WHERE frame_number >= ? AND frame_number <= ?",
                                       (start, end)))
    finally:
        con.close()
    chunk.size = state["size"]()
    out = plan(chunk, start, end, ends)
    for fn in list(out["frames"]):
        try:
            out["frames"][fn]["boxes"] = ba.check_boxes(out["frames"][fn]["boxes"], state["n_animals"])
        except ValueError as exc:
            del out["frames"][fn]
            out["skipped"].setdefault(fn, []).append(str(exc))
    out["sig"] = signature(chunk.saved, start, end, [out["names"], *tracking_rows.stamp(state["dbfile"])])
    out["expect"] = {fn: updated[fn] for fn in out["frames"]}
    return out


class Changed(ValueError):
    """The boxes are not the ones the preview was made from"""


def apply(state, start, end, ends, sig):
    """Writes the previewed repair as one batch: {"batch", "frames": [those written], "updated"}; Changed when a frame of
    it was saved since the preview (nothing written)"""
    p = preview(state, start, end, ends)
    if p["sig"] != sig:
        raise Changed("boxes of these frames were saved since the preview: look at it again")
    if not p["frames"]:
        raise ValueError("nothing to repair")
    labels = sorted({m["label"] for f in p["frames"].values() for m in f["moved"]}, key=int)
    items = [(fn, p["frames"][fn]["boxes"]) for fn in sorted(p["frames"])]
    try:
        saved = ba.write_frames(state, items, batch={"kind": ba.REPAIR, "after": start - 1, "first": items[0][0],
                                                     "last": items[-1][0], "labels": labels, "expect": p["expect"]})
    except ValueError as exc:
        raise Changed(str(exc))
    logger.info("Boxes %s put back on their flies in %s frames (%s-%s) of %s, batch %s", ", ".join(labels), len(items),
                items[0][0], items[-1][0], state["experiment"], saved[0]["batch"])
    return {"batch": saved[0]["batch"], "frames": [fn for fn, _ in items], "labels": labels, "updated": saved[0]["updated"],
            "chunk": start // state["chunksize"]}


def register_stale_boxes(app, get_state):
    from flask import jsonify, request

    def loaded(asked):
        state = get_state()
        if state is None:
            return None, (jsonify({"error": "load an experiment with a tracking database"}), 400)
        if asked and to_flat(asked) != to_flat(state["experiment"]):
            return None, (jsonify({"error": "another experiment is loaded"}), 409)
        return state, None

    @app.route("/api/annotate/stale_boxes", methods=["GET"])
    def stale_boxes():
        """?[chunks=c,c | start=c][&experiment=]: the stretches of saved frames with boxes left behind by their flies
        (find, with each end's boxes and flies) of these chunks, else of every chunk with saved frames from `start` on, as
        many as SCAN_S allow (`next`: the chunk to go on from; null: all done); `batches`: the last repairs. Nothing
        written."""
        state, error = loaded(request.args.get("experiment"))
        if error:
            return error
        try:
            chunks = [int(c) for c in request.args["chunks"].split(",") if c] if request.args.get("chunks") else None
            start = int(request.args.get("start") or 0)
        except ValueError:
            return jsonify({"error": "chunks, start: chunk numbers"}), 400
        found, more = scan(state, chunks, start, SCAN_S)
        return jsonify({"experiment": state["experiment"], "stretches": found, "next": more,
                        "batches": ba.tracking_batches(state, kind=ba.REPAIR)})

    def asked():
        body = request.get_json(silent=True) or {}
        state, error = loaded(body.get("experiment") or "-")
        if error:
            return None, None, error
        try:
            start, end, ends = int(body["start"]), int(body["end"]), body["ends"]
            assert isinstance(ends, list)
        except (KeyError, TypeError, ValueError, AssertionError):
            return None, None, (jsonify({"error": "start, end: frames; ends: [{fragment: local identity}] of both"}), 400)
        return state, (start, end, ends), None

    @app.route("/api/annotate/stale_boxes/preview", methods=["POST"])
    def stale_preview():
        """{"experiment", "start", "end", "ends": [{fragment: label}, {fragment: label}]}: what the repair of the saved
        frames from start to end would write with the names confirmed at both (plan): "frames" [{"frame_number", "boxes",
        "moved"}], "skipped" {frame: [why]}, "sig". Nothing written. 400: the ends differ / the flies cannot be followed."""
        state, args, error = asked()
        if error:
            return error
        try:
            p = preview(state, *args)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify({"experiment": state["experiment"], "sig": p["sig"], "names": p["names"],
                        "frames": [{"frame_number": fn, **f} for fn, f in p["frames"].items()],
                        "skipped": {str(fn): why for fn, why in p["skipped"].items()}})

    @app.route("/api/annotate/stale_boxes/apply", methods=["POST"])
    def stale_apply():
        """The same with the preview's "sig": writes it as one batch ("batch", "frames", "labels", "chunk"). 409: a frame
        was saved since the preview, nothing written."""
        state, args, error = asked()
        if error:
            return error
        try:
            return jsonify(apply(state, *args, (request.get_json(silent=True) or {}).get("sig")))
        except Changed as exc:
            return jsonify({"error": str(exc)}), 409
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    @app.route("/api/annotate/stale_boxes/<int:batch>/undo", methods=["POST"])
    def stale_undo(batch):
        """{"experiment"}: every frame of that repair still as it wrote it goes back to what it was (undo_tracking); 404 no
        such repair, 409 undone already / another experiment loaded"""
        state, error = loaded((request.get_json(silent=True) or {}).get("experiment") or "-")
        if error:
            return error
        try:
            return jsonify(ba.undo_tracking(state, batch, kind=ba.REPAIR))
        except LookupError as exc:
            return jsonify({"error": str(exc)}), 404
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 409
