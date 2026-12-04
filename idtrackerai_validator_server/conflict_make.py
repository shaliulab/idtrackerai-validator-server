"""Makes one video of the most doubtful scenes: the child process of conflict_video.py.

    python -m idtrackerai_validator_server.conflict_make REQUEST.json

It reads the recording, the database and the annotations read only (the saved boxes through a copy of them in its work folder,
so what is drawn is one moment's and nothing is ever written beside the experiment), and writes the mp4 and its .json. It runs
with the lowest CPU and disk priority and few processes ($CONFLICT_VIDEO_WORKERS, each with one thread and an ffmpeg). On stdout one JSON per line: {"item", "progress"}, at the end
{"result"} or {"error"}; on stderr what it logs."""
import bisect
import hashlib
import json
import logging
import math
import multiprocessing
import os
import shutil
import sqlite3
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing

import numpy as np

from idtrackerai_validator_server import box_annotations, conflict_render, conflict_scenes, continuity, label_check, lab_paths, swaps
from idtrackerai_validator_server.annotate_pack import chunk_sigs, open_state
from idtrackerai_validator_server.annotate_workers import init_worker

logger = logging.getLogger(__name__)

WORKERS = max(1, int(lab_paths.CONFLICT_VIDEO_WORKERS))
SIG_FRAMES = 50            # a place marked fine is shown again when the saved boxes this close to it change
LOOK, DRAW = 0, 1          # the job's items


def low_priority():
    if hasattr(os, "nice"):
        os.nice(19)
    try:
        import psutil
        me = psutil.Process()
        if hasattr(psutil, "IOPRIO_CLASS_IDLE"):
            me.ionice(psutil.IOPRIO_CLASS_IDLE)
        elif hasattr(psutil, "IDLE_PRIORITY_CLASS"):
            me.nice(psutil.IDLE_PRIORITY_CLASS)
    except Exception as error:
        logger.warning("The priority could not be lowered: %s", error)


# ---- a copy of the annotations ------------------------------------------------------------------------------------

def snapshot(sidecar, scene_csv, folder):
    """A copy of what the boxes of now are made of (saved boxes, solver proposals, the scenes) as an experiment folder of
    its own. Not the log: it can be hundreds of MB."""
    target = box_annotations.sidecar_path(folder)
    box_annotations.connect_path(target).close()
    con = sqlite3.connect(f"file:{target}", uri=True, timeout=60)       # uri: so that the other one can be attached read only
    if os.path.exists(sidecar):
        con.execute("ATTACH ? AS src", (f"file:{sidecar}?mode=ro",))
        with con:
            con.execute("BEGIN")
            for table in ("frames", "boxes", "proposal_frames", "proposals", "proposal_runs"):
                have = {r[1] for r in con.execute(f"PRAGMA src.table_info({table})")}
                columns = ", ".join(r[1] for r in con.execute(f"PRAGMA main.table_info({table})") if r[1] in have)
                if columns:
                    con.execute(f"INSERT INTO main.{table} ({columns}) SELECT {columns} FROM src.{table} ORDER BY rowid")
        con.execute("DETACH src")
    con.close()
    if os.path.exists(scene_csv):
        shutil.copyfile(scene_csv, os.path.join(os.path.dirname(target), "scene_qc.csv"))


# ---- what is drawn ------------------------------------------------------------------------------------------------

class Source:
    """The frames, boxes of now, table rows and names conflict_render.Scene asks for"""

    def __init__(self, request, snap):
        self.r = request
        self.flat, self.name, self.chunksize = request["flat"], request["name"], request["chunksize"]
        self.fps, self.size = request["framerate"], tuple(request["frame_size"])
        self.dbfile = request["dbfile"]
        state = open_state({"experiment": request["experiment"], "basedir": request["basedir"], "dbfile": request["dbfile"],
                            "chunksize": request["chunksize"], "n_animals": request["n_animals"],
                            "frame_size": request["frame_size"], "bundle": False, "config": request["config"]})
        self.state = {**state, "basedir": snap}          # the boxes of the copy, the blobs of the recording
        self.con = sqlite3.connect(f"file:{self.dbfile}?mode=ro", uri=True, timeout=60)
        self.body = swaps._pixels_per_cm(self.con) * swaps.DEFAULTS["body_mm"] / 10
        self.has_tables = swaps.has_tables(self.con, "validated")
        self.links = {}
        if self.has_tables and self.con.execute("SELECT 1 FROM sqlite_master WHERE name = 'CONCATENATION_VAL'").fetchone():
            for chunk, label, identity in self.con.execute("SELECT chunk, local_identity, identity FROM CONCATENATION_VAL"):
                if label and identity:
                    self.links.setdefault(int(chunk), {})[str(int(label))] = str(int(identity))
        self.capture = None
        self.first, self.last = request["first"], request["last"]
        self._now, self._names, self._tables = {}, {}, {}

    # names

    def fly_of(self, chunk, label):
        return self.links.get(chunk, {}).get(str(label))

    def label_of(self, chunk, fly):
        return next((label for label, f in self.links.get(chunk, {}).items() if f == str(fly)), None)

    def _names_in(self, chunk, key_chunk, naming):
        """{label of the chunk: the name it is drawn with}: fly numbers of the tables, else the labels of the key chunk,
        carried over the boundaries by place (labels are per chunk)"""
        key = (chunk, key_chunk, naming)
        if key not in self._names:
            if naming == "fly":
                names = self.links.get(chunk, {})
            elif chunk == key_chunk:
                names = {str(k): str(k) for k in range(1, self.r["n_animals"] + 1)}
            else:
                nearer = chunk + (1 if chunk < key_chunk else -1)
                known = self._names_in(nearer, key_chunk, naming)
                edge = max(chunk, nearer) * self.chunksize
                here, there = (edge - 1, edge) if chunk < nearer else (edge, edge - 1)
                a = [b for b in self.boxes(here)[0] if b[0].isdigit()]
                c = [b for b in self.boxes(there)[0] if b[0].isdigit() and b[0] in known]
                names = {}
                if a and c:
                    from scipy.optimize import linear_sum_assignment
                    d = np.hypot(np.subtract.outer([b[1] for b in a], [b[1] for b in c]),
                                 np.subtract.outer([b[2] for b in a], [b[2] for b in c]))
                    names = {a[i][0]: known[c[j][0]] for i, j in zip(*linear_sum_assignment(d)) if d[i, j] < 2 * self.body}
            self._names[key] = names
        return self._names[key]

    # boxes and rows

    def boxes(self, fn):
        """([(label, x, y, box)], saved?, words) of a frame: what the Annotate tab shows when it is opened"""
        if fn not in self._now:
            try:
                p = box_annotations.frame_payload(self.state, fn, None, 2, True)
                saved = p["source"] == "saved"
                words = "saved" if saved else {"solver": "the solver's proposal, not saved", "tracking": "idtrackerai's, not saved"}.get(
                    p["source"], "the tab's proposal, not saved")
                out = [(str(b["label"] or ""), (b["x0"] + b["x1"]) / 2, (b["y0"] + b["y1"]) / 2, (b["x0"], b["y0"], b["x1"], b["y1"]))
                       for b in p["boxes"]]
                self._now[fn] = (out, saved, words)
            except Exception as error:
                logger.warning("No boxes of frame %d: %s", fn, error)
                self._now[fn] = ([], False, "cannot be read")
        return self._now[fn]

    def now(self, fn, key_chunk, naming):
        boxes, saved, words = self.boxes(fn)
        names = self._names_in(fn // self.chunksize, key_chunk, naming)
        return [conflict_render.Fly(names.get(label, "?") if label.isdigit() else label, x, y, box, saved)
                for label, x, y, box in boxes], saved, words

    def table(self, fn):
        """The validated tables' flies of a frame (rows without identity left out)"""
        block = fn // 500
        if block not in self._tables:
            frames, keys, xs, ys = swaps.read_chunk(self.con, "validated", block * 500, block * 500 + 499)
            rows = {}
            for f, k, x, y in zip(frames.tolist(), keys.tolist(), xs.tolist(), ys.tolist()):
                if k > 0 and x == x:
                    rows.setdefault(int(f), []).append(conflict_render.Fly(int(k), x, y))
            self._tables[block] = rows
        return self._tables[block].get(fn, [])

    def image(self, fn):
        if self.capture is None:
            from idtrackerai_validator_server.lite_store import LiteVideoCapture
            self.capture = LiteVideoCapture(os.path.join(self.r["basedir"], "metadata.yaml"))
        image, (found, _) = self.capture.get_image(fn)
        if found != fn:
            raise ValueError("not in the recording")
        return image

    # time

    def zt(self, fn):
        clock = box_annotations._clock(self.dbfile, fn)
        return None if clock is None else clock / 3600 - self.r["zt0"]

    def zt_text(self, fn, digits=2):
        zt = self.zt(fn)
        return "" if zt is None else f"ZT {zt:.{digits}f}"


def frame_at_zt(source, first, last, zt):
    """First frame of [first, last] at that ZT or later (last + 1: none)"""
    lo, hi = first, last + 1
    while lo < hi:
        mid = (lo + hi) // 2
        here = source.zt(mid)
        near = mid
        while here is None and near < hi:          # a frame without time
            near += 1
            here = source.zt(near)
        if here is None or here >= zt:
            hi = mid
        else:
            lo = mid + 1
    return lo


# ---- places ---------------------------------------------------------------------------------------------------------

_source = None
TOGETHER_BODIES = 8        # flies of an uncertain scene further from its first one are not followed


def _open_worker(request, snap):
    global _source
    init_worker()
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "threads;1"
    logging.basicConfig(level=logging.WARNING)
    _source = Source(request, snap)


def _uncertain(chunk, spans):
    """([frame, [why]] of the frames nobody saved in the scenes of a chunk whose proposal is uncertain, {frame: merged-flies
    flags}). Kept beside the videos while the chunk's tracking, scenes and saved frames are the same: where nothing was
    pre-downloaded the blobs of merged flies are read from the recording, seconds each."""
    sig = [chunk_sigs(_source.state, [chunk], 2, True)[chunk], [list(s) for s in spans]]
    path = os.path.join(lab_paths.CONFLICT_VIDEO_CACHE, _source.flat, "uncertain", f"{chunk:06d}.json")
    try:
        with open(path) as handle:
            kept = json.load(handle)
        if kept["sig"] == sig:
            return kept["found"], {int(fn): v for fn, v in kept["flags"].items()}
    except (OSError, ValueError, KeyError):
        pass
    found, flags = [], {}
    for first, last in spans:
        found += box_annotations.uncertain_frames(_source.state, first, last, True, swaps=flags)
    try:
        label_check._write_json(path, {"sig": sig, "found": found, "flags": flags})
    except OSError as error:
        logger.warning("The uncertain frames of chunk %d are not kept: %s", chunk, error)
    return found, flags


def _draw(scene, total, path):
    what, long = conflict_scenes.words(scene)
    drawn = conflict_render.Scene(_source, scene, total, what, long)
    frames = conflict_render.encode(drawn.frames(), path)
    key = drawn.key_chunk
    labels = scene["names"] if scene["naming"] == "label" else [_source.label_of(key, n) for n in scene["names"]]
    return {"n": scene["n"], "frames": frames, "moment": drawn.moment, "compare": drawn.compare, "what": what, "long": long,
            "labels": labels, "first": drawn.a, "last": drawn.b}


def validated_part(dbfile, saved, first, end):
    """(first, last) tracked frame of the validated tables and of the frames somebody saved"""
    with closing(sqlite3.connect(f"file:{dbfile}?mode=ro", uri=True)) as con:
        ends = [con.execute(f"SELECT {f}(frame_number) FROM ROI_0_VAL").fetchone()[0] for f in ("MIN", "MAX")]
    known = [fn for fn in ends + saved[:1] + saved[-1:] if fn is not None]
    return (max(first, min(known)), min(end, max(known))) if known else (first, end)


def scene_spans(state, first, last):
    """{chunk: [(first, last)]} of the scenes of the chunks of [first, last]"""
    starts, ends, _ = continuity._merged_scenes(box_annotations._cached_scenes(state["basedir"], state["experiment"],
                                                                                state["n_animals"]))
    size, out = state["chunksize"], {}
    first, last = first // size * size, (last // size + 1) * size - 1
    for a, b in zip(starts, ends):
        a, b = max(a, first), min(b, last)
        for chunk in range(a // size, b // size + 1) if a <= b else ():
            out.setdefault(chunk, []).append((max(a, chunk * size), min(b, chunk * size + size - 1)))
    return out


def corrected(source, event):
    """True when the saved boxes just before and after a jump of the tables are the same flies' : the boxes were corrected
    after the tables were written. None: nobody saved both frames."""
    a, b = event["start"] - 1, event["end"] + 1
    if a // source.chunksize != b // source.chunksize or not (source.boxes(a)[1] and source.boxes(b)[1]):
        return None
    out = []
    for fn in (a, b):
        boxes = [conflict_render.Fly(label, x, y) for label, x, y, _ in source.boxes(fn)[0] if label.isdigit()]
        rows = {f.name: f for f in source.table(fn)}
        here = []
        for name in (event["a"], event["b"]):
            row = rows.get(str(name))
            near = min(boxes, key=lambda f: np.hypot(f.x - row.x, f.y - row.y), default=None) if row else None
            here.append(near.name if near is not None and np.hypot(near.x - row.x, near.y - row.y) < 0.4 * source.body else None)
        out.append(here)
    if None in out[0] or None in out[1]:
        return None
    return out[0] != out[1]


def signature(place, saved, chunksize):
    """The mark "fine" of a place holds until the saved boxes close to it change (Check labels' findings have their own)"""
    if place.get("sig"):
        return place["sig"]
    near = [(fn, sorted((str(b["label"]), round(b["x0"]), round(b["y0"]), round(b["x1"]), round(b["y1"])) for b in boxes))
            for chunk in {(place["frame"] + d) // chunksize for d in (-SIG_FRAMES, SIG_FRAMES)}
            for fn, boxes in sorted(saved.get(chunk, {}).items()) if abs(fn - place["frame"]) <= SIG_FRAMES]
    flies = sorted(map(str, place["flies"]))
    return "cv" + hashlib.sha1(json.dumps([place["kind"], place["frame"], flies, near]).encode()).hexdigest()[:18]


def find_places(request, source, snap, pool, progress):
    """Every place the checks doubt in the asked range, and how many each gave"""
    r, size, fps = request, source.chunksize, source.fps
    first, end = box_annotations.tracked_frame_range(r["dbfile"])
    lo, hi = first, end
    if r.get("zt_start") is not None:
        lo = frame_at_zt(source, first, end, r["zt_start"])
    if r.get("zt_end") is not None:
        hi = frame_at_zt(source, lo, end, r["zt_end"]) - 1
    if hi < lo:
        raise ValueError("no tracked frame in this ZT range")
    whole = lo == first and hi == end
    saved = label_check.read_saved(box_annotations.sidecar_path(snap), size)
    frames = sorted(fn for chunk in saved.values() for fn in chunk)
    if whole and source.has_tables:
        # nothing asked: the part somebody validated (its hours before and after were left out on purpose)
        lo, hi = validated_part(r["dbfile"], frames, first, end)

    def saved_after(fn):
        i = bisect.bisect_right(frames, fn)
        return frames[i] if i < len(frames) and frames[i] // size == fn // size else None

    share = {"scenes": 0.55, "swaps": 0.3, "labels": 0.15}
    done = dict.fromkeys(share, 0.0)

    def step(key, p):
        done[key] = p
        if key != "scenes" and tasks:
            done["scenes"] = sum(t.done() for t in tasks) / len(tasks)
        progress(sum(share[k] * v for k, v in done.items()))

    # the proposals of the scenes nobody saved, a chunk at a time
    tasks = [pool.submit(_uncertain, chunk, spans) for chunk, spans in sorted(scene_spans(source.state, lo, hi).items())]
    # the swap check: the one kept by the QC tab, else made now (and kept, when it is of the whole recording)
    kind, params = ("validated" if source.has_tables else "machine"), swaps.params_with()
    result = swaps.kept_result(r["experiment"], kind, params, os.path.getmtime(r["dbfile"]))
    if result is None and whole:
        result = swaps.compute_and_keep(r["experiment"], r["dbfile"], kind, r["n_animals"], size, fps, params, lambda p: step("swaps", p))
    elif result is None:
        result = swaps.compute_swaps(r["dbfile"], kind, r["n_animals"], size, fps, params, lambda p: step("swaps", p),
                                     chunks=list(range(lo // size, hi // size + 1)))
    events = [e for e in result["events"] if lo <= e["frame"] <= hi]
    sides = swaps.name_sides(r["dbfile"], events, size, framerate=fps) if kind == "validated" else {}
    places = conflict_scenes.table_places(events, kind, sides, fps, end, set(frames))
    if kind == "validated":
        by_frame = {}
        for e in events:
            by_frame.setdefault(e["frame"], e)
        for p in places:
            if corrected(source, by_frame[p["frame"]]):
                conflict_scenes.already_corrected(p)
    step("swaps", 1.0)
    # Check labels
    if frames:
        stamp = label_check.database_stamp(r["dbfile"], size, r["n_animals"])
        kept = label_check.kept_result(r["flat"], stamp)
        if kept is None or not label_check.is_current(kept, saved):
            kept = {"stamp": stamp, **label_check.check(
                r["dbfile"], box_annotations.sidecar_path(snap), size, r["n_animals"], kept=kept["chunks"] if kept else None,
                progress=lambda p: step("labels", p),
                source={"basedir": r["basedir"], "experiment": r["experiment"], "config": r["config"]})}
            label_check.keep_result(r["flat"], kept)
        entries = [e for c in kept["chunks"].values() for e in c["entries"] if lo <= e["frame"] <= hi]
        places += conflict_scenes.label_places(entries, label_check.describe, fps, end)
    step("labels", 1.0)
    uncertain, flags = [], {}
    for i, task in enumerate(tasks):
        found, here = task.result()
        uncertain += found
        flags.update(here)
        step("scenes", (i + 1) / len(tasks))
    step("scenes", 1.0)
    places += conflict_scenes.merged_places(flags, size, fps, end, saved_after)
    places += conflict_scenes.uncertain_places(sorted(uncertain), size, fps, end, saved_after)
    places = [p for p in places if lo <= p["frame"] <= hi]
    fine = label_check.read_fine(r["flat"])
    for p in places:
        p["sig"] = signature(p, saved, size)
    found = {k: sum(p["kind"] == k for p in places) for k in conflict_scenes.KINDS}
    left = [p for p in places if p["sig"] not in fine]
    return left, {"found": found, "fine": len(places) - len(left), "lo": lo, "hi": hi, "part": (lo, hi) != (first, end) and whole,
                  "swap_source": kind}


def choose_scenes(places, n, source):
    """conflict_scenes.choose with the names the scenes are drawn with"""
    links = source.links
    places = conflict_scenes.settle(conflict_scenes.in_fly_numbers(places, source.fly_of if links else None), source.fps)
    at = {}

    def where(p):
        key = (p["kind"], p["frame"], tuple(p["flies"]))
        if key not in at:
            chunk = p["frame"] // source.chunksize
            rows = source.table(p["frame"]) if p["kind"] == "tables" and links else \
                source.now(p["frame"], chunk, "fly" if chunk in links else "label")[0]
            names = {str(f[1]) for f in p["flies"]}
            at[key] = np.array([(f.x, f.y) for f in rows if f.name in names]).reshape(-1, 2)
        return at[key]

    def near(p, q):
        a, b = where(p), where(q)
        return bool(len(a) and len(b)) and float(np.hypot(*(a[:, None] - b[None]).transpose(2, 0, 1)).min()) \
            < conflict_scenes.MERGE_PX_BODIES * source.body
    scenes = conflict_scenes.choose(places, n, source.fps, near)
    for s in scenes:
        chunk = s["frame"] // source.chunksize
        s["naming"] = "fly" if chunk in links else "label"
        names = [str(f[1]) for f in s["flies"] if (f[0] == "fly" and chunk in links) or (f[0] == "label" and f[2] == chunk
                                                                                  and chunk not in links)]
        # the camera follows the first fly and those around it: flies in different corners would show neither
        here = {f.name: (f.x, f.y) for f in source.now(s["frame"], chunk, s["naming"])[0]}
        first = next((here[n] for n in names if n in here), None)
        s["names"] = [n for n in names if s["kinds"] != ["uncertain"] or n not in here
                      or math.hypot(here[n][0] - first[0], here[n][1] - first[1]) < TOGETHER_BODIES * source.body]
    return scenes


# ---- the video ----------------------------------------------------------------------------------------------------

def make(request, progress):
    t0 = time.time()
    work = request["work"]
    os.makedirs(work, exist_ok=True)
    snap = os.path.join(work, "annotations")
    snapshot(box_annotations.sidecar_path(request["basedir"]),
             os.path.join(request["basedir"], "flyhostel", "validation", "scene_qc.csv"), snap)
    source = Source(request, snap)
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=multiprocessing.get_context("spawn"), initializer=_open_worker,
                             initargs=(request, snap)) as pool:
        places, about = find_places(request, source, snap, pool, lambda p: progress(LOOK, min(p, 0.99)))
        scenes = choose_scenes(places, request["n"], source)
        progress(LOOK, 1.0)
        if not scenes:
            raise ValueError("nothing doubtful was found" + (" that is not marked as fine" if about["fine"] else "") + " in this range")
        found_s = time.time() - t0
        parts = {s["n"]: os.path.join(work, f"{s['n']:03d}.mp4") for s in scenes}
        tasks = {pool.submit(_draw, s, len(scenes), parts[s["n"]]): s["n"] for s in scenes}
        drawn = {}
        for task in as_completed(tasks):
            drawn[tasks[task]] = task.result()
            progress(DRAW, 0.98 * len(drawn) / len(scenes))
    target = os.path.join(work, "video.mp4")
    conflict_render.join([parts[n] for n in sorted(parts)], target)
    out, at = [], 0
    for s in scenes:
        d = drawn[s["n"]]
        seconds = d["frames"] / conflict_render.FPS
        out.append({"n": s["n"], "frame": s["frame"], "marks": s["marks"], "more": s["more"], "flies": s["names"],
                    "colours": ["#%02x%02x%02x" % conflict_render.colour(f) for f in s["names"]], "naming": s["naming"], "labels": d["labels"], "kinds": s["kinds"], "what": d["what"], "long": d["long"],
                    "p": round(s["p"], 3), "likely": conflict_scenes.how_likely(s["p"]), "compare": d["compare"],
                    "zt": source.zt(s["frame"]), "start": round(at, 3), "end": round(at + seconds, 3),
                    "moment": round(at + (d["moment"] if d["moment"] is not None else conflict_scenes.CARD_S), 3),
                    "first": d["first"], "last": d["last"], "sigs": list(dict.fromkeys(p["sig"] for p in s["parts"]))})
        at += seconds
    return target, {"scenes": out, "seconds": round(at, 2), "bytes": os.path.getsize(target), "width": conflict_render.W,
                    "height": conflict_render.H, "look_s": round(found_s, 1), "made_s": round(time.time() - t0, 1), **about}


def _end_with_server(pid):
    """A server that was killed cannot stop this process (its workers end with it)"""
    import psutil
    while pid and psutil.pid_exists(pid):
        time.sleep(5)
    if pid:
        os._exit(1)


def main(path):
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    with open(path) as handle:
        request = json.load(handle)

    def say(**message):
        print(json.dumps(message), flush=True)
    low_priority()
    threading.Thread(target=_end_with_server, args=(request.get("server"),), daemon=True).start()
    label_check.WORKERS = min(label_check.WORKERS, WORKERS)        # it has workers of its own
    try:
        target, about = make(request, lambda item, p: say(item=item, progress=round(p, 4)))
    except Exception as error:
        logger.exception("The video was not made")
        say(error=str(error) or type(error).__name__)
        return 1
    say(result=about, video=target)
    return 0


if __name__ == "__main__":
    # (imported by its name: the worker processes unpickle this module's functions from there)
    from idtrackerai_validator_server import conflict_make
    sys.exit(conflict_make.main(sys.argv[1]))
