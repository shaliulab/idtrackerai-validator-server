"""
clip_movies.py  —  the clips of the Leg movements and Flight tabs: is the event in the fly's movie, and encoding it when not.

Both tabs play an event in the fly's HLS movie (<basedir>/motionmapper/<NN>/movie/movie.m3u8, the Ethograms tab's movie). The
behavior_prediction pipeline (encode_stream.nf) makes it for the whole night, but many flies have no movie or a partial one
(movie/PARTIAL, made by the analysis repository's scripts/analyses/arousability/leg_queue_movies.py): only some chunks are encoded,
every other chunk plays a blank 10 s segment (blank.ts) as often as a chunk lasts, so that movie time = (frame - first chunk x
chunksize) / framerate holds everywhere. An event on such a blank chunk played as a grey clip.

`event_status(fly, start, end, pad)` says, per event, whether its clip (start - pad to end + pad, ZT s) is in the movie:
    ready     every chunk of the clip is encoded (a full movie: the event lies inside it)
    encoding  / queued: a chunk is being encoded / waits for an encoder (`encode=True` queues the missing ones)
    missing   a chunk is not encoded yet but can be (nothing queued: `encode=False`)
    no_video  it cannot be: no motionmapper feather to place frames in a movie, a chunk of the event not tracked for the fly
              (CONCATENATION), no flyhostel/single_animal/<local id>/<chunk>.mp4, or its encoding failed (`reason`)
Chunks of the padding only (before / after the event itself) are encoded when they can be, never a reason for no_video.

A chunk is encoded as leg_queue_movies.py does (the recipe of encode_stream.nf: the single-animal crop at native size, 10 s
segments named <chunk>.m3u8.tmp<i>.ts), in a temporary folder of the movie folder, its segments then its playlist <chunk>.m3u8
moved into place, then movie.m3u8 written again from first to last chunk (temporary file + os.replace) and PARTIAL updated: a
browser never gets a half-written segment or playlist. Full movies (movie.m3u8 without PARTIAL) are never written. A fly without
movie gets a partial one (blank.ts, first chunk = its motionmapper feather's, last = its last chunk in CONCATENATION).
Encodings run in `CLIP_ENCODE_WORKERS` threads (one ffmpeg each, nice 10, `CLIP_ENCODE_THREADS` x264 threads), one per chunk at a
time, the chunks of the newest request first (the event shown before the next ones). ~2.3 s per 5-minute chunk of a 2X fly.
"""
import datetime
import heapq
import itertools
import json
import logging
import os
import shutil
import sqlite3
import subprocess
import tempfile
import threading
from contextlib import closing

from flask import jsonify, request

from idtrackerai_validator_server import compat
from idtrackerai_validator_server import ethogram as E
from idtrackerai_validator_server import lab_paths

logger = logging.getLogger(__name__)

SEGMENT_S = 10
DEFAULT_PAD_S = 10
MAX_EVENTS = 20           # per status request
# as encode_stream.nf / leg_queue_movies.py
ENCODE = ["-g", "150", "-sc_threshold", "0", "-keyint_min", "150", "-profile:v", "baseline", "-level", "3.0", "-c:v", "libx264",
          "-preset", "veryfast", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-start_number", "0", "-hls_time", str(SEGMENT_S),
          "-hls_list_size", "0", "-f", "hls"]
PARTIAL_NOTE = ("partial movie for the Leg movements tab: only these chunks are encoded, the others play a blank segment; the "
                "behavior_prediction pipeline (encode_stream) makes the full movie")


def ffmpeg():
    exe = lab_paths.CLIP_FFMPEG
    return exe if exe and os.path.isfile(exe) else lab_paths.FFMPEG


def movie_dir(fly):
    return os.path.join(E._fly_dir(fly), "movie")


def movie_kind(fly):
    """full / partial / none"""
    d = movie_dir(fly)
    if not os.path.exists(os.path.join(d, "movie.m3u8")):
        return "none"
    return "partial" if os.path.exists(os.path.join(d, "PARTIAL")) else "full"


def chunk_playlist(fly, chunk):
    return os.path.join(movie_dir(fly), f"{chunk:06d}.m3u8")


def encoded_chunks(fly):
    """Chunks of a partial movie that play real video: those whose segments movie.m3u8 lists"""
    chunks = set()
    for path, _, _ in E._playlist(fly):
        name = os.path.basename(path)
        if name[:6].isdigit() and name[6:].startswith(".m3u8"):
            chunks.add(int(name[:6]))
    return chunks


_LOCAL = {}   # experiment db -> (mtime, {identity: {chunk: local identity}})


def _single_animal(experiment):
    try:
        return compat.get_number_of_animals(experiment) == 1
    except Exception:   # noqa: BLE001  (no conf readable: treat as a group, as before)
        return False


def local_identities(fly):
    """{chunk: local identity} of the fly (CONCATENATION_VAL when there is one, else CONCATENATION), as leg_queue_movies.py;
    a single-animal experiment's fly (identity 0) has local identity 0 in every chunk of the table"""
    experiment, identity = fly.split("__")
    db = os.path.join(E.get_basedir(experiment), experiment + ".db")
    mtime = os.path.getmtime(db)
    hit = _LOCAL.get(db)
    if not hit or hit[0] != mtime:
        with closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as c:
            tables = {t[0] for t in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            table = "CONCATENATION_VAL" if "CONCATENATION_VAL" in tables else "CONCATENATION"
            rows = c.execute(f"SELECT identity, chunk, local_identity FROM {table}").fetchall()
        per = {}
        if _single_animal(experiment):
            # one fly: identity 0, crops in single_animal/000 (flyhostel reads IDENTITY for these, as FlyHostelLoader),
            # while CONCATENATION numbers it 1 with local identity 0 or 1
            per[0] = {int(chunk): 0 for _, chunk, _ in rows if chunk is not None}
        else:
            for ident, chunk, lid in rows:
                if ident is None or chunk is None or lid is None:
                    continue
                per.setdefault(int(ident), {})[int(chunk)] = int(lid)
        hit = _LOCAL[db] = (mtime, per)
    return hit[1].get(int(identity), {})


def source_mp4(fly, chunk, lid):
    experiment = fly.split("__")[0]
    return os.path.join(E.get_basedir(experiment), "flyhostel", "single_animal", f"{lid:03d}", f"{chunk:06d}.mp4")


# ── encoding ─────────────────────────────────────────────────────────────────────────────────────────────────────────────

class Encoder:
    """One job per (fly, chunk): queued -> running -> done / failed (reason kept until the server restarts)"""

    def __init__(self, workers=None):
        self.workers = workers or lab_paths.CLIP_ENCODE_WORKERS
        self.lock = threading.Lock()
        self.wake = threading.Condition(self.lock)
        self.heap = []                 # (-request, position, n, key)
        self.state = {}                # key -> "queued" | "running"
        self.failed = {}               # key -> reason
        self.seconds = []              # encode times
        self.fly_locks = {}
        self.counter = itertools.count()
        self.requests = itertools.count(1)
        self.threads = []

    def _start(self):
        self.threads = [t for t in self.threads if t.is_alive()]
        while len(self.threads) < self.workers:
            t = threading.Thread(target=self._run, daemon=True, name="clip-encoder")
            t.start()
            self.threads.append(t)

    def request_id(self):
        return next(self.requests)

    def submit(self, key, request_id, position):
        """Queue (fly, chunk) unless it is queued / running / failed; a newer request moves it ahead"""
        with self.lock:
            if key in self.failed or self.state.get(key) == "running":
                return
            self.state[key] = "queued"
            heapq.heappush(self.heap, (-request_id, position, next(self.counter), key))
            self._start()
            self.wake.notify()

    def status(self, key):
        with self.lock:
            if key in self.failed:
                return "failed", self.failed[key]
            return self.state.get(key), None

    def fly_lock(self, fly):
        with self.lock:
            return self.fly_locks.setdefault(fly, threading.Lock())

    def _run(self):
        while True:
            with self.lock:
                while True:
                    while self.heap and self.state.get(self.heap[0][3]) != "queued":
                        heapq.heappop(self.heap)          # done, or an older copy of a moved-up entry
                    if self.heap:
                        key = heapq.heappop(self.heap)[3]
                        self.state[key] = "running"
                        break
                    self.wake.wait()
            t0 = datetime.datetime.now()
            try:
                encode_chunk(*key, lock=self.fly_lock(key[0]))
                with self.lock:
                    self.seconds.append((datetime.datetime.now() - t0).total_seconds())
                    del self.seconds[:-50]
            except Exception as error:     # noqa: BLE001 - any failure: the event is skipped, with the reason
                logger.warning("encoding chunk %s of %s failed: %s", key[1], key[0], error)
                with self.lock:
                    self.failed[key] = str(error)[-400:]
            finally:
                with self.lock:
                    self.state.pop(key, None)


ENCODER = Encoder()


def _blank(d, framerate):
    path = os.path.join(d, "blank.ts")
    if os.path.exists(path):
        return
    tmp = os.path.join(d, f".blank.{os.getpid()}.{threading.get_ident()}.ts")
    subprocess.run(["nice", "-n", "10", ffmpeg(), "-v", "error", "-nostdin", "-y", "-f", "lavfi",
                    "-i", f"color=c=gray:s=100x100:r={framerate}", "-t", str(SEGMENT_S), "-g", "150", "-profile:v", "baseline",
                    "-level", "3.0", "-c:v", "libx264", "-preset", "veryfast", "-f", "mpegts", tmp],
                   check=True, capture_output=True)
    os.replace(tmp, path)


def encode_chunk(fly, chunk, lock=None):
    """Encode one chunk into the fly's partial movie (or start one) and write movie.m3u8 again. Returns "kept" / "ok"."""
    kind = movie_kind(fly)
    if kind == "full":
        return "kept"
    props = E._properties(fly)
    if props["first_chunk"] is None:
        raise RuntimeError("no motionmapper feather: frames cannot be placed in a movie")
    local = local_identities(fly)
    if chunk not in local:
        raise RuntimeError(f"chunk {chunk} is not in the fly's CONCATENATION")
    d = movie_dir(fly)
    os.makedirs(d, exist_ok=True)
    out = chunk_playlist(fly, chunk)
    result = "kept"
    if not os.path.exists(out):
        source = source_mp4(fly, chunk, local[chunk])
        if not os.path.exists(source):
            raise RuntimeError(f"no single_animal video {source}")
        work = tempfile.mkdtemp(prefix=f".encoding-{chunk:06d}-", dir=d)
        try:
            name = f"{chunk:06d}.m3u8.tmp.m3u8"
            r = subprocess.run(["nice", "-n", "10", ffmpeg(), "-v", "error", "-nostdin", "-y", "-i", source,
                                "-r", str(props["framerate"]), "-threads", str(lab_paths.CLIP_ENCODE_THREADS)]
                               + ENCODE + [os.path.join(work, name)], capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError(f"ffmpeg: {r.stderr.strip()[-300:]}")
            segments = sorted(f for f in os.listdir(work) if f.endswith(".ts"))
            if not segments:
                raise RuntimeError("ffmpeg wrote no segment")
            for f in segments:                    # not listed by any playlist yet
                os.replace(os.path.join(work, f), os.path.join(d, f))
            os.replace(os.path.join(work, name), out)
            result = "ok"
        finally:
            shutil.rmtree(work, ignore_errors=True)
    with (lock or threading.Lock()):
        if movie_kind(fly) == "full":            # the pipeline finished it meanwhile
            return "kept"
        _blank(d, props["framerate"])
        write_playlist(fly, props, local)
    return result


def write_playlist(fly, props, local):
    """movie.m3u8 from first to last chunk: the chunks encoded (now or before), a blank segment for the others"""
    d = movie_dir(fly)
    per_chunk = int(round(props["chunksize"] / props["framerate"] / SEGMENT_S))
    first = int(props["first_chunk"])
    last = max(local) if local else first
    old = E._playlist(fly)
    if old:     # never shorten a movie: the times of the client's playlist stay valid
        chunk_s = props["chunksize"] / props["framerate"]
        last = max(last, first + int(round(E.playlist_duration(old) / chunk_s)) - 1)
    done = sorted(int(f[:6]) for f in os.listdir(d) if f[:6].isdigit() and f.endswith(".m3u8") and f[6:] == ".m3u8")
    lines = ["#EXTM3U", "#EXT-X-VERSION:3", f"#EXT-X-TARGETDURATION:{SEGMENT_S}", "#EXT-X-MEDIA-SEQUENCE:0"]
    for c in range(first, last + 1):
        if c in done:
            with open(os.path.join(d, f"{c:06d}.m3u8")) as fh:
                body = [x.strip() for x in fh if x.startswith("#EXTINF") or x.strip().endswith(".ts")]
            n = sum(x.startswith("#EXTINF") for x in body)
            if n != per_chunk:
                logger.warning("%s chunk %s: %s segments, not %s: the movie times after it are off", fly, c, n, per_chunk)
            lines += body + ["#EXT-X-DISCONTINUITY"]
        else:
            lines += [f"#EXTINF:{SEGMENT_S:.6f},", "blank.ts", "#EXT-X-DISCONTINUITY"] * per_chunk
    lines.append("#EXT-X-ENDLIST")
    tmp = os.path.join(d, f".movie.m3u8.{os.getpid()}.tmp")
    with open(tmp, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    partial_tmp = os.path.join(d, f".PARTIAL.{os.getpid()}.tmp")
    with open(partial_tmp, "w") as fh:
        json.dump({"note": PARTIAL_NOTE, "chunks": [c for c in done if first <= c <= last],
                   "made": datetime.datetime.now().isoformat(timespec="seconds")}, fh)
    os.replace(partial_tmp, os.path.join(d, "PARTIAL"))     # PARTIAL first: movie.m3u8 is never there without it
    os.replace(tmp, os.path.join(d, "movie.m3u8"))


# ── status of an event ──────────────────────────────────────────────────────────────────────────────────────────────────

def _chunks(experiment, zt0, zt1, chunksize):
    f0 = E.zt_to_frame(experiment, zt0)
    try:
        f1 = E.zt_to_frame(experiment, zt1)
    except ValueError:      # after the end of the recording
        f1 = f0
    return list(range(f0 // chunksize, max(f0, f1) // chunksize + 1))


def _frame_chunks(f0, f1, chunksize):
    return list(range(max(0, int(f0)) // chunksize, max(int(f0), int(f1)) // chunksize + 1))


def event_status(fly, start, end, pad=DEFAULT_PAD_S, encode=False, request_id=0, position=0, frames=None):
    """See the module docstring. Returns {state, reason, chunks, waiting, version}. frames = (first, last) frame numbers of
    the event when known (the deepethogram bouts' frame_start / frame_end): used instead of mapping start / end"""
    experiment = fly.split("__")[0]
    out = {"fly": fly, "start": start, "end": end, "state": None, "reason": None, "chunks": [], "waiting": []}
    try:
        props = E._properties(fly)
        if props["first_chunk"] is None:
            out.update(state="no_video", reason="no motionmapper feather: the event cannot be placed in a movie")
            return out
        cs = props["chunksize"]
        if frames is not None:
            margin = int(round(pad * props["framerate"]))
            core = _frame_chunks(frames[0], frames[1], cs)
            clip = sorted(set(core) | set(_frame_chunks(frames[0] - margin, frames[1] + margin, cs)))
        else:
            core = _chunks(experiment, start, end, cs)
            clip = sorted(set(core) | set(_chunks(experiment, max(0.0, start - pad), end + pad, cs)))
        out["chunks"] = core
        if min(core) < props["first_chunk"]:
            out.update(state="no_video", reason=f"the event is before the fly's movie (chunk {props['first_chunk']})")
            return out
        kind = movie_kind(fly)
        if kind == "full":
            m0 = E._movie_time(fly, frames[0] if frames is not None else E.zt_to_frame(experiment, start))
            ok = 0 <= m0 <= E._movie_duration(fly)
            out.update(state="ready" if ok else "no_video", reason=None if ok else "the event is outside the fly's movie")
            return _versioned(out, fly)
        encoded = encoded_chunks(fly) if kind == "partial" else set()
        local = local_identities(fly)
        missing = [c for c in clip if c not in encoded and c >= props["first_chunk"]]
        waiting, reasons, can = [], [], []
        for c in missing:
            essential = c in core
            state, reason = ENCODER.status((fly, c))
            if state == "failed":
                if essential:
                    reasons.append(f"chunk {c}: encoding failed ({reason})")
                continue
            if state in ("queued", "running"):
                waiting.append((c, state))
                continue
            if c not in local:
                if essential:
                    reasons.append(f"chunk {c} is not tracked for this fly")
                continue
            if not os.path.exists(source_mp4(fly, c, local[c])):
                if essential:
                    reasons.append(f"no single_animal video of chunk {c} (local identity {local[c]})")
                continue
            can.append(c)
        if reasons:
            out.update(state="no_video", reason="; ".join(reasons))
            return out
        if encode:
            for c in can:
                ENCODER.submit((fly, c), request_id, position)
                waiting.append((c, ENCODER.status((fly, c))[0] or "queued"))
            can = []
        out["waiting"] = [c for c, _ in waiting]
        if any(s == "running" for _, s in waiting):
            out["state"] = "encoding"
        elif waiting:
            out["state"] = "queued"
        elif can:
            out["state"] = "missing"
        else:
            out["state"] = "ready"
        return _versioned(out, fly)
    except Exception as error:     # noqa: BLE001
        logger.warning("clip status of %s %s: %s", fly, start, error)
        out.update(state="no_video", reason=str(error))
        return out


def _versioned(out, fly):
    stamp = E._movie_stamp(fly)
    out["version"] = str(stamp[0]) if stamp else None   # a string: ns do not fit in a JS number
    return out


def register_clip_movies(app):
    @app.route("/api/clips/status", methods=["POST"])
    def clips_status():
        """{"events": [{fly, start, end, frame_start?, frame_end?}] in the order they will be shown (the one shown first), "pad" (s around them, default 10),
        "encode" (queue the missing chunks, default true)} -> {"events": [{fly, start, end, state, reason, chunks, waiting,
        version}], "encoder": {queued, running, failed, workers, seconds}}"""
        body = request.get_json(silent=True) or {}
        events = body.get("events") or []
        if not isinstance(events, list) or len(events) > MAX_EVENTS:
            return jsonify({"error": f"events: a list of at most {MAX_EVENTS}"}), 400
        pad = max(0.0, min(120.0, float(body.get("pad", DEFAULT_PAD_S) or 0)))
        encode = bool(body.get("encode", True))
        rid = ENCODER.request_id()
        out = []
        for position, e in enumerate(events):
            fly = str(e.get("fly", ""))
            if not E.FLY_PATTERN.match(fly):
                out.append({"fly": fly, "state": "no_video", "reason": "not a fly id"})
                continue
            frames = None
            if e.get("frame_start") is not None and e.get("frame_end") is not None:
                frames = (int(e["frame_start"]), int(e["frame_end"]))
            out.append(event_status(fly, float(e["start"]), float(e["end"]), pad=pad, encode=encode, request_id=rid,
                                    position=position, frames=frames))
        return jsonify({"events": out, "encoder": encoder_info()})


def encoder_info():
    with ENCODER.lock:
        states = list(ENCODER.state.values())
        seconds = list(ENCODER.seconds)
        return {"queued": states.count("queued"), "running": states.count("running"), "failed": len(ENCODER.failed),
                "workers": ENCODER.workers, "seconds": round(sum(seconds) / len(seconds), 2) if seconds else None}
