"""
ethogram_movie.py  —  the Ethograms tab's "Make movie" button: a movie of the selected fly over the stretch of its ethogram shown
(or selected), made on demand, played next to the ethogram in sync, kept a few days in a cache folder.

Source: the fly's single-fly crop (flyhostel/single_animal/<local id>/<chunk>.mp4, local id from CONCATENATION(_VAL) as
clip_movies.local_identities), the video the pose and so the behaviours were computed from; see ethogram_movie_render.py, which
draws it in a child process (nice 19) like the review clips: fly number and speed on screen, the behaviour of the second, ZT,
frame, the stretch's ethogram with a playhead. Video time v shows movie time start + v x speed (no card, no holds), which is how
the client keeps the ethogram's cursor on it.

Speed: 1, 2, 4 … 128x; "auto" = the slowest giving at most TARGET_VIDEO_S of video. Stretches up to MAX_RANGE_S.

Cache ($ETHOGRAM_MOVIE_CACHE, default ~/.cache/idtrackerai-validator/ethogram_movies): <fly>/<key>.mp4 + <key>.json, key = hash
of fly, stretch, speed, RENDER_VERSION, the ethogram file's mtime and the crop videos' size / mtime: the same request reuses a
movie while it is fresh (younger than $ETHOGRAM_MOVIE_MAX_AGE_H, default 72 h) and its sources unchanged. `cleanup` deletes
movies older than that, then the oldest while the folder holds more than $ETHOGRAM_MOVIE_GB (5), and work folders of crashed
runs; it runs at start, before every new movie and every hour. It only ever removes files named <16 hex>.mp4 / .json /
.mp4.part.mp4 and `.work-<key>-*` folders, inside <fly id> folders of the cache folder, never through a link: nothing else.

Routes (fly = <experiment>__<NN>):
    GET    /api/ethogram/<fly>/movies               fresh movies of the fly (newest first), the ones being made, settings
    POST   /api/ethogram/<fly>/movies               {"start", "end" (movie s), "speed": "auto" | n} -> 200 {movie, reused}
                                                    when a fresh one exists, else 202 the job (`result` = the movie)
    GET    /api/ethogram/<fly>/movies/<key>.mp4     the file (Range requests)
    DELETE /api/ethogram/<fly>/movies/<key>
"""
import hashlib
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time

from flask import jsonify, request, send_file

from idtrackerai_validator_server import lab_paths
from idtrackerai_validator_server.ethogram import FLY_PATTERN      # flyhostel: left out without it (app._optional)
from idtrackerai_validator_server.oscompat import end_tree, new_session

logger = logging.getLogger(__name__)

RENDER_VERSION = 1
SPEEDS = (1, 2, 4, 8, 16, 32, 64, 128)
TARGET_VIDEO_S = 300          # auto speed: at most 5 min of video
MAX_RANGE_S = 6 * 3600
MIN_RANGE_S = 2
CLEAN_EVERY_S = 3600
STALE_WORK_S = 6 * 3600       # a work folder this old belongs to no running process (one movie takes minutes)
KEY_RE = re.compile(r"^[0-9a-f]{16}$")
FILE_RE = re.compile(r"^(?P<key>[0-9a-f]{16})\.(?:mp4|json|mp4\.part\.mp4)$")
WORK_RE = re.compile(r"^\.work-[0-9a-f]{16}-[A-Za-z0-9_]+$")

_lock = threading.Lock()
_making = {}                  # key -> (job, info of the request)
_slots = threading.BoundedSemaphore(max(1, int(lab_paths.ETHOGRAM_MOVIE_WORKERS)))
_cleaner = None


def cache_root():
    return lab_paths.ETHOGRAM_MOVIE_CACHE


def max_age_s():
    return float(lab_paths.ETHOGRAM_MOVIE_MAX_AGE_H) * 3600


def max_bytes():
    return float(lab_paths.ETHOGRAM_MOVIE_GB) * 1e9


def settings():
    return {"speeds": list(SPEEDS), "target_video_s": TARGET_VIDEO_S, "max_range_s": MAX_RANGE_S, "min_range_s": MIN_RANGE_S,
            "max_age_h": float(lab_paths.ETHOGRAM_MOVIE_MAX_AGE_H), "max_gb": float(lab_paths.ETHOGRAM_MOVIE_GB),
            "source": "single-fly crop (flyhostel/single_animal)"}


def auto_speed(seconds):
    for s in SPEEDS:
        if seconds / s <= TARGET_VIDEO_S:
            return s
    return SPEEDS[-1]


def fly_dir(fly):
    return os.path.join(cache_root(), fly)


# ── cleanup ────────────────────────────────────────────────────────────────────────────────────────────────────────────

def _inside(path, root_real):
    """path's folder resolves inside the cache folder and path itself is no link"""
    return (not os.path.islink(path)
            and os.path.realpath(os.path.dirname(path)).startswith(root_real + os.sep))


def cleanup(now=None, keep=()):
    """Delete expired movies, then the oldest above the size cap, stale work folders, empty fly folders.
    keep: keys never deleted now (being made). Returns {removed: [paths], kept_bytes}"""
    now = time.time() if now is None else now
    root = cache_root()
    removed, movies = [], []
    if not root or not os.path.isdir(root) or os.path.islink(root):
        return {"removed": removed, "kept_bytes": 0}
    root_real = os.path.realpath(root)
    if root_real in ("/", os.path.realpath(os.path.expanduser("~"))):
        logger.error("ethogram movie cache %s is not a folder of its own: nothing deleted", root)
        return {"removed": removed, "kept_bytes": 0}
    with _lock:
        keep = set(keep) | {k for k, j in _making.items() if j.status == "running"}

    def rm(path):
        if _inside(path, root_real) and os.path.isfile(path):
            os.unlink(path)
            removed.append(path)

    for d in os.scandir(root):
        if not FLY_PATTERN.match(d.name) or not d.is_dir(follow_symlinks=False):
            continue
        groups = {}
        for e in os.scandir(d.path):
            if e.is_symlink():
                continue
            if WORK_RE.match(e.name) and e.is_dir(follow_symlinks=False):
                key = e.name[6:22]
                if key not in keep and now - e.stat(follow_symlinks=False).st_mtime > STALE_WORK_S and _inside(e.path, root_real):
                    shutil.rmtree(e.path, ignore_errors=True)
                    removed.append(e.path)
                continue
            m = FILE_RE.match(e.name)
            if m and e.is_file(follow_symlinks=False):
                groups.setdefault(m["key"], []).append(e)
        for key, entries in groups.items():
            made = None
            for e in entries:
                if e.name.endswith(".json"):
                    try:
                        with open(e.path) as handle:
                            made = float(json.load(handle)["made"])
                    except (OSError, ValueError, KeyError, TypeError):
                        made = None
            if made is None:
                made = min(e.stat(follow_symlinks=False).st_mtime for e in entries)
            size = sum(e.stat(follow_symlinks=False).st_size for e in entries)
            complete = {e.name for e in entries} >= {key + ".mp4", key + ".json"}
            movies.append({"key": key, "paths": [e.path for e in entries], "made": made, "bytes": size, "complete": complete})
    total = sum(m["bytes"] for m in movies)
    limit_age, limit_bytes = max_age_s(), max_bytes()
    for m in sorted(movies, key=lambda m: m["made"]):
        if m["key"] in keep:
            continue
        # expired, or a leftover of a crash (no json, an hour old), or over the cap (oldest first)
        if now - m["made"] > limit_age or (not m["complete"] and now - m["made"] > 3600) or total > limit_bytes:
            for p in m["paths"]:
                rm(p)
            total -= m["bytes"]
    for d in os.scandir(root):
        if FLY_PATTERN.match(d.name) and d.is_dir(follow_symlinks=False) and not os.listdir(d.path):
            try:
                os.rmdir(d.path)
            except OSError:
                pass
    if removed:
        logger.info("ethogram movies: removed %d files, %.1f MB kept", len(removed), total / 1e6)
    return {"removed": removed, "kept_bytes": total}


def _clean_loop():
    while True:
        time.sleep(CLEAN_EVERY_S)
        try:
            cleanup()
        except Exception:      # noqa: BLE001 - never stop the loop
            logger.exception("ethogram movie cleanup failed")


# ── movies ─────────────────────────────────────────────────────────────────────────────────────────────────────────────

def _read_info(fly, key):
    path = os.path.join(fly_dir(fly), key + ".json")
    try:
        with open(path) as handle:
            info = json.load(handle)
    except (OSError, ValueError):
        return None
    if not os.path.isfile(os.path.join(fly_dir(fly), key + ".mp4")):
        return None
    return info


def _fresh(info, now=None):
    return info is not None and (time.time() if now is None else now) - float(info.get("made", 0)) <= max_age_s()


def _public(info, now=None):
    now = time.time() if now is None else now
    out = {k: info.get(k) for k in ("key", "fly", "start", "end", "speed", "seconds", "frames", "fps", "bytes", "made", "width",
                                    "height", "zt0", "missing_chunks", "source")}
    out["url"] = f"/api/ethogram/{info['fly']}/movies/{info['key']}.mp4"
    out["expires"] = float(info["made"]) + max_age_s()
    return out


def list_movies(fly):
    d = fly_dir(fly)
    if not os.path.isdir(d):
        return []
    out = []
    for name in os.listdir(d):
        if name.endswith(".json") and KEY_RE.match(name[:-5]):
            info = _read_info(fly, name[:-5])
            if _fresh(info):
                out.append(_public(info))
    return sorted(out, key=lambda m: -m["made"])


def plan(fly, start, end, speed):
    """The render request (without `out`) and its key. ValueError: nothing to show"""
    from idtrackerai_validator_server import clip_movies as C
    from idtrackerai_validator_server import ethogram as E
    props = E._properties(fly)
    if props["first_chunk"] is None:
        raise ValueError(f"{fly}: no ethogram time axis (no motionmapper feather or activity ethogram)")
    track = E.track(fly)
    n = len(track["codes"])
    start, end = max(0.0, float(start)), min(float(end), float(n))
    if end - start < MIN_RANGE_S:
        raise ValueError(f"the stretch must be at least {MIN_RANGE_S} s of the ethogram (0 to {n} s)")
    if end - start > MAX_RANGE_S + 1e-6:
        raise ValueError(f"the stretch is {(end - start) / 3600:.1f} h: at most {MAX_RANGE_S / 3600:.0f} h at once")
    speed = auto_speed(end - start) if speed in (None, "", "auto") else float(speed)
    if speed not in SPEEDS:
        raise ValueError(f"speed must be auto or one of {', '.join(map(str, SPEEDS))}")
    speed = int(speed)
    framerate, chunksize = float(props["framerate"]), int(props["chunksize"])
    first_frame = int(props["first_chunk"]) * chunksize
    f0 = int(math.floor(first_frame + start * framerate))
    f1 = max(f0, int(math.ceil(first_frame + end * framerate)) - 1)      # the last frame shown, before `end`
    local = C.local_identities(fly)
    sources, stamps, missing = [], [], []
    for chunk in range(f0 // chunksize, f1 // chunksize + 1):
        if chunk not in local:
            sources.append([chunk, None, f"chunk {chunk} is not tracked for this fly"])
            missing.append(chunk)
            continue
        path = C.source_mp4(fly, chunk, local[chunk])
        try:
            st = os.stat(path)
        except OSError:
            sources.append([chunk, None, f"no single_animal video of chunk {chunk} (local identity {local[chunk]})"])
            missing.append(chunk)
            continue
        sources.append([chunk, path, None])
        stamps.append([chunk, path, st.st_size, st.st_mtime_ns])
    if len(missing) == len(sources):
        raise ValueError(f"{fly} has no single-fly crop video (flyhostel/single_animal) in this stretch: "
                         + "; ".join(s[2] for s in sources[:3]))
    code0 = int(math.floor(start))
    code1 = int(math.ceil(end))
    experiment, identity = fly.split("__")
    req = {"fly": fly, "identity": int(identity), "experiment": experiment, "start": round(start, 3), "end": round(end, 3),
           "speed": speed, "framerate": framerate, "chunksize": chunksize, "first_frame": first_frame, "sources": sources,
           "code0": code0, "codes": track["codes"][code0:code1], "scores": track["scores"][code0:code1],
           "behaviors": track["behaviors"], "kind": track["kind"], "zt0": track["zt0"], "track_source": track["source"]}
    stamp = [RENDER_VERSION, fly, req["start"], req["end"], speed, track["source"], track["codes"][code0:code1], stamps]
    key = hashlib.sha1(json.dumps(stamp).encode()).hexdigest()[:16]
    return req, key, missing


def render(fly, key, req, missing, on_progress=lambda p: None):
    """Draw the movie in a child process into the cache; its info"""
    from idtrackerai_validator_server.conflict_video import child_env
    from idtrackerai_validator_server.processes import Tail
    folder = fly_dir(fly)
    os.makedirs(folder, exist_ok=True)
    with _slots:
        work = tempfile.mkdtemp(prefix=f".work-{key}-", dir=folder)
        try:
            req = {**req, "out": os.path.join(work, "movie.mp4"), "threads": 2}
            with open(os.path.join(work, "request.json"), "w") as handle:
                json.dump(req, handle)
            t0 = time.time()
            process = subprocess.Popen([sys.executable, *(["-s"] if sys.flags.no_user_site else []), "-m",
                                        "idtrackerai_validator_server.ethogram_movie_render", "request.json"],
                                       stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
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
                logger.error("ethogram_movie_render: %s", tail.text())
                raise RuntimeError(error or f"the movie process ended with exit code {code}: {tail.text()}")
            info = {**result, "key": key, "fly": fly, "start": req["start"], "end": req["end"], "speed": req["speed"],
                    "zt0": req["zt0"], "made": time.time(), "took_s": round(time.time() - t0, 1), "missing_chunks": missing,
                    "source": "single_animal", "render_version": RENDER_VERSION}
            os.replace(req["out"], os.path.join(folder, key + ".mp4"))
            with open(os.path.join(work, "movie.json"), "w") as handle:
                json.dump(info, handle)
            os.replace(os.path.join(work, "movie.json"), os.path.join(folder, key + ".json"))
            return info
        finally:
            shutil.rmtree(work, ignore_errors=True)


def start_movie(fly, start, end, speed="auto"):
    """-> ("movie", info) when a fresh one exists, else ("job", job) (a running one for the same movie, or a new one)"""
    from idtrackerai_validator_server.jobs import start_job
    req, key, missing = plan(fly, start, end, speed)
    info = _read_info(fly, key)
    if _fresh(info):
        return "movie", _public(info)
    try:
        cleanup(keep=[key])
    except Exception:      # noqa: BLE001
        logger.exception("ethogram movie cleanup failed")
    with _lock:       # held until the job is in _making: its thread takes it to leave
        running = _making.get(key)
        if running and running.status == "running":
            return "job", running

        def work(job):
            try:
                job.update(0, status="running")
                info = render(fly, key, req, missing, on_progress=lambda p: job.update(0, progress=p))
                job.update(0, status="done", progress=1.0)
                job.result = {"movie": _public(info)}
            finally:
                with _lock:
                    if _making.get(key) is job:
                        del _making[key]

        label = f"{req['start']:.0f}–{req['end']:.0f} s at {req['speed']}x"
        job = start_job(f"{fly}: movie {label}", [label], work)
        _making[key] = job
    return "job", job


def making(fly):
    with _lock:
        return [{"key": k, "job": j.id} for k, j in _making.items() if j.status == "running" and j.title.startswith(fly + ":")]


def register_ethogram_movie(app):
    global _cleaner

    def bad(fly):
        return None if FLY_PATTERN.match(fly) else (jsonify({"error": f"invalid fly id {fly}"}), 400)

    @app.route("/api/ethogram/<fly>/movies", methods=["GET"])
    def ethogram_movies(fly):
        return bad(fly) or jsonify({"movies": list_movies(fly), "making": making(fly), "settings": settings()})

    @app.route("/api/ethogram/<fly>/movies", methods=["POST"])
    def ethogram_movie_make(fly):
        if bad(fly):
            return bad(fly)
        body = request.get_json(silent=True) or {}
        try:
            start, end = float(body["start"]), float(body["end"])
            kind, value = start_movie(fly, start, end, body.get("speed", "auto"))
        except (KeyError, TypeError, ValueError) as error:
            return jsonify({"error": str(error) if not isinstance(error, KeyError) else f"missing {error}"}), 400
        except FileNotFoundError as error:
            return jsonify({"error": str(error)}), 404
        if kind == "movie":
            return jsonify({"movie": value, "reused": True})
        return jsonify(value.to_dict()), 202

    @app.route("/api/ethogram/<fly>/movies/<key>.mp4", methods=["GET"])
    def ethogram_movie_file(fly, key):
        if bad(fly):
            return bad(fly)
        if not KEY_RE.match(key) or not _fresh(_read_info(fly, key)):
            return jsonify({"error": "no such movie (it may have been deleted after its time)"}), 404
        response = send_file(os.path.join(fly_dir(fly), key + ".mp4"), mimetype="video/mp4", conditional=True,
                             as_attachment=request.args.get("download") == "1", download_name=f"{fly}_movie_{key}.mp4")
        response.headers["Cache-Control"] = "private, max-age=3600"
        return response

    @app.route("/api/ethogram/<fly>/movies/<key>", methods=["DELETE"])
    def ethogram_movie_delete(fly, key):
        if bad(fly):
            return bad(fly)
        if not KEY_RE.match(key):
            return jsonify({"error": "bad key"}), 400
        with _lock:
            if key in _making:
                return jsonify({"error": "being made"}), 409
        root_real = os.path.realpath(cache_root())
        removed = 0
        for suffix in (".mp4", ".json"):
            path = os.path.join(fly_dir(fly), key + suffix)
            if os.path.isfile(path) and _inside(path, root_real):
                os.unlink(path)
                removed += 1
        return jsonify({"removed": removed})

    try:
        cleanup()
    except Exception:      # noqa: BLE001
        logger.exception("ethogram movie cleanup failed")
    if _cleaner is None:
        _cleaner = threading.Thread(target=_clean_loop, daemon=True, name="ethogram-movie-cleanup")
        _cleaner.start()
