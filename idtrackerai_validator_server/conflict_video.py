"""register_conflict_video(app, get_state): the Annotate tab's videos of the most doubtful scenes of the loaded experiment,
/api/annotate/conflict_video*. Made on demand only.

Which scenes: conflict_scenes.py (what the swap check, Check labels, the merged-flies flags and the uncertain frames found, put
together and ranked); drawn by conflict_render.py; both in a process of its own, conflict_make.py, at the lowest CPU and disk
priority. Nothing is written beside the experiment: the videos are in $CONFLICT_VIDEO_CACHE/<flat name>/<id>.mp4 with their
scenes in <id>.json, the oldest deleted once all together take more than $CONFLICT_VIDEO_GB.

A video shows the boxes and tables of when it was made: `outdated` says what was saved or written since, per scene `changed`."""
import json
import logging
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from contextlib import closing

from idtrackerai_validator_server import conflict_scenes, lab_paths
from idtrackerai_validator_server.experiments import to_flat
from idtrackerai_validator_server.oscompat import end_tree, new_session

logger = logging.getLogger(__name__)

CACHE_DIR = lab_paths.CONFLICT_VIDEO_CACHE
MAX_BYTES = float(lab_paths.CONFLICT_VIDEO_GB) * 1e9
DEFAULT_SCENES, MAX_SCENES = 20, 100
STOP_GRACE_S = 10
# until a video was made here: on FlyHostel3_12X_2026-11-10 (docs/conflict_video_2026-12.md)
BYTES_PER_S, DRAW_S, LOOK_S = 180_000, 30, 280

_lock = threading.Lock()
_running = {}              # flat name -> [job, process or None, asked to stop?]


# ---- the cache ----------------------------------------------------------------------------------------------------

def folder(flat):
    return os.path.join(CACHE_DIR, flat)


def videos(flat):
    """The kept videos of an experiment, newest first"""
    out = []
    try:
        names = os.listdir(folder(flat))
    except OSError:
        return out
    for name in names:
        if name.endswith(".json") and os.path.exists(os.path.join(folder(flat), name[:-5] + ".mp4")):
            try:
                with open(os.path.join(folder(flat), name)) as handle:
                    out.append(json.load(handle))
            except (OSError, ValueError) as error:
                logger.warning("%s cannot be read: %s", name, error)
    return sorted(out, key=lambda v: -v["made"])


def delete(flat, video_id):
    for end in (".mp4", ".json"):
        try:
            os.unlink(os.path.join(folder(flat), video_id + end))
        except FileNotFoundError:
            pass


def prune(keep=None, most=None):
    """Delete the oldest videos, of any experiment, while all together take more than `most` bytes; never `keep` (flat, id)"""
    most = MAX_BYTES if most is None else most
    found = []
    try:
        flats = os.listdir(CACHE_DIR)
    except OSError:
        return
    for flat in flats:
        if os.path.isdir(folder(flat)):
            for name in os.listdir(folder(flat)):
                if name.endswith(".mp4"):
                    st = os.stat(os.path.join(folder(flat), name))
                    found.append((st.st_mtime, st.st_size, flat, name[:-4]))
    total = sum(f[1] for f in found)
    for _, size, flat, video_id in sorted(found):
        if total <= most:
            break
        if (flat, video_id) != keep:
            logger.info("Deleting the video %s of %s: more than %.1f GB of them", video_id, flat, most / 1e9)
            delete(flat, video_id)
            total -= size


def clean_work():
    """Work folders of videos that were being made when the server was killed"""
    try:
        names = os.listdir(CACHE_DIR)
    except OSError:
        return
    for name in names:
        path = os.path.join(CACHE_DIR, name)
        if name.startswith(".work-") and time.time() - os.path.getmtime(path) > 86400:
            shutil.rmtree(path, ignore_errors=True)


# ---- what it was made from ------------------------------------------------------------------------------------------

def made_from(sidecar, dbfile):
    """Changes whenever boxes are saved, proposals made or the database written"""
    db = os.stat(dbfile)
    out = {"database": [db.st_mtime_ns, db.st_size], "log": 0, "saved": 0, "proposals": None}
    if os.path.exists(sidecar):
        with closing(sqlite3.connect(f"file:{sidecar}?mode=ro", uri=True, timeout=10)) as con:
            out["log"] = con.execute("SELECT MAX(rowid) FROM log").fetchone()[0] or 0
            out["saved"] = con.execute("SELECT COUNT(*) FROM frames").fetchone()[0]
            out["proposals"] = con.execute("SELECT MAX(t) FROM proposal_runs").fetchone()[0]
    return out


def changes(video, now, sidecar):
    """(why the video is outdated, or None; the numbers of its scenes with boxes saved in them since)"""
    before, why = video["made_from"], []
    scenes = set()
    if now["log"] != before["log"] or now["saved"] != before["saved"]:
        frames = []
        with closing(sqlite3.connect(f"file:{sidecar}?mode=ro", uri=True, timeout=10)) as con:
            frames = [r[0] for r in con.execute("SELECT DISTINCT frame_number FROM log WHERE rowid > ?", (before["log"],))]
        for s in video["scenes"]:
            if any(s["first"] <= fn <= s["last"] for fn in frames):
                scenes.add(s["n"])
        why.append(f"{len(frames)} frame{'s were' if len(frames) != 1 else ' was'} saved since" if frames
                   else "the saved boxes changed since")
    if now["proposals"] != before["proposals"]:
        why.append("new proposals were made since")
    if now["database"] != before["database"]:
        why.append("the database (tables) was written since")
    return ", ".join(why) or None, sorted(scenes)


def estimate(framerate, made):
    """What to expect per scene (and for looking for them), from the videos made of this experiment before"""
    last = made[0] if made else None
    n = len(last["scenes"]) if last else 0
    return {"scene_s": round(last["seconds"] / n if n else conflict_scenes.typical_seconds(framerate), 1),
            "scene_bytes": round(last["bytes"] / n) if n else round(conflict_scenes.typical_seconds(framerate) * BYTES_PER_S),
            "draw_s": round((last["made_s"] - last["look_s"]) / n, 1) if n else DRAW_S,
            "look_s": last["look_s"] if n else LOOK_S, "from_before": bool(n)}


# ---- making one -----------------------------------------------------------------------------------------------------

def child_env():
    """One thread per process, whatever the libraries would take"""
    return {**os.environ, **{v: "1" for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")}}


def run_child(request, job, mine):
    """Run conflict_make on the request; what it found. Raises when it fails or is stopped; leaves no process behind."""
    from idtrackerai_validator_server.processes import Tail
    path = os.path.join(request["work"], "request.json")
    with open(path, "w") as handle:
        json.dump(request, handle)
    with _lock:
        if mine[2]:
            raise RuntimeError("stopped")
        process = subprocess.Popen([sys.executable, *(["-s"] if sys.flags.no_user_site else []), "-m",
                                    "idtrackerai_validator_server.conflict_make", path],
                                   stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=child_env(),
                                   cwd=request["work"], **new_session())
        mine[1] = process
    tail, result, error = Tail(process.stderr), None, None
    try:
        for line in process.stdout:
            try:
                said = json.loads(line)
            except ValueError:
                continue
            if "item" in said:
                for i in range(said["item"]):
                    if job.items[i]["status"] != "done":
                        job.update(i, status="done", progress=1.0)
                job.update(said["item"], status="running", progress=said["progress"])
            elif "result" in said:
                result = said
            elif "error" in said:
                error = said["error"]
        code = process.wait()
    finally:
        end_tree(process, STOP_GRACE_S)
    if mine[2]:
        raise RuntimeError("stopped")
    if result is None:
        logger.error("conflict_make: %s", tail.text())
        raise RuntimeError(error or f"the process ended with exit code {code}: {tail.text()}")
    return result


def start(state, options):
    """The job making a video of the state's experiment -> (job, started?)"""
    from idtrackerai_validator_server.box_annotations import sidecar_path, tracked_frame_range
    from idtrackerai_validator_server.jobs import start_job
    flat = to_flat(state["experiment"])
    with _lock:
        if flat in _running:
            return _running[flat][0], False
        video_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
        work = os.path.join(CACHE_DIR, f".work-{flat}-{video_id}")
        mine = [None, None, False]
        sidecar = sidecar_path(state["basedir"])

        def do(job):
            try:
                os.makedirs(work)
                stamp = made_from(sidecar, state["dbfile"])
                first, last = tracked_frame_range(state["dbfile"])
                parts = flat.split("_")
                request = {"experiment": state["experiment"], "flat": flat, "name": " ".join(parts[:3]) + (
                    f" {parts[-1]}" if parts[-1].startswith("arena") else ""), "basedir": state["basedir"], "dbfile": state["dbfile"],
                    "chunksize": state["chunksize"], "n_animals": state["n_animals"], "frame_size": list(state["size"]()),
                    "config": state["config"], "framerate": state["framerate"], "first": first, "last": last, "work": work,
                    "server": os.getpid(), **options}
                job.update(0, status="running")
                said = run_child(request, job, mine)
                os.makedirs(folder(flat), exist_ok=True)
                video = {"id": video_id, "experiment": flat, "made": time.time(), "made_from": stamp, "framerate": state["framerate"],
                         **{k: options[k] for k in ("n", "zt_start", "zt_end", "zt0")}, **said["result"]}
                os.replace(said["video"], os.path.join(folder(flat), video_id + ".mp4"))
                with open(os.path.join(work, "video.json"), "w") as handle:
                    json.dump(video, handle)
                os.replace(os.path.join(work, "video.json"), os.path.join(folder(flat), video_id + ".json"))
                prune(keep=(flat, video_id))
                for i in (0, 1):
                    job.update(i, status="done", progress=1.0)
                job.result = {"video": video_id, "scenes": len(video["scenes"]), "seconds": video["seconds"], "bytes": video["bytes"]}
            except Exception as error:
                for i, item in enumerate(job.items):
                    if item["status"] != "done":
                        job.update(i, status="failed", error=str(error))
                if mine[2]:
                    job.result = {"stopped": True}
                raise
            finally:
                shutil.rmtree(work, ignore_errors=True)
                with _lock:
                    _running.pop(flat, None)

        _running[flat] = mine
        mine[0] = start_job(f"Video of the most doubtful scenes of {flat}", ["Look for doubtful places", "Draw the scenes"], do)
        return mine[0], True


def stop(flat):
    """Stop the video being made of the experiment; False when there is none"""
    with _lock:
        mine = _running.get(flat)
        if mine is None:
            return False
        mine[2] = True
        process = mine[1]
    if process is not None:
        threading.Thread(target=end_tree, args=(process, STOP_GRACE_S), daemon=True).start()
    return True


# ---- routes ---------------------------------------------------------------------------------------------------------

def _hours(value):
    return None if value in (None, "") else float(value)


def register_conflict_video(app, get_state):
    """get_state() -> None (no database) or box_annotations' state with framerate"""
    from flask import jsonify, request, send_file
    from idtrackerai_validator_server.box_annotations import sidecar_path
    from idtrackerai_validator_server.exchange_bundle import bundle_info
    from idtrackerai_validator_server.label_check import read_fine
    clean_work()

    def loaded(asked):
        state = get_state()
        if state is None:
            return None, (jsonify({"error": "load an experiment with a tracking database"}), 400)
        if asked and to_flat(asked) != to_flat(state["experiment"]):
            return None, (jsonify({"error": f"{asked} is no longer the loaded experiment"}), 409)
        return state, None

    def cannot(state):
        """Why no video can be made of this experiment, or None"""
        if bundle_info(state["basedir"]) is not None:
            return "this is a minimal bundle from Drive: it has the frames of its scenes only. The video is made where the whole experiment is"
        if state["n_animals"] < 2:
            return "one fly: nothing to mix up"
        return None

    @app.route("/api/annotate/conflict_video", methods=["GET"])
    def conflict_videos():
        """The videos kept of the loaded experiment (newest first, with `outdated`, per scene `changed` and `fine`), the job
        making one, what to expect of a new one"""
        state, error = loaded(request.args.get("experiment"))
        if error:
            return error
        flat, sidecar = to_flat(state["experiment"]), sidecar_path(state["basedir"])
        kept = videos(flat)
        if kept:
            fine = read_fine(flat)
            try:
                now = made_from(sidecar, state["dbfile"])
            except (OSError, sqlite3.Error) as problem:
                logger.warning("Outdated or not cannot be told: %s", problem)
                now = None
            for v in kept:
                v["outdated"], changed = changes(v, now, sidecar) if now else (None, [])
                for s in v["scenes"]:
                    s["changed"] = s["n"] in changed
                    s["fine"] = bool(s["sigs"]) and all(sig in fine for sig in s["sigs"])
        with _lock:
            mine = _running.get(flat)
        return jsonify({"experiment": flat, "videos": kept, "job": mine[0].to_dict() if mine and mine[0] else None,
                        "estimate": estimate(state["framerate"], kept), "cannot": cannot(state),
                        "default_scenes": DEFAULT_SCENES, "max_scenes": MAX_SCENES})

    @app.route("/api/annotate/conflict_video", methods=["POST"])
    def make_conflict_video():
        """{experiment, scenes, zt_start, zt_end, zt0}: 202 the job making one (409 with the running one)"""
        body = request.get_json(silent=True) or {}
        state, error = loaded(body.get("experiment"))
        if error:
            return error
        if cannot(state):
            return jsonify({"error": cannot(state)}), 400
        try:
            n, zt0 = int(body.get("scenes") or DEFAULT_SCENES), float(body.get("zt0", 12))
            a, b = _hours(body.get("zt_start")), _hours(body.get("zt_end"))
        except (TypeError, ValueError):
            return jsonify({"error": "scenes, zt_start, zt_end and zt0 are numbers"}), 400
        if not 1 <= n <= MAX_SCENES:
            return jsonify({"error": f"1 to {MAX_SCENES} scenes"}), 400
        if a is not None and b is not None and b <= a:
            return jsonify({"error": "the ZT range ends before it starts"}), 400
        job, started = start(state, {"n": n, "zt_start": a, "zt_end": b, "zt0": zt0})
        if not started:
            return jsonify({"error": "a video of this experiment is being made", "job": job.to_dict() if job else None}), 409
        return jsonify({"job": job.to_dict()}), 202

    @app.route("/api/annotate/conflict_video/stop", methods=["POST"])
    def stop_conflict_video():
        state, error = loaded((request.get_json(silent=True) or {}).get("experiment"))
        if error:
            return error
        if not stop(to_flat(state["experiment"])):
            return jsonify({"error": "no video is being made"}), 409
        return jsonify({"stopping": True})

    def path_of(flat, video_id):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", flat) or flat.startswith(".") or not re.fullmatch(r"[0-9a-f-]+", video_id):
            return None
        path = os.path.join(folder(flat), video_id + ".mp4")
        return path if os.path.exists(path) else None

    @app.route("/api/annotate/conflict_video/<flat>/<video_id>.mp4", methods=["GET"])
    def conflict_video_file(flat, video_id):
        """The mp4 (with Range requests, so the player can jump); ?download=1 as an attachment"""
        path = path_of(flat, video_id)
        if path is None:
            return jsonify({"error": "this video is no longer kept"}), 404
        return send_file(path, mimetype="video/mp4", conditional=True, as_attachment=request.args.get("download") == "1",
                         download_name=f"{flat}_doubtful_scenes_{video_id}.mp4")

    @app.route("/api/annotate/conflict_video/<flat>/<video_id>", methods=["DELETE"])
    def delete_conflict_video(flat, video_id):
        if path_of(flat, video_id) is None:
            return jsonify({"error": "this video is no longer kept"}), 404
        delete(flat, video_id)
        return jsonify({"deleted": video_id})
