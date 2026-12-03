"""Data collector tab: fetch new recordings from the recording computer (cv2), propose and
adjust their idtrackerai settings, and check them with preprocess-sample.

Fetch: cv2 keeps its recordings in $COLLECTOR_REMOTE_ROOT (also served read-only over http
at $COLLECTOR_HTTP). Listing and copying go through ssh / rsync ($COLLECTOR_REMOTE_HOST, a
key without passphrase): the http listing has no sizes or times. Only what tracking needs is
copied: the files of the experiment folder (not its subfolders) and the chunks starting
before ZT `zt_limit` (30: the first 24 h and a buffer), skipping files modified in the last
`RECENT_S` (still being written). ZT0 is the experiment date at its `reference_hour` in the
metadata sheets (DEFAULT_REFERENCE_HOUR when the sheets have no row yet); a chunk starts at
created_utc + chunk * chunksize / framerate (metadata.yaml). One fetch at a time. A fetch can
also be scheduled (`schedule_tick`: started at a given time, planned then).

Settings: `roi-proposer propose` writes <date>.toml + landmarks.toml (arenas.toml for arena
experiments) marked with AI_MARK; the editor (a web version of idtrackerai v6's segmentation
app) rewrites them, the old file kept in toml_backups/, and converts <date>.toml to the
<date>.conf (idtrackerai v4) preprocess-sample and the tracking read. In an arena folder, the
roi_list of landmarks.toml is kept a copy of that of <date>.toml (`sync_arena_landmarks`): the
food of an arena is the whole arena.

preprocess-sample (idtrackeraiv4) samples frames of the chunks and writes the frames where
the segmentation does not find number_of_animals blobs to preprocess_sample.csv. It takes
hours, so it runs in its own session (it survives server restarts) and is found again by its
command line; the chunk it reads (its open .mp4) gives its progress. It reads <folder name>.conf:
in an arena folder (arenas/K) that is K.conf, a copy of <date>.conf (`sync_arena_conf`, made
when <date>.toml is saved and before each run).
"""
import datetime
import filecmp
import glob
import io
import json
import logging
import math
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import tempfile
import threading
import time
import uuid
from collections import OrderedDict

import cv2
import numpy as np
import pandas as pd
import psutil
import yaml
from flask import jsonify, request, send_file

try:
    import tomllib
except ImportError:  # python < 3.11
    import tomli as tomllib

from idtrackerai_validator_server import gpu_queue, rois
from idtrackerai_validator_server.oscompat import kill_tree, lock, new_session, outermost, posix_relpath, process_iter, unlock
from idtrackerai_validator_server.experiments import is_validated
from idtrackerai_validator_server.jobs import start_job
from idtrackerai_validator_server.overview import sheet_files
from idtrackerai_validator_server.processes import run_rsync
from idtrackerai_validator_server import lab_paths


logger = logging.getLogger(__name__)

REMOTE_HOST = lab_paths.COLLECTOR_REMOTE_HOST
REMOTE_ROOT = lab_paths.COLLECTOR_REMOTE_ROOT
HTTP_URL = lab_paths.COLLECTOR_HTTP
ROI_PROPOSER = lab_paths.ROI_PROPOSER
IDTRACKERAI_V4_BIN = lab_paths.IDTRACKERAI_V4_BIN
# splits a recording into its arenas once arenas.toml is saved (flyhostel-pipeline env: ffmpeg with NVENC)
CROP_ARENAS = lab_paths.CROP_ARENAS
CROP_ARGS = ["--jobs", "4", "--gpu", "--size", "1024"]
# GPU memory of one NVENC encoder (ffmpeg h264_nvenc of a 1024 px arena: 1271 MiB measured);
# a crop holds up to --jobs of them (GPU queue estimate)
CROP_ENCODER_MB = 1400
CROP_LOG = "crop_arenas.log"
# tqdm: "Cropping chunks:   6%|▌    | 14/232 [1:53:51<24:41:05, 407.64s/it]"
CROP_PROGRESS_RE = re.compile(r"Cropping chunks:.*?\|\s*(\d+)/(\d+)(?:\s*\[([\d:]+)<([\d:?]+))?")
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]

ZT_LIMIT = 30
DEFAULT_REFERENCE_HOUR = 12
RECENT_S = 600                   # files modified more recently may still be written
FETCH_MARGIN = 50e9              # bytes a drive keeps free after a fetch
PREPROCESS_MAX_CHUNK = 300       # as roi-proposer
PREPROCESS_SAMPLES_PER_CHUNK = 20
AI_MARK = "# Proposed by roi-proposer (AI)"
TOML_FILES = ("{date_time}.toml", "landmarks.toml", "arenas.toml")
# key order of the tomls roi-proposer and idtrackerai's GUI write
TOML_ORDER = ["name", "video_paths", "intensity_ths", "area_ths", "tracking_intervals", "number_of_animals",
              "use_bkg", "check_segmentation", "resolution_reduction", "track_wo_identities", "roi_list",
              "exclusive_rois"]

EXPERIMENT_RE = re.compile(r"^(FlyHostel\d+)/(\d+)X/((\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2}))$")
# local folders the editor works on: experiments and the arenas cropped out of them
LOCAL_RE = re.compile(r"^(FlyHostel\d+)/(\d+)X/(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})(/arenas/(\d+))?$")
CHUNK_RE = re.compile(r"^(\d{6})\.[A-Za-z0-9]+$")
CHUNK_INDEX_RE = re.compile(r"^\d{6}\.npz$")

_fetch_lock = threading.Lock()
_fetching = set()
_propose_lock = threading.Lock()


def _check_experiment(experiment, arenas=False):
    experiment = (experiment or "").strip().strip("/")
    if not (LOCAL_RE if arenas else EXPERIMENT_RE).match(experiment):
        raise ValueError(f"Not an experiment folder (FlyHostelN/NX/YYYY-MM-DD_HH-MM-SS"
                         f"{'[/arenas/K]' if arenas else ''}): {experiment!r}")
    return experiment


def date_time_of(experiment):
    """DATE_TIME of an experiment or of one of its arenas: the name of its tomls."""
    return LOCAL_RE.match(experiment).group(3)


def _ssh(script, timeout=120):
    result = subprocess.run(SSH + [REMOTE_HOST, "bash -s"], input=script, capture_output=True, text=True, timeout=timeout)
    if result.returncode != 0:
        raise RuntimeError(f"ssh {REMOTE_HOST} failed ({result.returncode}): {result.stderr.strip()[-500:]}")
    return result.stdout


# ---- reference hour (ZT0) from the metadata sheets ----

_sheet_cache = {"key": None, "hours": {}}


def reference_hours():
    """{(FlyHostelN, date_time): reference_hour} of the metadata sheet rows."""
    files, _ = sheet_files()
    key = tuple(sorted((path, os.path.getmtime(path)) for path in files.values() if os.path.exists(path)))
    if _sheet_cache["key"] == key:
        return _sheet_cache["hours"]
    hours = {}
    for path in files.values():
        try:
            df = pd.read_csv(path, dtype=str, usecols=lambda c: c in ("basedir", "reference_hour"))
        except Exception as error:
            logger.warning("Cannot read %s: %s", path, error)
            continue
        if "basedir" not in df.columns or "reference_hour" not in df.columns:
            continue
        for basedir, hour in zip(df["basedir"].fillna(""), df["reference_hour"]):
            match = re.search(r"(FlyHostel\d+)/\d+X/(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})", basedir)
            try:
                hour = float(hour)
            except (TypeError, ValueError):
                continue
            if match and math.isfinite(hour):
                hours.setdefault(match.groups(), hour)
    _sheet_cache.update(key=key, hours=hours)
    return hours


# ---- what cv2 has ----

def remote_experiments():
    """Experiment folders of cv2 (slash form)."""
    out = _ssh(f"cd {REMOTE_ROOT} || exit 1\nfor d in FlyHostel*/*X/*/; do echo \"${{d%/}}\"; done\n")
    return sorted(line for line in out.splitlines() if EXPERIMENT_RE.match(line))


def remote_files(date):
    """{experiment: {"metadata": {...}, "files": {name: (size, mtime)}}} of the experiments of
    `date` (YYYY-MM-DD) on cv2, and cv2's clock."""
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", date or ""):
        raise ValueError(f"Not a date: {date!r}")
    script = f"""cd {REMOTE_ROOT} || exit 1
echo "@@NOW $(date +%s)"
for d in FlyHostel*/*X/{date}_*/; do
  [ -d "$d" ] || continue
  d="${{d%/}}"
  echo "@@EXP $d"
  grep -E '^\\s*(chunksize|framerate|created_utc|imgshape):' "$d/metadata.yaml" 2>/dev/null | sed 's/^/@@MD /'
  find "$d" -maxdepth 1 -type f -printf '%f\\t%s\\t%T@\\n'
done
"""
    out = _ssh(script)
    now, experiments, current = time.time(), {}, None
    for line in out.splitlines():
        if line.startswith("@@NOW "):
            now = float(line.split()[1])
        elif line.startswith("@@EXP "):
            current = line[6:].strip()
            experiments[current] = {"metadata": {}, "files": {}}
        elif line.startswith("@@MD ") and current:
            field, _, value = line[5:].strip().partition(":")
            experiments[current]["metadata"][field.strip()] = value.strip().strip("'\"")
        elif current and "\t" in line:
            name, size, mtime = line.split("\t")
            experiments[current]["files"][name] = (int(size), float(mtime))
    return experiments, now


def local_experiments(root, date=None):
    """Experiment folders here (slash form), of `date` (YYYY-MM-DD) only when given: recordings
    that are no longer (or never were) on cv2 can still get settings."""
    pattern = os.path.join(root, "FlyHostel*", "*X", f"{date}_*" if date else "*")
    return sorted(e for e in (posix_relpath(p, root) for p in glob.glob(pattern) if os.path.isdir(p))
                  if EXPERIMENT_RE.match(e))


def local_files(folder):
    """The same listing as `remote_files` gives one experiment, of a local folder."""
    metadata, files = {}, {}
    try:
        with open(os.path.join(folder, "metadata.yaml")) as handle:
            for line in handle:
                match = re.match(r"^\s*(chunksize|framerate|created_utc):\s*(.*)$", line)
                if match:
                    metadata[match.group(1)] = match.group(2).strip().strip("'\"")
    except OSError:
        pass
    with os.scandir(folder) as entries:
        for entry in entries:
            if entry.is_file(follow_symlinks=False):
                stat = entry.stat(follow_symlinks=False)
                files[entry.name] = (stat.st_size, stat.st_mtime)
    return {"metadata": metadata, "files": files}


def databases(folder):
    """Databases of a folder and of its arenas (paths relative to it): the *db files other than
    index.db, the ones the index lists (an experiment with one is analyzed); `validated` = it
    holds the validated tables (experiments.VALIDATED_TABLES; None when unreadable)."""
    out = []
    for pattern in ("*db", "arenas/*/*db"):
        for path in sorted(glob.glob(os.path.join(folder, pattern))):
            if os.path.basename(path) == "index.db":
                continue
            try:
                stat = os.stat(path)
            except OSError:
                continue
            if stat.st_size == 0:      # an empty file is no database (not listed by the index either)
                continue
            out.append({"path": os.path.relpath(path, folder), "size": stat.st_size, "mtime": stat.st_mtime,
                        "validated": is_validated(path, stat)})
    return out


def plan(experiment, remote, now, zt_limit, root):
    """What to copy of one experiment: chunks before ZT zt_limit and the other top-level files."""
    hostel, _, date_time, date, hour, minute, second = EXPERIMENT_RE.match(experiment).groups()
    md = remote["metadata"]
    hours = reference_hours()
    reference_hour = hours.get((hostel, date_time))
    try:
        chunk_s = float(md["chunksize"]) / float(md["framerate"])
        created = datetime.datetime.fromisoformat(md["created_utc"])
    except (KeyError, ValueError, ZeroDivisionError):
        chunk_s = created = None
    zt0 = datetime.datetime.fromisoformat(date).replace(
        hour=0) + datetime.timedelta(hours=reference_hour if reference_hour is not None else DEFAULT_REFERENCE_HOUR)
    zt_start = (created - zt0).total_seconds() / 3600 if created else None

    folder = os.path.join(root, experiment)
    wanted, chunks, recent = [], set(), 0
    for name, (size, mtime) in sorted(remote["files"].items()):
        match = CHUNK_RE.match(name)
        chunk = int(match.group(1)) if match else None
        if chunk is not None:
            chunks.add(chunk)
            if zt_start is None or zt_start + chunk * chunk_s / 3600 >= zt_limit:
                continue
        if now - mtime < RECENT_S:
            recent += 1
            continue
        try:
            local_size = os.path.getsize(os.path.join(folder, name))
        except OSError:
            local_size = None
        wanted.append({"name": name, "size": size, "chunk": chunk, "here": local_size == size})

    wanted_chunks = sorted({f["chunk"] for f in wanted if f["chunk"] is not None})
    missing = [f for f in wanted if not f["here"]]
    last_chunk = max(chunks) if chunks else None
    recording = bool(remote["files"]) and now - max(m for _, m in remote["files"].values()) < RECENT_S
    return {
        "experiment": experiment, "flyhostel": hostel, "group_size": int(experiment.split("/")[1][:-1]),
        "date_time": date_time, "created_utc": md.get("created_utc"),
        "framerate": float(md["framerate"]) if md.get("framerate") else None,
        "chunk_minutes": round(chunk_s / 60, 2) if chunk_s else None,
        "reference_hour": reference_hour if reference_hour is not None else DEFAULT_REFERENCE_HOUR,
        "reference_hour_source": "sheet" if reference_hour is not None else "default",
        "zt_start": round(zt_start, 2) if zt_start is not None else None,
        "remote_chunks": len(chunks), "last_chunk": last_chunk,
        "remote_hours": round(len(chunks) * chunk_s / 3600, 1) if chunk_s else None,
        "recording": recording, "recent_files": recent,
        "wanted_chunks": len(wanted_chunks),
        "wanted_last_chunk": wanted_chunks[-1] if wanted_chunks else None,
        "wanted_bytes": sum(f["size"] for f in wanted),
        "here_files": sum(f["here"] for f in wanted), "wanted_files": len(wanted),
        "missing_bytes": sum(f["size"] for f in missing),
        "missing": [f["name"] for f in missing],
        "local": os.path.isdir(folder),
        "arenas": sorted(int(a) for a in os.listdir(os.path.join(folder, "arenas")) if a.isdigit())
        if os.path.isdir(os.path.join(folder, "arenas")) else [],
        "fetching": experiment in _fetching,
        "databases": databases(folder) if os.path.isdir(folder) else [],
    }


def _drive_free(root, experiment):
    path = os.path.join(root, experiment.split("/")[0])
    return shutil.disk_usage(path).free if os.path.isdir(path) else None


def _destinations(folder, files):
    """[(subfolder, real folder, names)]: where rsync has to write `files` (paths relative to
    `folder`) so that no symbolic link is left on the way. One entry, with the subfolders in the
    names, unless a subfolder is itself a link."""
    real = os.path.realpath(folder)
    groups = OrderedDict()
    for name in files:
        sub, base = os.path.split(name)
        target = os.path.realpath(os.path.join(real, sub))
        if target == os.path.normpath(os.path.join(real, sub)):
            groups.setdefault(("", real), []).append(name)
        else:
            groups.setdefault((sub, target), []).append(base)
    return [(sub, target, names) for (sub, target), names in groups.items()]


def fetch(job, index, experiment, files, root):
    """rsync `files` (relative to the experiment folder) of `experiment` from cv2 into root;
    progress from rsync's progress2.

    FlyHostelN is usually a link to another drive. rsync gets the real folder to write in, never a
    path through the link: rsync 3.2.8 fails on it for every file, and a link rsync meets while
    writing may be replaced by a folder."""
    folder = os.path.join(root, experiment)
    os.makedirs(folder, exist_ok=True)
    done = 0
    for sub, target, names in _destinations(folder, files):
        os.makedirs(target, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as handle:
            # "./": a line starting with # or ; would be a comment
            handle.write("".join(f"./{name}\n" for name in names))
        source = "/".join(part for part in (REMOTE_ROOT, experiment, sub) if part)
        try:
            run_rsync(["-a", "--partial", "--keep-dirlinks", "--no-implied-dirs", "-e", " ".join(SSH),
                       f"--files-from={handle.name}", f"{REMOTE_HOST}:{source}/", f"{target}/"],
                      lambda p: job.update(index, progress=(done + p * len(names)) / len(files)))
        finally:
            os.unlink(handle.name)
        done += len(names)


class FetchRefused(Exception):
    def __init__(self, message, status):
        super().__init__(message)
        self.status = status


def start_fetch(experiments, zt_limit, root, on_end=None):
    """Plan and start the fetch of `experiments` (a job, one item per experiment). Raises
    FetchRefused (409 a fetch runs, 400 not on cv2 / no room, 502 cv2 unreachable).
    on_end(job) is called when the job ends."""
    if not experiments:
        raise FetchRefused("No experiment selected", 400)
    if not _fetch_lock.acquire(blocking=False):
        raise FetchRefused("A fetch is already running", 409)
    try:
        dates = sorted({EXPERIMENT_RE.match(e).group(4) for e in experiments})
        listed, now = {}, time.time()
        for date in dates:
            found, now = remote_files(date)
            listed.update(found)
        plans = []
        for experiment in experiments:
            if experiment not in listed:
                raise ValueError(f"{experiment} is not on {REMOTE_HOST}")
            plans.append(plan(experiment, listed[experiment], now, zt_limit, root))
        needed = {}
        for p in plans:
            needed[p["flyhostel"]] = needed.get(p["flyhostel"], 0) + p["missing_bytes"]
        for hostel, nbytes in needed.items():
            free = _drive_free(root, f"{hostel}/")
            if free is None:
                raise ValueError(f"{os.path.join(root, hostel)} does not exist")
            if free - nbytes < FETCH_MARGIN:
                raise ValueError(f"{hostel}'s drive has {free / 1e9:.0f} GB free, {nbytes / 1e9:.0f} GB needed "
                                 f"(at least {FETCH_MARGIN / 1e9:.0f} GB must stay free)")
    except Exception as error:
        _fetch_lock.release()
        status = 502 if isinstance(error, (RuntimeError, subprocess.TimeoutExpired)) else 400
        raise FetchRefused(str(error), status) from error
    _fetching.update(experiments)

    def work(job):
        failed = None
        try:
            failed = []
            for index, p in enumerate(plans):
                if not p["missing"]:
                    job.update(index, status="skipped", progress=1.0, error="already here")
                    continue
                job.update(index, status="running")
                try:
                    fetch(job, index, p["experiment"], p["missing"], root)
                    job.update(index, status="done", progress=1.0)
                except Exception as error:
                    logger.exception("Fetching %s failed", p["experiment"])
                    job.update(index, status="failed", error=str(error))
                    failed.append(p["experiment"])
                finally:
                    _fetching.discard(p["experiment"])
            job.result = {"experiments": experiments, "failed": failed}
            if failed:
                raise RuntimeError(f"{len(failed)} experiment(s) failed: {', '.join(failed)}")
        finally:
            _fetching.difference_update(experiments)
            _fetch_lock.release()
            if on_end is not None:
                try:
                    on_end(job, failed)
                except Exception:
                    logger.exception("Fetch end callback failed")

    return start_job(f"Fetch {len(plans)} experiment(s) from {REMOTE_HOST} (up to ZT{zt_limit:g})",
                     [p["experiment"] for p in plans], work)


# ---- scheduled fetches ----
# Entries in $COLLECTOR_SCHEDULE_FILE (JSON, read / written under an flock, so every server
# instance shows and adds them); only the instance holding <file>.scheduler starts them. A due
# entry starts when no fetch runs (else it waits for it, `waiting`); what it copies is planned
# when it starts. Status: scheduled → running (job_id) → done / failed; or cancelled.

SCHEDULE_FILE = lab_paths.COLLECTOR_SCHEDULE_FILE
SCHEDULE_TICK_S = 30
SCHEDULE_KEEP_FINISHED = 20
_schedule_wake = threading.Event()
_schedule_started = False
_schedule_lock = None


class _Schedule:
    """with _Schedule() as state: state["entries"] ... (written back on exit)."""

    def __enter__(self):
        os.makedirs(os.path.dirname(SCHEDULE_FILE), exist_ok=True)
        self._lock = open(SCHEDULE_FILE + ".lock", "a")
        lock(self._lock)
        try:
            with open(SCHEDULE_FILE) as handle:
                self.state = json.load(handle)
        except (OSError, ValueError):
            self.state = {"entries": []}
        self._before = json.dumps(self.state, sort_keys=True)
        return self.state

    def __exit__(self, *exc):
        try:
            if exc[0] is None and json.dumps(self.state, sort_keys=True) != self._before:
                finished = [e for e in self.state["entries"] if e["status"] not in ("scheduled", "running")]
                for old in sorted(finished, key=lambda e: e.get("ended") or 0)[:-SCHEDULE_KEEP_FINISHED or None]:
                    self.state["entries"].remove(old)
                tmp = SCHEDULE_FILE + ".tmp"
                with open(tmp, "w") as handle:
                    json.dump(self.state, handle, indent=1)
                os.replace(tmp, SCHEDULE_FILE)
        finally:
            unlock(self._lock)
            self._lock.close()


def _schedule_order(entries):
    waiting = sorted((e for e in entries if e["status"] in ("scheduled", "running")),
                     key=lambda e: (e["status"] != "running", e["at"]))
    done = sorted((e for e in entries if e["status"] not in ("scheduled", "running")),
                  key=lambda e: -(e.get("ended") or 0))
    return waiting + done


def _schedule_ended(entry_id):
    def on_end(job, failed):
        with _Schedule() as state:
            for entry in state["entries"]:
                if entry["id"] == entry_id:
                    entry.update(status="failed" if job.error or failed or failed is None else "done",
                                 error=job.error, ended=time.time(), waiting=None)
    return on_end


def schedule_tick(root):
    """Start the earliest due entry when no fetch runs; mark running entries whose job this
    process does not know (server restarted while it ran) as failed."""
    from idtrackerai_validator_server.jobs import _jobs
    now = time.time()
    with _Schedule() as state:
        for entry in state["entries"]:
            if entry["status"] == "running" and entry["job_id"] not in _jobs:
                entry.update(status="failed", ended=now,
                             error="The server stopped while it ran (rsync resumes: schedule it again)")
        due = sorted((e for e in state["entries"] if e["status"] == "scheduled" and e["at"] <= now),
                     key=lambda e: e["at"])
        if not due:
            return
        entry = dict(due[0])
    # cv2 is listed outside the lock (seconds): the routes stay responsive
    update = {"waiting": None}
    try:
        job = start_fetch(entry["experiments"], entry["zt_limit"], root, on_end=_schedule_ended(entry["id"]))
        update.update(status="running", job_id=job.id, started=now)
    except FetchRefused as error:
        if error.status == 409:
            update["waiting"] = "for the fetch running now"
        elif error.status == 502 and now - entry["at"] < 6 * 3600:
            update["waiting"] = f"{REMOTE_HOST} unreachable, retrying: {error}"
        else:
            update.update(status="failed", error=str(error), ended=now)
    with _Schedule() as state:
        for e in state["entries"]:
            if e["id"] == entry["id"]:
                if e["status"] == "cancelled" and update.get("status") == "running":
                    e.update(status="running", job_id=update["job_id"], started=now)  # too late to cancel
                elif e["status"] == "scheduled":
                    e.update(update)
                elif update.get("job_id") and not e.get("job_id"):   # it ended already
                    e.update(job_id=update["job_id"], started=now)


def _schedule_loop(root):
    while True:
        try:
            schedule_tick(root)
        except Exception:
            logger.exception("Fetch schedule tick failed")
        _schedule_wake.wait(SCHEDULE_TICK_S)
        _schedule_wake.clear()


def start_fetch_scheduler(root):
    """Starts the fetch scheduler unless another server instance holds it."""
    global _schedule_started, _schedule_lock
    if _schedule_started:
        return
    os.makedirs(os.path.dirname(SCHEDULE_FILE), exist_ok=True)
    handle = open(SCHEDULE_FILE + ".scheduler", "a")
    try:
        lock(handle, blocking=False)
    except OSError:
        handle.close()
        logger.info("data_collector: another server instance runs the fetch schedule")
        return
    _schedule_lock, _schedule_started = handle, True
    threading.Thread(target=_schedule_loop, args=(root,), name="fetch-schedule", daemon=True).start()


# ---- settings (tomls) ----

def experiment_folder(root, experiment):
    folder = os.path.join(root, _check_experiment(experiment, arenas=True))
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"{experiment} is not here yet: fetch it first")
    return folder


def store_info(folder):
    with open(os.path.join(folder, "metadata.yaml")) as handle:
        store = (yaml.safe_load(handle) or {}).get("__store", {})
    chunks = sorted(int(os.path.basename(p)[:6]) for p in glob.glob(os.path.join(folder, "[0-9]" * 6 + ".mp4")))
    shape = store.get("imgshape") or [None, None]
    return {
        "chunksize": int(float(store["chunksize"])), "framerate": float(store["framerate"]),
        "height": shape[0], "width": shape[1], "chunks": chunks, "created_utc": store.get("created_utc"),
        "camera": store.get("camera-model"),
    }


def _jsonable(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None if math.isnan(value) else ("inf" if value > 0 else "-inf")
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    return value


def toml_files(folder, date_time):
    out = []
    for pattern in TOML_FILES:
        name = pattern.format(date_time=date_time)
        path = os.path.join(folder, name)
        if not os.path.exists(path):
            continue
        entry = {"name": name, "mtime": os.path.getmtime(path)}
        try:
            with open(path) as handle:
                text = handle.read()
            entry["text"] = text
            entry["ai_proposed"] = text.startswith(AI_MARK)
            entry["settings"] = _jsonable(tomllib.loads(text))
        except Exception as error:
            entry["error"] = f"{type(error).__name__}: {error}"
        out.append(entry)
    return out


def _toml_value(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        if isinstance(value, float) and math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value) if "'" in value or "\n" in value else f"'{value}'"
    if isinstance(value, list):
        if value and all(isinstance(v, str) for v in value):
            return "[\n" + "".join(f"    {_toml_value(v)},\n" for v in value) + "]"
        numbers = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value)
        if numbers and any(isinstance(v, float) for v in value):
            # [50.0, inf], not [50, inf]: imgstore-crop-arenas (python 3.10) reads tomls with the
            # toml package (TOML 0.5), which rejects arrays mixing integers and floats
            value = [float(v) for v in value]
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    raise ValueError(f"Cannot write {value!r} to a toml")


def _number(value, name):
    if value in ("inf", None):
        return math.inf
    value = float(value)
    if math.isnan(value):
        raise ValueError(f"{name} is not a number")
    return int(value) if value.is_integer() else value


def clean_settings(settings):
    """Validated settings of the editor, in TOML_ORDER (unknown keys kept at the end)."""
    settings = dict(settings)
    lo, hi = settings["intensity_ths"]
    settings["intensity_ths"] = [_number(lo, "intensity_ths"), _number(hi, "intensity_ths")]
    if not 0 <= settings["intensity_ths"][0] <= settings["intensity_ths"][1] <= 255:
        raise ValueError(f"intensity_ths must be 0 ≤ low ≤ high ≤ 255: {settings['intensity_ths']}")
    lo, hi = settings["area_ths"]
    settings["area_ths"] = [_number(lo, "area_ths"), _number(hi, "area_ths")]
    if not 0 <= settings["area_ths"][0] <= settings["area_ths"][1]:
        raise ValueError(f"area_ths must be 0 ≤ low ≤ high: {settings['area_ths']}")
    settings["number_of_animals"] = int(settings["number_of_animals"])
    if settings["number_of_animals"] < 0:
        raise ValueError("number_of_animals must be ≥ 0")
    roi_list = settings.get("roi_list")
    if roi_list is not None:
        for label in roi_list:
            rois.roi_vertices(label)       # raises on a malformed ROI
        if not roi_list:
            raise ValueError("Add a region of interest or untick Regions of interest")
    else:
        settings.pop("roi_list", None)
        settings.pop("exclusive_rois", None)
    # landmarks.toml of 2 flies separated by a splitter: the line between them, [[x1, y1], [x2, y2]],
    # read by split_identities.py of the pipeline (fly 1 on the left / top, fly 2 on the right / bottom)
    splitter = settings.get("splitter")
    if splitter is not None:
        if (not isinstance(splitter, list) or len(splitter) != 2
                or not all(isinstance(p, list) and len(p) == 2 for p in splitter)):
            raise ValueError(f"splitter must be 2 points [[x1, y1], [x2, y2]]: {splitter}")
        splitter = [[float(_number(v, "splitter")) for v in p] for p in splitter]
        if splitter[0] == splitter[1] or any(math.isinf(v) for p in splitter for v in p):
            raise ValueError(f"splitter must be 2 different points: {splitter}")
        settings["splitter"] = splitter
    ordered ={k: settings[k] for k in TOML_ORDER if k in settings and settings[k] is not None}
    ordered.update({k: v for k, v in settings.items() if k not in ordered and v is not None})
    return ordered


def write_toml(folder, name, settings, was_ai):
    path = os.path.join(folder, name)
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    header = f"# Edited in the idtrackerai validator on {stamp}"
    if was_ai:
        header += " (reviewed proposal of roi-proposer)"
    text = header + "\n" + "".join(f"{k} = {_toml_value(v)}\n" for k, v in settings.items())
    tomllib.loads(text)                     # what we write must read back
    if os.path.exists(path):
        backups = os.path.join(folder, "toml_backups")
        os.makedirs(backups, exist_ok=True)
        shutil.copy2(path, os.path.join(backups, f"{name}.{datetime.datetime.now():%Y%m%d-%H%M%S}"))
    tmp = path + ".tmp"
    with open(tmp, "w") as handle:
        handle.write(text)
    os.replace(tmp, path)
    return path


# arenas.toml (recordings split into N arenas, cropped by imgstore-crop-arenas): settings of
# the hand-made ones; one ellipse per arena, found by roi-proposer's detector when it finds
# exactly N, else laid out on a grid
ARENAS_DEFAULTS = {"intensity_ths": [0, 130], "area_ths": [50, "inf"], "tracking_intervals": "",
                   "number_of_animals": 0, "use_bkg": False, "check_segmentation": False,
                   "track_wo_identities": True, "exclusive_rois": False}
MAX_ARENAS = 16


def grid_arenas(n, width, height):
    """n circles on a rows x cols grid (rows ≤ cols), top-left to bottom-right."""
    rows = max(1, int(math.floor(math.sqrt(n))))
    cols = int(math.ceil(n / rows))
    cw, ch = width / cols, height / rows
    r = int(round(0.45 * min(cw, ch)))
    return [f"+ Ellipse {{'center': [{int(round((i % cols + 0.5) * cw))}, {int(round((i // cols + 0.5) * ch))}], "
            f"'axes': [{r}, {r}], 'angle': 0}}" for i in range(n)]


# run in the roi-proposer env (its detector needs cv2 ≥ 4.5's HOUGH_GRADIENT_ALT)
DETECT_ARENAS = """
import json, sys, cv2
from flyhostel.roi_proposer.rois import ARENAS_TOML_SCALE, detect_arenas, fit_ellipse
img = cv2.imread(sys.argv[1], cv2.IMREAD_UNCHANGED)
print(json.dumps([fit_ellipse(a, scale=ARENAS_TOML_SCALE) for a in detect_arenas(img)]))
"""


def propose_arenas(frame, n):
    """(roi_list, source, detected) of n arenas in the frame."""
    detected = 0
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "frame.png")
            cv2.imwrite(path, frame)
            result = subprocess.run([os.path.join(os.path.dirname(ROI_PROPOSER), "python"), "-c", DETECT_ARENAS, path],
                                    capture_output=True, text=True, timeout=120)
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip().splitlines()[-1] if result.stderr.strip() else "failed")
        found = json.loads(result.stdout.strip().splitlines()[-1])
        detected = len(found)
        if detected == n:
            return found, "detected", detected
    except Exception as error:   # roi-proposer missing or detection failed: grid
        logger.warning("Arena detection failed: %s", error)
    height, width = frame.shape[:2]
    return grid_arenas(n, width, height), "grid", detected


def conf_convert(toml_path):
    conf_path = os.path.splitext(toml_path)[0] + ".conf"
    result = subprocess.run([os.path.join(IDTRACKERAI_V4_BIN, "conf-convert"), "-i", toml_path, "-o", conf_path],
                            capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        raise RuntimeError(f"conf-convert failed: {(result.stderr or result.stdout).strip()[-500:]}")
    return conf_path


# ---- frames ----

class Frames:
    """Frames of the chunks of experiment folders (cv2 per chunk: the folder may not be an
    analyzed experiment), the last few decoded frames cached."""

    def __init__(self, n_captures=4, n_frames=16):
        self._caps = OrderedDict()   # (folder, chunk) -> [capture, next index]
        self._frames = OrderedDict()
        self._lock = threading.Lock()
        self._n_caps, self._n_frames = n_captures, n_frames

    def get(self, folder, frame_number, chunksize):
        key = (folder, frame_number)
        with self._lock:
            if key in self._frames:
                self._frames.move_to_end(key)
                return self._frames[key]
            chunk, index = divmod(frame_number, chunksize)
            entry = self._caps.get((folder, chunk))
            if entry is None:
                path = os.path.join(folder, f"{chunk:06d}.mp4")
                if not os.path.exists(path):
                    raise FileNotFoundError(f"Chunk {chunk} is not here")
                entry = [cv2.VideoCapture(path), 0]
                self._caps[(folder, chunk)] = entry
                while len(self._caps) > self._n_caps:
                    self._caps.popitem(last=False)[1][0].release()
            self._caps.move_to_end((folder, chunk))
            cap = entry[0]
            if entry[1] != index:
                cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            entry[1] = index + 1 if ok else -1
            if not ok:
                raise ValueError(f"Frame {frame_number} cannot be read")
            frame = frame[:, :, 0] if frame.ndim == 3 else frame
            self._frames[key] = frame
            while len(self._frames) > self._n_frames:
                self._frames.popitem(last=False)
            return frame


FRAMES = Frames()


# ---- preprocess-sample ----

def _npz_readable(path):
    try:
        with np.load(path) as npz:
            for key in npz.files:
                npz[key]
        return True
    except Exception:
        return False


def preprocess_chunks(folder):
    """First chunk, and the last one before PREPROCESS_MAX_CHUNK with a readable .npz (as roi-proposer)."""
    chunks = sorted(int(os.path.basename(f)[:6]) for f in glob.glob(os.path.join(folder, "[0-9]" * 6 + ".mp4"))
                    if os.path.exists(f[:-4] + ".npz"))
    for last in reversed([c for c in chunks if c < PREPROCESS_MAX_CHUNK]):
        if _npz_readable(os.path.join(folder, f"{last:06d}.npz")):
            return chunks[0], last
    raise FileNotFoundError(f"No chunk with a readable .npz before chunk {PREPROCESS_MAX_CHUNK}")


def _date_conf(folder):
    """<date>.conf of an experiment folder or of one of its arenas (arenas/K)."""
    if os.path.basename(os.path.dirname(folder)) == "arenas":
        return os.path.join(folder, os.path.basename(os.path.dirname(os.path.dirname(folder))) + ".conf")
    return os.path.join(folder, os.path.basename(folder) + ".conf")


def sync_arena_conf(folder):
    """Copies an arena's <date>.conf to K.conf, the name preprocess-sample reads (arenas/K);
    returns the copy, None outside arena folders or without <date>.conf."""
    if os.path.basename(os.path.dirname(folder)) != "arenas":
        return None
    source, target = _date_conf(folder), os.path.join(folder, os.path.basename(folder) + ".conf")
    if not os.path.exists(source):
        return None
    if not (os.path.exists(target) and filecmp.cmp(source, target, shallow=False)):
        shutil.copy2(source, target)
    return target


def sync_arena_landmarks(folder, date_time):
    """In an arena folder (arenas/K), makes the roi_list of landmarks.toml a copy of that of <date>.toml: the
    food of an arena is the arena itself (fh export writes it to LANDMARKS from <date>.toml: its Ellipse is the
    food and its negative ROIs are areas without food). The rest of landmarks.toml (e.g. the splitter) is kept;
    without landmarks.toml, it is made from <date>.toml. Returns the path written, None if nothing changed."""
    if os.path.basename(os.path.dirname(folder)) != "arenas":
        return None
    main = os.path.join(folder, f"{date_time}.toml")
    if not os.path.exists(main):
        return None
    with open(main, "rb") as handle:
        main_settings = tomllib.load(handle)
    if not main_settings.get("roi_list"):
        return None
    path = os.path.join(folder, "landmarks.toml")
    if os.path.exists(path):
        with open(path, "rb") as handle:
            settings = tomllib.load(handle)
        with open(path) as handle:
            was_ai = handle.read().startswith(AI_MARK)
    else:
        settings, was_ai = dict(main_settings), False
    if settings.get("roi_list") == main_settings["roi_list"]:
        return None
    settings["roi_list"] = main_settings["roi_list"]
    settings["exclusive_rois"] = main_settings.get("exclusive_rois", False)
    return write_toml(folder, "landmarks.toml", clean_settings(settings), was_ai)


def preprocess_process(folder):
    """The preprocess-sample process checking this folder, if any (started here or by roi-proposer)."""
    store = os.path.join(os.path.realpath(folder), "metadata.yaml")
    stores = {store, os.path.join(folder, "metadata.yaml")}
    for process in process_iter(["pid", "cmdline", "create_time"]):
        cmdline = process.info["cmdline"] or []
        if any("preprocess-sample" in part for part in cmdline[:2]) and any(part in stores for part in cmdline):
            return process
    return None


def _arg(cmdline, name):
    return int(cmdline[cmdline.index(name) + 1]) if name in cmdline else None


def preprocess_run(process):
    """Chunk range of a running preprocess-sample and the chunk it reads (its open .mp4)."""
    try:
        cmdline = process.info["cmdline"]
        current = None
        for f in process.open_files():
            match = re.match(r"^(\d{6})\.mp4$", os.path.basename(f.path))
            if match:
                current = int(match.group(1))
        return {"running": True, "pid": process.pid, "started": process.info["create_time"],
                "start_chunk": _arg(cmdline, "--start-chunk"), "end_chunk": _arg(cmdline, "--end-chunk"),
                "samples_per_chunk": _arg(cmdline, "--samples-per-chunk"), "current_chunk": current}
    except psutil.Error:
        return {}


def preprocess_status(folder):
    csv_path = os.path.join(folder, "preprocess_sample.csv")
    log_path = os.path.join(folder, "preprocess_sample.log")
    status = {"running": False, "csv": None, "log": None}
    process = preprocess_process(folder)
    if process is not None:
        status.update(preprocess_run(process))
    if os.path.exists(log_path):
        with open(log_path, errors="replace") as handle:
            lines = handle.read().splitlines()
        status["log"] = {"mtime": os.path.getmtime(log_path), "tail": lines[-40:]}
        total = next((line for line in reversed(lines) if line.startswith("Total problematic frames")), None)
        status["finished"] = total is not None and not status["running"]
        status["total_line"] = total
        error = next((line for line in reversed(lines) if re.match(r"^\w*(Error|Exception)\b", line)), None)
        status["error"] = error if not status["running"] and total is None else None
    if os.path.exists(csv_path):
        try:
            df = pd.read_csv(csv_path)
        except pd.errors.EmptyDataError:
            df = pd.DataFrame(columns=["frame_number", "chunk", "video", "frame_idx", "n", "x", "y"])
        frames = []
        for frame_number, rows in df.groupby("frame_number", sort=True):
            first = rows.iloc[0]
            frames.append({
                "frame_number": int(frame_number), "chunk": int(first["chunk"]), "video": first["video"],
                "frame_idx": int(first["frame_idx"]), "n": int(first["n"]),
                "points": [[float(x), float(y)] for x, y in zip(rows["x"], rows["y"]) if pd.notna(x) and pd.notna(y)],
            })
        status["csv"] = {"mtime": os.path.getmtime(csv_path), "rows": len(df), "frames": frames}
    # what preprocess-sample reads, <folder name>.conf, is <date>.conf or (arenas) its copy
    conf = _date_conf(folder)
    status["has_conf"] = os.path.exists(conf)
    status["conf"] = os.path.basename(conf)
    if status["has_conf"]:
        try:
            with open(conf) as handle:
                status["number_of_animals"] = int(float(json.load(handle)["_number_of_animals"]["value"]))
        except Exception:
            pass
    return status


def _store_chunks(folder):
    """Chunks imgstore's index would list: a <chunk>.mp4 with its <chunk>.npz."""
    return sorted(int(os.path.basename(f)[:6]) for f in glob.glob(os.path.join(folder, "[0-9]" * 6 + ".mp4"))
                  if os.path.exists(f[:-4] + ".npz"))


def _index_chunks(path):
    """Chunks listed in an index.db (None if it cannot be read)."""
    try:
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5) as conn:
            return sorted(row[0] for row in conn.execute("SELECT chunk FROM chunks"))
    except sqlite3.Error as error:
        logger.warning("Cannot read %s: %s", path, error)
        return None


def refresh_store_index(folder):
    """Remakes the folder's index.db (imgstore's frame index, which preprocess-sample and the viewer read
    instead of the chunks' .npz when it exists) unless it lists the same chunks the folder has: one made
    before more chunks were fetched leaves the new ones out. Written to a temporary file and swapped in.
    Returns {"remade", "chunks", "previous" (chunks listed before, None without index.db), "reason"}."""
    from imgstore.index import ImgStoreIndex
    from imgstore.stores.video import find_chunks_video

    path = os.path.join(folder, "index.db")
    chunks = _store_chunks(folder)
    previous = _index_chunks(path) if os.path.exists(path) else None
    info = {"remade": False, "chunks": len(chunks), "previous": None if previous is None else len(previous)}
    if previous == chunks:
        info["reason"] = "up to date"
        return info
    if not chunks:
        info["reason"] = "no chunk with .mp4 and .npz"
        return info
    tmp = os.path.join(folder, ".index.db.tmp")
    if os.path.exists(tmp):
        os.remove(tmp)
    t0 = time.time()
    records = ImgStoreIndex.read_records(find_chunks_video(folder, ".mp4", chunks))
    ImgStoreIndex.populate_database(tmp, records).close()
    os.replace(tmp, path)
    info.update(remade=True, reason="missing" if previous is None else "chunks differ",
                indexed=len(records[1]), seconds=round(time.time() - t0, 1))
    logger.info("Remade %s (%s): %s chunks indexed, %s before", path, info["reason"], info["indexed"],
                info["previous"])
    return info


def start_preprocess(folder, start_chunk, end_chunk, samples_per_chunk):
    """end_chunk inclusive (preprocess-sample's --end-chunk is exclusive)."""
    cmd = [
        os.path.join(IDTRACKERAI_V4_BIN, "preprocess-sample"), "--store-path", os.path.join(folder, "metadata.yaml"),
        "--start-chunk", str(start_chunk), "--end-chunk", str(end_chunk + 1),
        "--samples-per-chunk", str(samples_per_chunk), "--output", os.path.join(folder, "preprocess_sample.csv"),
    ]
    with open(os.path.join(folder, "preprocess_sample.log"), "w") as log:
        log.write("$ " + " ".join(cmd) + "\n")
        log.flush()
        # own session: keeps running when the server restarts
        process = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   env=dict(os.environ, PYTHONUNBUFFERED="1"), **new_session())
    return process.pid


# ---- imgstore-crop-arenas ----

def crop_process(folder):
    """The imgstore-crop-arenas process (or its sh wrapper) running in this folder, if any."""
    real = os.path.realpath(folder)
    for process in process_iter(["pid", "cmdline", "create_time"]):
        cmdline = process.info["cmdline"] or []
        if not any("imgstore-crop-arenas" in part for part in cmdline[:3]):
            continue
        try:
            if os.path.realpath(process.cwd()) == real:
                return process
        except psutil.Error:
            continue
    return None


def crop_status(folder):
    process = crop_process(folder)
    status = {"running": process is not None, "log": None, "progress": None, "exit_code": None,
              "has_arenas_toml": os.path.exists(os.path.join(folder, "arenas.toml")),
              "arenas": sorted(int(d) for d in os.listdir(os.path.join(folder, "arenas"))
                               if d.isdigit() and os.path.isdir(os.path.join(folder, "arenas", d)))
              if os.path.isdir(os.path.join(folder, "arenas")) else []}
    if process is not None:
        status.update(pid=process.pid, started=process.info["create_time"])
    status.update(crop_log(folder, status["running"]))
    status["completeness"] = crop_completeness(folder, status["arenas"])
    try:
        status["free_bytes"] = shutil.disk_usage(folder).free
    except OSError:
        status["free_bytes"] = None
    return status


def _ranges(numbers):
    """[1, 2, 3, 7] -> [[1, 3], [7, 7]]"""
    ranges = []
    for n in sorted(numbers):
        if ranges and n == ranges[-1][1] + 1:
            ranges[-1][1] = n
        else:
            ranges.append([n, n])
    return ranges


def crop_completeness(folder, arenas=None):
    """Chunks of the recording cropped for every arena, by imgstore-crop-arenas' own rule (`_chunk_done`,
    what --resume skips): each arena has the chunk's video and a copy of its .npz of the same size (the
    .npz is copied after ffmpeg succeeded, so a run killed or out of disk space leaves the chunk without it).
    None without arena folders; `missing` = ranges of chunks not done in some arena."""
    if arenas is None:
        arenas_dir = os.path.join(folder, "arenas")
        arenas = sorted(int(d) for d in os.listdir(arenas_dir)
                        if d.isdigit() and os.path.isdir(os.path.join(arenas_dir, d))) if os.path.isdir(arenas_dir) else []
    if not arenas:
        return None
    sizes = {}
    for name in os.listdir(folder):
        if CHUNK_INDEX_RE.match(name):
            sizes[int(name[:6])] = os.path.getsize(os.path.join(folder, name))
    listings = {}
    for arena in arenas:
        arena_dir = os.path.join(folder, "arenas", str(arena))
        listings[arena] = {entry.name: entry.stat().st_size for entry in os.scandir(arena_dir)}
    missing = []
    for chunk, size in sizes.items():
        for arena in arenas:
            files = listings[arena]
            if files.get("%06d.npz" % chunk) != size or not any(
                    files.get("%06d%s" % (chunk, ext)) for ext in (".mp4", ".avi")):
                missing.append(chunk)
                break
    done = [chunk for chunk in sizes if chunk not in set(missing)]
    # space the missing chunks will take, from the chunks done (all arenas together)
    done_bytes = sum(files.get("%06d%s" % (chunk, ext)) or 0 for files in listings.values()
                     for chunk in done for ext in (".mp4", ".avi", ".npz"))
    return {"total": len(sizes), "done": len(done), "missing": _ranges(missing), "complete": not missing,
            "needed_bytes": int(done_bytes / len(done) * len(missing)) if done else None}


def _parent_recording(experiment):
    """FlyHostel<N>/<X>X/<date> of an arena folder (…/arenas/K), else None."""
    match = LOCAL_RE.match(experiment)
    return experiment.rsplit("/arenas/", 1)[0] if match and match.group(5) else None


def describe_missing(completeness):
    ranges = ", ".join(str(a) if a == b else f"{a}–{b}" for a, b in completeness["missing"][:6])
    if len(completeness["missing"]) > 6:
        ranges += ", …"
    return (f"the crop of the arenas is incomplete: {completeness['total'] - completeness['done']} of "
            f"{completeness['total']} chunks are missing or broken (chunks {ranges})")


def crop_log(folder, running):
    """crop_arenas.log: progress (tqdm's last bar: chunks done / total, elapsed and remaining),
    exit code of the last run (when not running) and the tail."""
    log_path = os.path.join(folder, CROP_LOG)
    if not os.path.exists(log_path):
        return {}
    status = {}
    with open(log_path, errors="replace", newline="") as handle:
        # tqdm rewrites its bar with \r: keep only its last state
        lines = [([part for part in line.split("\r") if part.strip()] or [""])[-1]
                 for line in handle.read().split("\n")]
    lines = [line for line in lines if line.strip()]
    for line in reversed(lines):
        match = CROP_PROGRESS_RE.search(line)
        if match:
            status["progress"] = {"done": int(match.group(1)), "total": int(match.group(2)),
                                  "elapsed": match.group(3), "remaining": match.group(4)}
            break
    exit_line = next((line for line in reversed(lines) if line.startswith("[exit code ")), None)
    if exit_line and not running:
        status["exit_code"] = int(re.sub(r"\D", "", exit_line) or -1)
    status["log"] = {"mtime": os.path.getmtime(log_path), "tail": lines[-40:]}
    # ffmpeg's error when the drive filled up during the run (the log itself may end cut short)
    status["no_space"] = any("No space left on device" in line for line in lines)
    return status


# ---- what runs now ----

def _relative(root, path):
    """Experiment (relative to root) of a folder path, also when given through the drive a
    FlyHostel<N> link points to (process cwds are resolved); None outside root."""
    real = os.path.realpath(path)
    prefixes = [(os.path.realpath(root), "")]
    for name in os.listdir(root):
        if re.match(r"^FlyHostel\d+$", name):
            prefixes.append((os.path.realpath(os.path.join(root, name)), name))
    for prefix, name in sorted(prefixes, key=lambda p: -len(p[0])):
        if real == prefix or real.startswith(prefix + os.sep):
            rel = "/".join([name, posix_relpath(real, prefix)]).strip("/")
            return rel if LOCAL_RE.match(rel) else None
    return None


def running_tools(root):
    """Every imgstore-crop-arenas and preprocess-sample running on this computer (started here
    or by hand), one entry per folder, with its progress."""
    crops, preprocesses = {}, {}
    for process in process_iter(["pid", "ppid", "cmdline", "create_time"]):
        cmdline = process.info["cmdline"] or []
        try:
            if any("imgstore-crop-arenas" in part for part in cmdline[:3]):
                crops.setdefault(os.path.realpath(process.cwd()), []).append(process)
            elif any("preprocess-sample" in part for part in cmdline[:2]):
                if "--store-path" in cmdline:
                    store_path = cmdline[cmdline.index("--store-path") + 1]
                else:
                    store_path = next((part for part in cmdline if part.endswith("metadata.yaml")), None)
                if store_path:
                    if not os.path.isabs(store_path):
                        store_path = os.path.join(process.cwd(), store_path)
                    preprocesses.setdefault(os.path.realpath(os.path.dirname(store_path)), []).append(process)
        except psutil.Error:
            continue

    def first(processes):
        # the outermost process of the folder (the sh wrapper of runs started here)
        return min(_outermost(processes), key=lambda p: p.info.get("create_time") or float("inf"), default=processes[0])

    runs = []
    for folder, processes in crops.items():
        process = first(processes)
        log = crop_log(folder, True)
        runs.append({"tool": "crop_arenas", "experiment": _relative(root, folder), "folder": folder,
                     "pid": process.pid, "started": process.info["create_time"],
                     "resume": any("--resume" in (p.info["cmdline"] or []) for p in processes),
                     "progress": log.get("progress"),
                     "log_mtime": (log.get("log") or {}).get("mtime"),
                     "last_line": ((log.get("log") or {}).get("tail") or [None])[-1]})
    for folder, processes in preprocesses.items():
        run = preprocess_run(first(processes))
        if not run:
            continue
        start, end, current = run["start_chunk"], run["end_chunk"], run["current_chunk"]
        progress = None
        if start is not None and end is not None and end > start:
            progress = {"done": max(0, current - start) if current is not None else 0, "total": end - start}
        log_path = os.path.join(folder, "preprocess_sample.log")
        runs.append({"tool": "preprocess_sample", "experiment": _relative(root, folder), "folder": folder,
                     "progress": progress,
                     "log_mtime": os.path.getmtime(log_path) if os.path.exists(log_path) else None, **run})
    runs.sort(key=lambda r: (r["tool"], r["experiment"] or r["folder"]))
    return runs


# imgstore-crop-arenas starts no new chunk while this file (next to metadata.yaml) exists, and
# prints CROP_PAUSE_MARK at the start of runs that know it (older runs ignore the file)
CROP_PAUSE_FILE = "crop_arenas.pause"
CROP_PAUSE_MARK = "Pause file:"


def _crop_pausable(folder, started):
    """Whether the run started at `started` logged CROP_PAUSE_MARK in the folder's crop_arenas.log."""
    log_path = os.path.join(folder, CROP_LOG)
    try:
        if os.path.getmtime(log_path) < started - 5:
            return False
        with open(log_path, "rb") as handle:
            return CROP_PAUSE_MARK.encode() in handle.read(65536)
    except OSError:
        return False


def crop_pause_state(folder, pid, started):
    """None (this run ignores the pause file), "running", "pausing" (paused, chunks still being
    encoded) or "paused"."""
    if not _crop_pausable(folder, started):
        return None
    if not os.path.exists(os.path.join(folder, CROP_PAUSE_FILE)):
        return "running"
    try:
        children = psutil.Process(pid).children(recursive=True)
    except psutil.Error:
        return None
    encoding = any("ffmpeg" in (child.name() or "") for child in children if child.is_running())
    return "pausing" if encoding else "paused"


def set_crop_paused(folder, on):
    path = os.path.join(folder, CROP_PAUSE_FILE)
    if on:
        with open(path, "w") as handle:
            handle.write(f"Paused from the validator at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    elif os.path.exists(path):
        os.remove(path)


def start_crop(folder, resume=False):
    """imgstore-crop-arenas in its own session (keeps running when the server restarts), with
    its env's bin/ first in PATH (ffmpeg, ffprobe); the exit code is appended to the log.
    resume: --resume, skips the chunks done for every arena and crops the incomplete ones again."""
    cmd = [CROP_ARENAS, "--input", "metadata.yaml", "--arenas", "arenas.toml"] + CROP_ARGS
    if resume:
        cmd.append("--resume")
    env = dict(os.environ, PYTHONUNBUFFERED="1",
               PATH=os.path.dirname(CROP_ARENAS) + os.pathsep + os.environ.get("PATH", ""))
    return gpu_queue.spawn(cmd, folder, os.path.join(folder, CROP_LOG), env=env)


def _outermost(processes):
    return outermost(processes)


def external_crops(root):
    """imgstore-crop-arenas runs (their outermost process), for the GPU queue."""
    processes = [p for p in process_iter(["pid", "ppid", "cmdline", "create_time"])
                 if any("imgstore-crop-arenas" in part for part in (p.info["cmdline"] or [])[:3])]
    jobs = []
    for process in _outermost(processes):
        try:
            cwd = process.cwd()
        except psutil.Error:
            continue
        jobs.append({"pid": process.pid, "what": _relative(root, cwd) or cwd, "started": process.info["create_time"],
                     "params": {"folder": cwd}})
    return jobs


def register_crop_kind(root):
    jobs = int(CROP_ARGS[CROP_ARGS.index("--jobs") + 1]) if "--jobs" in CROP_ARGS else 1

    def progress(entry):
        p = crop_log(entry["params"]["folder"], True).get("progress")
        return dict(p, unit="chunks") if p else None

    gpu_queue.register_kind(
        "crop_arenas", "imgstore-crop-arenas", memory_mb=jobs * CROP_ENCODER_MB,
        launch=lambda entry: start_crop(entry["params"]["folder"], resume=entry["params"].get("resume", False)),
        progress=progress, external=lambda: external_crops(root),
        pause=lambda job, on: set_crop_paused(job["params"]["folder"], on),
        pause_state=lambda job: crop_pause_state(job["params"]["folder"], job["pid"], job["started"]))


# ---- routes ----

def register_data_collector(app):
    root = os.environ["FLYHOSTEL_VIDEOS"]
    register_crop_kind(root)

    def bad_request(error):
        return jsonify({"error": str(error)}), 400

    @app.route("/api/collector/dates", methods=["GET"])
    def collector_dates():
        """Experiments of cv2 and of here grouped by date, newest first (`remote` = on cv2,
        `local` = folder here); `remote_error` when cv2 could not be listed."""
        remote_error = None
        try:
            remote = set(remote_experiments())
        except (RuntimeError, subprocess.TimeoutExpired) as error:
            remote, remote_error = set(), str(error)
        local = set(local_experiments(root))
        dates = {}
        for experiment in sorted(remote | local):
            date = EXPERIMENT_RE.match(experiment).group(4)
            dates.setdefault(date, []).append({"experiment": experiment, "local": experiment in local,
                                               "remote": experiment in remote})
        return jsonify({
            "host": REMOTE_HOST, "remote_root": REMOTE_ROOT, "http": HTTP_URL, "remote_error": remote_error,
            "dates": [{"date": d, "experiments": dates[d]} for d in sorted(dates, reverse=True)],
        })

    @app.route("/api/collector/date/<date>", methods=["GET"])
    def collector_date(date):
        """The experiments of `date` on cv2 with what a fetch would copy (?zt_limit=30)."""
        remote_error = None
        try:
            zt_limit = float(request.args.get("zt_limit", ZT_LIMIT))
            experiments, now = remote_files(date)
        except ValueError as error:
            return bad_request(error)
        except (RuntimeError, subprocess.TimeoutExpired) as error:
            experiments, now, remote_error = {}, time.time(), str(error)
        records = [dict(plan(e, experiments[e], now, zt_limit, root), remote=True) for e in sorted(experiments)]
        # folders here that cv2 does not have (any more): listed from the local files, nothing to fetch
        for experiment in local_experiments(root, date):
            if experiment in experiments:
                continue
            record = plan(experiment, local_files(os.path.join(root, experiment)), time.time() + RECENT_S,
                          zt_limit, root)
            record.update(remote=False, recording=False)
            records.append(record)
        records.sort(key=lambda r: r["experiment"])
        drives = {}
        for record in records:
            hostel = record["flyhostel"]
            if hostel not in drives:
                drives[hostel] = _drive_free(root, record["experiment"])
            record.pop("missing")
        return jsonify({"date": date, "zt_limit": zt_limit, "experiments": records, "free": drives,
                        "margin": FETCH_MARGIN, "fetching": sorted(_fetching), "remote_error": remote_error})

    @app.route("/api/collector/fetch", methods=["POST"])
    def collector_fetch():
        """{"experiments": [...], "zt_limit"}: job copying them from cv2, one item per experiment."""
        body = request.get_json(silent=True) or {}
        try:
            experiments = [_check_experiment(e) for e in body.get("experiments") or []]
            zt_limit = float(body.get("zt_limit", ZT_LIMIT))
            job = start_fetch(experiments, zt_limit, root)
        except FetchRefused as error:
            return jsonify({"error": str(error)}), error.status
        except ValueError as error:
            return bad_request(error)
        return jsonify(job.to_dict()), 202

    @app.route("/api/collector/schedule", methods=["GET"])
    def collector_schedule():
        """Scheduled fetches (waiting first, by time) and the last finished ones."""
        with _Schedule() as state:
            entries = list(state["entries"])
        return jsonify({"entries": _schedule_order(entries), "now": time.time(),
                        "scheduling": _schedule_started})

    @app.route("/api/collector/schedule", methods=["POST"])
    def collector_schedule_add():
        """{"experiments", "zt_limit", "at" (unix s)}: fetch them at that time (what to copy is
        planned then, so chunks recorded until then are included)."""
        body = request.get_json(silent=True) or {}
        try:
            experiments = [_check_experiment(e) for e in body.get("experiments") or []]
            zt_limit = float(body.get("zt_limit", ZT_LIMIT))
            at = float(body["at"])
        except (KeyError, TypeError, ValueError) as error:
            return bad_request(f"Bad schedule: {error}")
        if not experiments:
            return bad_request("No experiment selected")
        if at < time.time() - 60:
            return bad_request("That time has passed")
        entry = {"id": uuid.uuid4().hex[:8], "experiments": experiments, "zt_limit": zt_limit, "at": at,
                 "created": time.time(), "status": "scheduled", "job_id": None, "error": None,
                 "started": None, "ended": None, "waiting": None}
        with _Schedule() as state:
            state["entries"].append(entry)
        _schedule_wake.set()
        return jsonify({"entry": entry}), 201

    @app.route("/api/collector/schedule/<entry_id>/cancel", methods=["POST"])
    def collector_schedule_cancel(entry_id):
        with _Schedule() as state:
            entry = next((e for e in state["entries"] if e["id"] == entry_id), None)
            if entry is None:
                return jsonify({"error": f"No scheduled fetch {entry_id}"}), 404
            if entry["status"] != "scheduled":
                return jsonify({"error": f"It is {entry['status']} already"}), 409
            entry.update(status="cancelled", ended=time.time())
        return jsonify({"entry": entry})

    @app.route("/api/collector/schedule/<entry_id>/now", methods=["POST"])
    def collector_schedule_now(entry_id):
        """Start a scheduled fetch now (at the scheduler's next tick)."""
        with _Schedule() as state:
            entry = next((e for e in state["entries"] if e["id"] == entry_id), None)
            if entry is None:
                return jsonify({"error": f"No scheduled fetch {entry_id}"}), 404
            if entry["status"] != "scheduled":
                return jsonify({"error": f"It is {entry['status']} already"}), 409
            entry["at"] = time.time()
        _schedule_wake.set()
        return jsonify({"entry": entry})

    start_fetch_scheduler(root)

    @app.route("/api/collector/settings", methods=["GET"])
    def collector_settings():
        """?experiment=: its tomls (text, settings, ai_proposed), the store and the preview."""
        try:
            folder = experiment_folder(root, request.args.get("experiment"))
            store = store_info(folder)
        except (ValueError, FileNotFoundError) as error:
            return bad_request(error)
        experiment = request.args.get("experiment").strip().strip("/")
        date_time = date_time_of(experiment)
        arena = LOCAL_RE.match(experiment).group(5)
        preview = os.path.join(folder, "rois_proposal.jpg")
        return jsonify({
            "experiment": experiment, "store": store, "files": toml_files(folder, date_time),
            "date_time": date_time, "arena": arena,
            "preview": os.path.getmtime(preview) if os.path.exists(preview) else None,
            "conf": os.path.exists(os.path.join(folder, date_time + ".conf")),
            "databases": databases(folder),
            # the NX of an arena folder is the whole recording's: 1 animal per arena by default (as roi-proposer)
            "group_size": None if arena else int(experiment.split("/")[1][:-1]),
        })

    @app.route("/api/collector/settings", methods=["POST"])
    def collector_save():
        """{"experiment", "file", "settings"}: writes the toml (old one in toml_backups/);
        <date>.toml is also converted to <date>.conf."""
        body = request.get_json(silent=True) or {}
        try:
            folder = experiment_folder(root, body.get("experiment"))
            experiment = body["experiment"].strip().strip("/")
            name = body.get("file")
            allowed = [p.format(date_time=date_time_of(experiment)) for p in TOML_FILES]
            if name not in allowed:
                raise ValueError(f"file must be one of {allowed}")
            settings = clean_settings(body.get("settings") or {})
        except (ValueError, KeyError, TypeError, FileNotFoundError) as error:
            return bad_request(f"missing {error}" if isinstance(error, KeyError) else error)
        path = os.path.join(folder, name)
        was_ai = os.path.exists(path) and open(path).read().startswith(AI_MARK)
        path = write_toml(folder, name, settings, was_ai)
        response = {"written": path, "conf": None}
        if name == f"{date_time_of(experiment)}.toml":
            try:
                response["conf"] = conf_convert(path)
                sync_arena_conf(folder)
            except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
                response["conf_error"] = str(error)
        # arenas: the roi_list of landmarks.toml is always a copy of that of <date>.toml (either one saved)
        try:
            response["landmarks_synced"] = sync_arena_landmarks(folder, date_time_of(experiment))
        except (ValueError, OSError, tomllib.TOMLDecodeError) as error:
            response["landmarks_error"] = str(error)
        response["files"] = toml_files(folder, date_time_of(experiment))
        return jsonify(response)

    @app.route("/api/collector/propose", methods=["POST"])
    def collector_propose():
        """{"experiment", "force", "chunk"}: job running roi-proposer propose (no preprocess-sample)."""
        body = request.get_json(silent=True) or {}
        try:
            folder = experiment_folder(root, body.get("experiment"))
        except (ValueError, FileNotFoundError) as error:
            return bad_request(error)
        # an arena whose crop stopped half way (killed, disk full) has empty or truncated videos, which
        # roi-proposer fails on ("moov atom not found"): say so, unless the chunk asked for is complete
        parent = _parent_recording((body.get("experiment") or "").strip().strip("/"))
        if parent is not None:
            completeness = crop_completeness(os.path.dirname(os.path.dirname(folder)))
            chunk = body.get("chunk")
            chunk = None if chunk in (None, "") else int(chunk)
            if completeness and not completeness["complete"] and (
                    chunk is None or any(a <= chunk <= b for a, b in completeness["missing"])):
                return bad_request(ValueError(
                    f"Cannot propose on this arena: {describe_missing(completeness)}. "
                    f"Resume the crop of {parent} (\"Resume crop\" below the editor) and propose again once it is done"))
        if not _propose_lock.acquire(blocking=False):
            return jsonify({"error": "roi-proposer is already running"}), 409
        cmd = [ROI_PROPOSER, "propose", folder, "--no-preprocess-sample"]
        if body.get("force"):
            cmd.append("--force")
        if body.get("chunk") not in (None, ""):
            cmd += ["--chunk", str(int(body["chunk"]))]

        def work(job):
            try:
                job.update(0, status="running", progress=0.1)
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
                output = (result.stdout + result.stderr).strip()
                job.result = {"output": output, "returncode": result.returncode}
                if result.returncode != 0:
                    job.update(0, status="failed", error=output.splitlines()[-1] if output else "failed")
                    raise RuntimeError(output[-800:])
                job.update(0, status="done", progress=1.0)
            finally:
                _propose_lock.release()

        job = start_job(f"roi-proposer propose {body.get('experiment')}", [body.get("experiment")], work)
        return jsonify(job.to_dict()), 202

    @app.route("/api/collector/preview", methods=["GET"])
    def collector_preview():
        try:
            folder = experiment_folder(root, request.args.get("experiment"))
        except (ValueError, FileNotFoundError) as error:
            return bad_request(error)
        path = os.path.join(folder, "rois_proposal.jpg")
        if not os.path.exists(path):
            return jsonify({"error": "No rois_proposal.jpg"}), 404
        return send_file(path, mimetype="image/jpeg", max_age=0)

    @app.route("/api/collector/frame", methods=["GET"])
    def collector_frame():
        """?experiment=&frame_number=: JPEG of that frame of the folder's chunks."""
        try:
            folder = experiment_folder(root, request.args.get("experiment"))
            frame = FRAMES.get(folder, int(request.args["frame_number"]), store_info(folder)["chunksize"])
        except (ValueError, KeyError, FileNotFoundError) as error:
            return jsonify({"error": str(error)}), 404
        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return send_file(io.BytesIO(jpeg.tobytes()), mimetype="image/jpeg", max_age=0)

    @app.route("/api/collector/segment", methods=["POST"])
    def collector_segment():
        """{"experiment", "frame_number", "intensity_ths", "area_ths", "roi_list" (null = whole frame)}:
        contours and areas of the blobs idtrackerai would find."""
        body = request.get_json(silent=True) or {}
        try:
            folder = experiment_folder(root, body.get("experiment"))
            frame = FRAMES.get(folder, int(body["frame_number"]), store_info(folder)["chunksize"])
            intensity = [_number(v, "intensity_ths") for v in body["intensity_ths"]]
            area = [_number(v, "area_ths") for v in body["area_ths"]]
            source = {"rois": [], "_segmentation": {"min_threshold": intensity[0], "max_threshold": intensity[1],
                                                     "min_area": area[0], "max_area": area[1]}}
            for label in body.get("roi_list") or []:
                sign, shape, vertices = rois.roi_vertices(label)
                source["rois"].append({"sign": sign, "vertices": vertices.tolist()})
            if body.get("roi_list") is not None and not source["rois"]:
                return jsonify({"contours": [], "areas": []})
            contours, areas = rois.segment(frame, source)
        except (ValueError, KeyError, TypeError, FileNotFoundError) as error:
            return bad_request(error)
        return jsonify({"contours": contours, "areas": areas})

    @app.route("/api/collector/fit_ellipse", methods=["POST"])
    def collector_fit_ellipse():
        """{"points": [[x, y], ...] (≥ 5)}: the ellipse ROI idtrackerai's GUI makes of them."""
        points = np.asarray((request.get_json(silent=True) or {}).get("points") or [], dtype=np.float32)
        if points.ndim != 2 or len(points) < 5:
            return bad_request("An ellipse needs 5 points or more")
        (cx, cy), (w, h), angle = cv2.fitEllipse(points)
        return jsonify({"center": [round(cx), round(cy)], "axes": [round(w / 2), round(h / 2)], "angle": round(angle)})

    @app.route("/api/collector/arenas_proposal", methods=["POST"])
    def collector_arenas_proposal():
        """{"experiment", "frame_number", "n"}: settings of an arenas.toml splitting the recording
        into n arenas (nothing written: the editor saves them); source detected / grid."""
        body = request.get_json(silent=True) or {}
        try:
            experiment = body["experiment"].strip().strip("/")
            if LOCAL_RE.match(experiment) and LOCAL_RE.match(experiment).group(5):
                raise ValueError("arenas.toml belongs to the whole recording, not to an arena folder")
            folder = experiment_folder(root, experiment)
            n = int(body["n"])
            if not 2 <= n <= MAX_ARENAS:
                raise ValueError(f"n must be between 2 and {MAX_ARENAS}")
            frame_number = int(body["frame_number"])
            chunksize = store_info(folder)["chunksize"]
            frame = FRAMES.get(folder, frame_number, chunksize)
        except (ValueError, KeyError, TypeError, FileNotFoundError) as error:
            return bad_request(f"missing {error}" if isinstance(error, KeyError) else error)
        roi_list, source, detected = propose_arenas(frame, n)
        video = os.path.realpath(os.path.join(folder, f"{frame_number // chunksize:06d}.mp4"))
        settings = {"video_paths": [video], **ARENAS_DEFAULTS, "roi_list": roi_list}
        return jsonify({"settings": settings, "source": source, "detected": detected})

    @app.route("/api/collector/preprocess_sample", methods=["GET"])
    def collector_preprocess_status():
        try:
            folder = experiment_folder(root, request.args.get("experiment"))
        except (ValueError, FileNotFoundError) as error:
            return bad_request(error)
        status = preprocess_status(folder)
        status["arena"] = bool(LOCAL_RE.match(request.args["experiment"].strip().strip("/")).group(5))
        try:
            status["default_range"] = preprocess_chunks(folder)
        except FileNotFoundError as error:
            status["default_range"] = None
            status["range_error"] = str(error)
        status["samples_per_chunk_default"] = PREPROCESS_SAMPLES_PER_CHUNK
        return jsonify(status)

    @app.route("/api/collector/preprocess_sample", methods=["POST"])
    def collector_preprocess_start():
        """{"experiment", "start_chunk", "end_chunk" (inclusive), "samples_per_chunk"}: starts
        preprocess-sample in the background (409 if one checks this folder already)."""
        body = request.get_json(silent=True) or {}
        try:
            folder = experiment_folder(root, body.get("experiment"))
            date_conf = _date_conf(folder)
            if not os.path.exists(date_conf):
                name = os.path.basename(date_conf)[:-len(".conf")]
                raise ValueError(f"No {name}.conf: save {name}.toml first")
            if body.get("start_chunk") in (None, "") or body.get("end_chunk") in (None, ""):
                start, end = preprocess_chunks(folder)
            else:
                start, end = int(body["start_chunk"]), int(body["end_chunk"])
            samples = int(body.get("samples_per_chunk") or PREPROCESS_SAMPLES_PER_CHUNK)
            if not 0 <= start <= end or samples < 1:
                raise ValueError("Need 0 ≤ start chunk ≤ end chunk and samples per chunk ≥ 1")
        except (ValueError, FileNotFoundError) as error:
            return bad_request(error)
        if preprocess_process(folder) is not None:
            return jsonify({"error": "preprocess-sample is already running on this experiment"}), 409
        sync_arena_conf(folder)
        try:
            index = refresh_store_index(folder)
        except Exception as error:
            logger.exception("Cannot remake the index.db of %s", folder)
            return jsonify({"error": f"Cannot remake index.db: {error}"}), 500
        pid = start_preprocess(folder, start, end, samples)
        return jsonify({"pid": pid, "start_chunk": start, "end_chunk": end, "samples_per_chunk": samples,
                        "index": index})

    @app.route("/api/collector/preprocess_sample/stop", methods=["POST"])
    def collector_preprocess_stop():
        try:
            folder = experiment_folder(root, (request.get_json(silent=True) or {}).get("experiment"))
        except (ValueError, FileNotFoundError) as error:
            return bad_request(error)
        process = preprocess_process(folder)
        if process is None:
            return jsonify({"error": "preprocess-sample is not running on this experiment"}), 409
        try:
            kill_tree(process.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            process.terminate()
        return jsonify({"stopped": process.pid})

    def _whole_recording(experiment):
        experiment = (experiment or "").strip().strip("/")
        folder = experiment_folder(root, experiment)
        if LOCAL_RE.match(experiment).group(5):
            raise ValueError("imgstore-crop-arenas splits the whole recording, not an arena folder")
        return folder

    @app.route("/api/collector/crop_arenas", methods=["GET"])
    def collector_crop_status():
        """?experiment=: imgstore-crop-arenas of the recording (running, progress, log, arenas made)."""
        experiment = (request.args.get("experiment") or "").strip().strip("/")
        try:
            folder = experiment_folder(root, experiment)
        except (ValueError, FileNotFoundError) as error:
            return bad_request(error)
        parent = _parent_recording(experiment)
        if parent is not None:
            # an arena: the state of the crop that made it (the whole recording's), to resume it from here
            status = crop_status(os.path.dirname(os.path.dirname(folder)))
            status.update(arena=True, recording=parent, queue=gpu_queue.find("crop_arenas", parent))
            return jsonify(status)
        status = crop_status(folder)
        status["queue"] = gpu_queue.find("crop_arenas", experiment)
        status.update(arena=False, command=" ".join(
            ["imgstore-crop-arenas", "--input", "metadata.yaml", "--arenas", "arenas.toml"] + CROP_ARGS))
        return jsonify(status)

    @app.route("/api/collector/crop_arenas", methods=["POST"])
    def collector_crop_start():
        """{"experiment", "resume"}: queues imgstore-crop-arenas (with --resume when resume) on the
        recording's saved arenas.toml in the GPU queue, which starts it when the GPU has room
        (409 if it runs or waits there already)."""
        body = request.get_json(silent=True) or {}
        experiment = (body.get("experiment") or "").strip().strip("/")
        try:
            folder = _whole_recording(experiment)
            if not os.path.exists(os.path.join(folder, "arenas.toml")):
                raise ValueError("No arenas.toml: make and save it first")
            if not os.path.exists(CROP_ARENAS):
                raise ValueError(f"{CROP_ARENAS} not found (set CROP_ARENAS)")
        except (ValueError, FileNotFoundError) as error:
            return bad_request(error)
        if crop_process(folder) is not None:
            return jsonify({"error": "imgstore-crop-arenas is already running on this recording"}), 409
        resume = bool(body.get("resume"))
        try:
            entry = gpu_queue.enqueue("crop_arenas", f"{experiment}{' (resume)' if resume else ''}", experiment,
                                      {"folder": folder, "resume": resume}, os.path.join(folder, CROP_LOG))
        except FileExistsError as error:
            return jsonify({"error": str(error)}), 409
        return jsonify({"queued": entry})

    @app.route("/api/collector/running", methods=["GET"])
    def collector_running():
        """imgstore-crop-arenas and preprocess-sample runs going on now, with their progress."""
        return jsonify({"runs": running_tools(root), "now": time.time()})

    @app.route("/api/collector/crop_arenas/stop", methods=["POST"])
    def collector_crop_stop():
        """Stops the recording's imgstore-crop-arenas, or takes it out of the GPU queue."""
        experiment = ((request.get_json(silent=True) or {}).get("experiment") or "").strip().strip("/")
        try:
            folder = _whole_recording(experiment)
        except (ValueError, FileNotFoundError) as error:
            return bad_request(error)
        entry = gpu_queue.find("crop_arenas", experiment)
        if entry is not None:
            gpu_queue.cancel(entry["id"])
            return jsonify({"stopped": entry.get("pid"), "cancelled": entry["status"] == "queued"})
        process = crop_process(folder)
        if process is None:
            return jsonify({"error": "imgstore-crop-arenas is not running on this recording"}), 409
        try:
            kill_tree(process.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            process.terminate()
        return jsonify({"stopped": process.pid})
