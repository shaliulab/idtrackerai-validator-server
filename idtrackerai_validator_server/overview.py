"""
overview.py  —  metadata of every experiment listed in $FLYHOSTEL_VIDEOS/index.txt,
for the frontend's Overview tab.

GET /api/overview returns one record per experiment (path-derived fields, a few
METADATA fields, whether validated tables exist) with one record per fly taken
from its `ethoscope_metadata` table. The fly columns are not fixed: every column
found in any experiment is returned, ordered by how many flies have a value.

The light cycle is not always in `light_cycle`: depending on the metadata sheet it
was written in `condition`, `experiment` or appended to `vial` ("sucrose vial LD").
`merge_light_cycle` gathers it into `light_cycle` (the database is not changed),
records where it came from in `light_cycle_source`, and lists every non-standard
case in the experiment's `light_cycle_flags`.

Reading ~500 databases takes ~10 s, so each one is cached until its mtime changes;
`?refresh=1` drops the cache.

`deg_videos`: number of DEG video folders (chunk of a fly) of the experiment with
labelled frames (deg_labels.labelled_videos), not cached with the record.

Experiments not analyzed yet (folder in $FLYHOSTEL_VIDEOS but no database) are
taken from the metadata sheets: the CSV exports in $FLYHOSTEL_METADATA of every
sheet listed under SHEETS in the googleapi config. They come with `analyzed: False`
and their flies from the sheet rows.

`flyhostel_night` (per fly) and `first_night` (per experiment): flies may go through
the FlyHostel more than once, on consecutive days. A fly is identified by its
ethoscope run (`machine_name`, `date`, `region_id`); when the same fly is in an
experiment of the same FlyHostel the day before, this is not its first night
(`annotate_nights`, the automatic version of the sheets' `experiment_order`).
`days_in_flyhostel_before` (per fly, and the largest of its flies per experiment):
days since the first FlyHostel experiment of the same ethoscope fly, in any FlyHostel
and with any gap, the rule of the analysis pipelines (sleep_transfer keeps per
ethoscope fly only its earliest flyhostel_date): 0 for a fresh fly.

POST /api/overview/reindex rewrites index.txt in a background job (jobs.py) with
experiments.INDEX_COMMAND: the databases of the experiment folders, as by hand with
find -L -maxdepth 4 -mindepth 4 -regex .*FlyHostel.*db -not -name index.db, and those
of their arenas (FlyHostel<N>/<X>X/<date>/arenas/<n>/*db, multi-arena recordings).

GET /api/overview/progress: how far the GET /api/overview being answered is (`running`,
`phase` databases / sheets / deg / nights, `done` / `total` databases, `started`,
`ended`, `waiting`: scans queued behind the one running) and the server's `load`
(1, 5, 15 min load average) and `cpus`. Reads no database and takes no lock the scan
holds: the Overview tab polls it while the table loads ("Loading metadata… 12 s",
"slow: server busy"). Neither it nor POST /api/overview/reindex, nor the metadata
routes of metadata_sync.py the tab's toolbar uses (download_sheets), wait for a scan.
"""
import io
import os
import re
import glob
import subprocess
import math
import sqlite3
import logging
import datetime
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import yaml
import pandas as pd
from flask import jsonify, request

from idtrackerai_validator_server.jobs import start_job
from idtrackerai_validator_server.experiments import INDEX_COMMAND, VALIDATED_TABLES, index_lines
from idtrackerai_validator_server.oscompat import IS_WINDOWS, posix_relpath
from idtrackerai_validator_server.compat import normalize_arena
from idtrackerai_validator_server import lab_paths

logger = logging.getLogger(__name__)

# Values meaning "not filled in" in the metadata sheets.
MISSING = {"", "nan", "none", "na", "n/a", "null"}
# Columns that are spreadsheet debris (" ", "_", "Unnamed: 3", "03-02") are dropped.
COLUMN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
# Per-experiment, path-derived or redundant with the experiment record.
SKIP_COLUMNS = {"Dropbox_link", "basedir", "flyhostel_number", "flyhostel_date", "flyhostel_time", "row_id"}
PATH_RE = re.compile(r"(FlyHostel\d+)/(\d+)X/(\d{4}-\d{2}-\d{2})_(\d{2}-\d{2}-\d{2})")
ARENA_RE = re.compile(r"/arenas/(\d+)$")

# Where the light cycle may be written, in order of trust. Outside `light_cycle`
# the value is taken as a whole word, so "LD+2blob" and "normal food vial DD" count.
LIGHT_CYCLE_COLUMNS = ("light_cycle", "condition", "experiment", "vial")
LIGHT_CYCLES = {"LD", "DD", "LL"}
LIGHT_CYCLE_RE = re.compile(r"\b(LD|DD|LL)\b")

GOOGLEAPI_CONFIG = lab_paths.GOOGLEAPI_CONFIG
METADATA_DIR = lab_paths.FLYHOSTEL_METADATA
# CSV export of a sheet: "ethoscope&flyhostel_metadata<version> - <sheet>.csv", latest version wins
SHEET_FILE_RE = re.compile(r"metadata(\d+) - (.+)\.csv$")

# A fly is on its night N+1 when it was in an experiment of the same FlyHostel up to this many days before.
MAX_NIGHT_GAP_DAYS = 1

_cache = {}                 # db path -> (mtime, record)
_scan_lock = threading.Lock()
_reindex_lock = threading.Lock()
# What the scan answering GET /api/overview is doing (GET /api/overview/progress).
_progress = {"running": False, "phase": None, "done": 0, "total": 0, "started": None, "ended": None,
             "waiting": 0}
_progress_lock = threading.Lock()


def _set_progress(**fields):
    with _progress_lock:
        _progress.update(fields)


def _bump_done():
    with _progress_lock:
        _progress["done"] += 1


def load_average():
    """1, 5, 15 min load average, None when the system has none (no psutil on Windows)."""
    try:
        return list(os.getloadavg())
    except (AttributeError, OSError):
        try:
            import psutil
            return list(psutil.getloadavg())
        except Exception:
            return None


def progress():
    with _progress_lock:
        out = dict(_progress)
    out.update(now=time.time(), load=load_average(), cpus=os.cpu_count())
    return out


def _clean(value):
    if value is None:
        return None
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if value.is_integer():
            value = int(value)
    text = str(value).strip()
    return None if text.lower() in MISSING else text


def _light_cycle_of(fly):
    """[(column, value, raw)] of every column holding a light cycle."""
    found = []
    for column in LIGHT_CYCLE_COLUMNS:
        raw = fly.get(column)
        if raw is None:
            continue
        if raw.upper() in LIGHT_CYCLES:
            found.append((column, raw.upper(), raw))
        elif column != "light_cycle":
            cycles = set(LIGHT_CYCLE_RE.findall(raw.upper()))
            if len(cycles) == 1:
                found.append((column, cycles.pop(), raw))
    return found


def merge_light_cycle(flies):
    """Set `light_cycle` and `light_cycle_source` of every fly; return the flags.

    A fly without a light cycle of its own takes the one of the other flies of
    the experiment, if they agree (they share the chamber).
    """
    flags = []
    raw_light_cycle = {}
    for i, fly in enumerate(flies):
        found = _light_cycle_of(fly)
        if fly.get("light_cycle") is not None and not found:
            raw_light_cycle[i] = fly["light_cycle"]          # unrecognised value: keep it
        if not found:
            continue
        column, value, raw = found[0]
        fly["light_cycle"] = value
        fly["light_cycle_source"] = column
        if column != "light_cycle":
            flags.append(f"in {column}" + ("" if raw.upper() == value else f" (\"{raw}\")"))
        others = {v for _, v, _ in found[1:]}
        if others - {value}:
            flags.append("conflict: " + ", ".join(f"{c} = \"{r}\"" for c, _, r in found))

    values = {fly["light_cycle"] for fly in flies if fly.get("light_cycle_source")}
    missing = [fly for fly in flies if not fly.get("light_cycle_source")]
    if len(values) > 1:
        flags.append("flies differ: " + ", ".join(sorted(values)))
    elif len(values) == 1 and missing:
        value = values.pop()
        for fly in missing:
            if fly.get("light_cycle") is None:
                fly["light_cycle"] = value
                fly["light_cycle_source"] = "other flies"
        flags.append(f"missing for {len(missing)} of {len(flies)} flies, filled from the others")
    for i, value in raw_light_cycle.items():
        flags.append(f"unrecognised light_cycle \"{value}\"")

    return sorted(set(flags), key=flags.index)


def _base_record(experiment):
    match = PATH_RE.search(experiment)
    return {
        "experiment": experiment,
        "flyhostel": match.group(1) if match else None,
        "group_size": int(match.group(2)) if match else None,
        "date": match.group(3) if match else None,
        "start_time": match.group(4).replace("-", ":") if match else None,
        "arena": int(arena.group(1)) if (arena := ARENA_RE.search(experiment)) else None,
        "has_val": False,
        "duration_h": None,
        "flies": [],
        "light_cycle_flags": [],
        "analyzed": True,
        "error": None,
    }


def _fly_rows(df):
    """One dict per row of an ethoscope_metadata table / sheet, junk columns and empty values dropped."""
    df.columns = [str(c).strip() for c in df.columns]
    keep = [c for c in df.columns if COLUMN_RE.fullmatch(c) and c not in SKIP_COLUMNS]
    flies = []
    for _, row in df[keep].iterrows():
        fly = {}
        for column in keep:
            value = _clean(row[column])
            if value is not None:
                fly[column] = value
        flies.append(fly)
    return flies


def _read_experiment(root, relpath):
    path = os.path.join(root, relpath)
    record = _base_record(os.path.dirname(os.path.normpath(relpath)))
    try:
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5) as conn:
            fields = dict(conn.execute(
                "SELECT field, value FROM METADATA WHERE field IN "
                "('ethoscope_metadata', 'chunks', 'chunksize', 'framerate')"
            ).fetchall())
            tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        record["has_val"] = all(table in tables for table in VALIDATED_TABLES)

        try:
            first, last = (int(c) for c in fields["chunks"].split(","))
            seconds = (last - first + 1) * float(fields["chunksize"]) / float(fields["framerate"])
            record["duration_h"] = round(seconds / 3600, 1)
        except (KeyError, ValueError, ZeroDivisionError):
            pass

        if fields.get("ethoscope_metadata"):
            df = pd.read_csv(io.StringIO(fields["ethoscope_metadata"]), index_col=0, dtype=str)
            record["flies"] = _fly_rows(df)
            record["light_cycle_flags"] = merge_light_cycle(record["flies"])
    except Exception as error:     # a broken database must not hide the others
        record["error"] = str(error)
    return record


def sheet_files():
    """{sheet: csv path} of the sheets listed in the googleapi config, latest export of each."""
    with open(GOOGLEAPI_CONFIG) as handle:
        sheets = yaml.safe_load(handle).get("SHEETS") or []
    latest = {}
    for path in glob.glob(os.path.join(METADATA_DIR, "*.csv")):
        match = SHEET_FILE_RE.search(os.path.basename(path))
        if match and match.group(2) in sheets:
            version = int(match.group(1))
            if match.group(2) not in latest or version > latest[match.group(2)][0]:
                latest[match.group(2)] = (version, path)
    return {sheet: latest[sheet][1] for sheet in sheets if sheet in latest}, \
        [sheet for sheet in sheets if sheet not in latest]


def _has_database(folder):
    """Same rule as the index command: a non-empty *db file in the folder (or one of its arenas) other than index.db."""
    return any(os.path.basename(p) != "index.db" and os.path.getsize(p) > 0
               for pattern in ("*db", "arenas/*/*db") for p in glob.glob(os.path.join(folder, pattern)))


def _sheet_experiment(root, basedir, arena):
    """Folder (relative to `root`) of a sheet row: the experiment of its basedir or, for a
    row with an arena, that arena of the recording. The basedir of an arena row has the
    arena's NX (FlyHostel1/1X/<date>), the folder the whole hostel's (FlyHostel1/4X/<date>/arenas/1)."""
    match = PATH_RE.search(basedir)
    if not match:
        return None
    arena = normalize_arena(arena)
    if arena is None:
        return match.group(0)
    hostel, _, date, time = match.groups()
    folders = sorted(glob.glob(os.path.join(root, hostel, "*X", f"{date}_{time}", "arenas", str(arena))))
    if len(folders) != 1:
        return None
    return posix_relpath(folders[0], root)


def scan_not_analyzed(root, known):
    """Experiments (or arenas) of the metadata sheets with a folder in `root` but no database.

    `known`: experiments already read from index.txt. An experiment in several sheets
    takes its flies from the first one (config order) and lists them all in `sheets`.
    Returns (records, warnings).
    """
    files, missing = sheet_files()
    warnings = [f"no CSV export of sheet \"{sheet}\" in {METADATA_DIR}" for sheet in missing]
    records = {}
    for sheet, path in files.items():
        try:
            df = pd.read_csv(path, dtype=str)
        except Exception as error:
            warnings.append(f"could not read {os.path.basename(path)}: {error}")
            continue
        if "basedir" not in df.columns:
            warnings.append(f"{os.path.basename(path)} has no basedir column")
            continue
        arenas = df["arena"] if "arena" in df.columns else pd.Series(None, index=df.index)
        keys = {key: _sheet_experiment(root, *key) for key in set(zip(df["basedir"].fillna(""), arenas))}
        experiments = pd.Series([keys[key] for key in zip(df["basedir"].fillna(""), arenas)], index=df.index)
        for experiment, rows in df.groupby(experiments, sort=False):
            if not experiment or experiment in known:
                continue
            if experiment in records:
                records[experiment]["sheets"].append(sheet)
                continue
            folder = os.path.join(root, experiment)
            if not os.path.isdir(folder) or _has_database(folder):
                continue
            record = _base_record(experiment)
            record.update(analyzed=False, sheets=[sheet], flies=_fly_rows(rows.copy()))
            record["light_cycle_flags"] = merge_light_cycle(record["flies"])
            records[experiment] = record
    return list(records.values()), warnings


def sheet_flies(root, experiment):
    """Fly rows of a not-analyzed experiment (slash form) from the metadata sheets, [] if none."""
    try:
        records, _ = scan_not_analyzed(root, set())
    except Exception as error:
        logger.warning("Could not read the metadata sheets: %s", error)
        return []
    for record in records:
        if record["experiment"] == experiment:
            return record["flies"]
    return []


def rebuild_index(root):
    """Rewrite index.txt; returns the number of databases listed. The old file is only
    replaced once find has produced a list."""
    if IS_WINDOWS:      # no GNU find
        lines = index_lines(root)
        if not lines:
            raise RuntimeError(f"no database found under {root}")
    else:
        result = subprocess.run(INDEX_COMMAND, cwd=root, capture_output=True, text=True, timeout=600)
        lines = [line for line in result.stdout.splitlines() if line.strip()]
        if not lines:
            raise RuntimeError(f"find listed no database (exit {result.returncode}): {result.stderr.strip()[:500]}")
        if result.returncode != 0:      # e.g. a broken link or an unreadable folder: keep what was found
            logger.warning("find exited with %s: %s", result.returncode, result.stderr.strip()[:2000])
    tmp = os.path.join(root, "index.txt.tmp")
    with open(tmp, "w") as handle:
        handle.write("\n".join(lines) + "\n")
    os.replace(tmp, os.path.join(root, "index.txt"))
    return len(lines)


def scan(root, refresh=False):
    with open(os.path.join(root, "index.txt")) as handle:
        paths = [line.strip() for line in handle if line.strip()]

    with _progress_lock:
        _progress["waiting"] += 1
    try:
        _scan_lock.acquire()
    finally:
        with _progress_lock:
            _progress["waiting"] -= 1
    try:
        _set_progress(running=True, phase="databases", done=0, total=len(paths), started=time.time(), ended=None)
        return _scan_locked(root, paths, refresh)
    finally:
        _set_progress(running=False, phase=None, ended=time.time())
        _scan_lock.release()


def _scan_locked(root, paths, refresh):
    """scan() under _scan_lock (one scan at a time, so its progress is the one shown)."""
    if refresh:
        _cache.clear()

    def load(relpath):
        path = os.path.join(root, relpath)
        try:
            try:
                mtime = os.path.getmtime(path)
            except OSError as error:
                return {"experiment": os.path.dirname(os.path.normpath(relpath)), "flies": [],
                        "light_cycle_flags": [], "error": str(error)}
            cached = _cache.get(path)
            if cached and cached[0] == mtime:
                return cached[1]
            record = _read_experiment(root, relpath)
            _cache[path] = (mtime, record)
            return record
        finally:
            _bump_done()

    with ThreadPoolExecutor(max_workers=8) as pool:
        records = list(pool.map(load, paths))

    warnings = []
    _set_progress(phase="sheets")
    try:
        pending, warnings = scan_not_analyzed(root, {record["experiment"] for record in records})
        records += pending
    except Exception as error:     # the analyzed experiments are still worth showing
        logger.exception("Could not read the metadata sheets")
        warnings.append(f"could not read the metadata sheets: {error}")

    # DEG video folders (chunk of a fly) with labelled frames, the ground truth ethograms
    _set_progress(phase="deg")
    try:
        from idtrackerai_validator_server.deg_labels import labelled_videos
        deg = labelled_videos()
    except Exception as error:
        logger.exception("Could not read the DEG labels")
        warnings.append(f"could not read the DEG labels: {error}")
        deg = {}
    records = [{**record, "deg_videos": deg.get(record["experiment"], 0)} for record in records]
    _set_progress(phase="nights")
    records = annotate_nights(records)

    coverage = Counter(column for record in records for fly in record["flies"] for column in fly)
    return {
        "experiments": records,
        "warnings": warnings,
        # every fly-level column, the most often filled in first
        "fly_columns": [{"name": name, "count": count} for name, count in coverage.most_common()],
        "n_flies": sum(len(record["flies"]) for record in records),
    }


def _fly_key(flyhostel, fly):
    """(FlyHostel, ethoscope, date, ROI) identifying a fly across experiments, None if incomplete."""
    machine, date, region = fly.get("machine_name"), fly.get("date"), fly.get("region_id")
    if not (flyhostel and machine and date and region):
        return None
    region = region[:-2] if region.endswith(".0") else region
    return (flyhostel, machine.strip().upper(), date.strip(), region.strip())


def _day(value):
    try:
        return datetime.date.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def annotate_nights(records):
    """New records whose flies carry `flyhostel_night` ("1" = first time in the FlyHostel)
    and `previous_experiment`, and the experiment `first_night`: "yes" (every fly whose
    run is known is on its first night), "no" (none is), "mixed", None (no fly known),
    `repeat_flies` and `previous_experiments`; per fly and per experiment (max of its
    flies, None when no fly is known) `days_in_flyhostel_before`."""
    runs = defaultdict(list)        # fly key -> [(day, experiment)]
    for record in records:
        day = _day(record.get("date"))
        for fly in record.get("flies", []):
            key = _fly_key(record.get("flyhostel"), fly)
            if key and day:
                runs[key].append((day, record["experiment"]))

    # first FlyHostel day of each ethoscope fly, whatever the FlyHostel (as the analysis pipelines)
    first_day = {}
    for key, visits in runs.items():
        eid = key[1:]
        first_day[eid] = min([d for d, _ in visits] + ([first_day[eid]] if eid in first_day else []))

    nights = {}                     # (key, experiment) -> (night, previous experiment)

    def night_of(key, day, experiment, depth=0):
        if (key, experiment) in nights:
            return nights[(key, experiment)]
        before = [(d, e) for d, e in runs[key]
                  if e != experiment and 0 < (day - d).days <= MAX_NIGHT_GAP_DAYS]
        result = (1, None)
        if before and depth < 50:
            d, e = max(before)
            result = (night_of(key, d, e, depth + 1)[0] + 1, e)
        nights[(key, experiment)] = result
        return result

    out = []
    for record in records:
        day = _day(record.get("date"))
        flies, known, repeat, previous, days_before = [], 0, 0, [], None
        for fly in record.get("flies", []):
            key = _fly_key(record.get("flyhostel"), fly)
            if key and day:
                night, prev = night_of(key, day, record["experiment"])
                days = (day - first_day[key[1:]]).days
                days_before = max(days, days_before or 0)
                fly = {**fly, "flyhostel_night": str(night), "days_in_flyhostel_before": str(days)}
                known += 1
                if prev:
                    fly["previous_experiment"] = prev
                    repeat += 1
                    if prev not in previous:
                        previous.append(prev)
            flies.append(fly)
        first = None if not known else "yes" if not repeat else "no" if repeat == known else "mixed"
        out.append({**record, "flies": flies, "first_night": first, "repeat_flies": repeat,
                    "known_flies": known, "previous_experiments": previous,
                    "days_in_flyhostel_before": days_before})
    return out


def register_overview(app):

    @app.route("/api/overview", methods=["GET"])
    def get_overview():
        root = os.environ["FLYHOSTEL_VIDEOS"]
        try:
            return jsonify(scan(root, refresh=request.args.get("refresh") == "1"))
        except Exception as error:
            logger.exception("Could not build the overview")
            return jsonify({"error": str(error)}), 500

    @app.route("/api/overview/progress", methods=["GET"])
    def get_overview_progress():
        """How far the scan of GET /api/overview is, and the server's load: never waits for the scan."""
        return jsonify(progress())

    @app.route("/api/overview/reindex", methods=["POST"])
    def reindex():
        """Start a job rewriting $FLYHOSTEL_VIDEOS/index.txt (one at a time)."""
        root = os.environ["FLYHOSTEL_VIDEOS"]
        if not _reindex_lock.acquire(blocking=False):
            return jsonify({"error": "index.txt is already being rebuilt"}), 409

        def work(job):
            try:
                job.update(0, status="running", progress=0.5)
                count = rebuild_index(root)
                job.update(0, status="done", progress=1.0, count=count)
            finally:
                _reindex_lock.release()

        try:
            job = start_job("Rebuild index.txt", ["index.txt"], work)
        except Exception:
            _reindex_lock.release()
            raise
        return jsonify(job.to_dict())
