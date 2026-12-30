import io
import os
import time
from threading import Lock, Timer
import shutil
import sys
import argparse
from collections import OrderedDict
import re
import traceback
import logging
from flask import Flask, jsonify, request, send_from_directory, send_file
from flask_cors import CORS
from flask import g, has_request_context
import numpy as np
import pandas as pd
import cv2
from sqlalchemy import func
from sqlalchemy.orm import Session
from flask import session
import h5py
from pathlib import Path

import importlib

from idtrackerai_validator_server.oscompat import add_env_to_path

# Windows: the env's Library\bin (rclone, ffmpeg, DLLs) first in PATH, also for child processes,
# when the server was started without `conda activate`
add_env_to_path()
# a request that only needs a few ms of Python waits for each of the others computing at least this long, many times over
# (Python's default is 5 ms)
sys.setswitchinterval(0.001)

from idtrackerai_validator_server.compat import (
    check_if_validated,
    get_identities,
    get_number_of_animals,
    get_square_width,
    get_square_height,
    MISSING,
    features as install_features,
)


from idtrackerai_validator_server.constants import (
    WITH_FRAGMENTS, first_chunk, FRAMES_DIR, INCLUDE_POSE
)
from idtrackerai_validator_server.database import DatabaseManager
from idtrackerai_validator_server import views as views_mod
from idtrackerai_validator_server.views import Registry, OpenExperiment, CURRENT_VIEW
from idtrackerai_validator_server.experiments import to_flat, to_relpath
from idtrackerai_validator_server.backend import (
    load_experiment,
    generate_database_filename,
    process_frame,
    list_experiments,
    has_database,
    load_experiment_without_database,
    frame_time_from_index,
)
from idtrackerai_validator_server.exchange_bundle import bundle_info, bundle_contours
from idtrackerai_validator_server.auth import register_auth
from idtrackerai_validator_server.jobs import register_jobs
from idtrackerai_validator_server.ethoscope import register_ethoscope
from idtrackerai_validator_server.overview import (
    register_overview, scan_not_analyzed, sheet_flies, merge_light_cycle, LIGHT_CYCLE_COLUMNS, _clean,
)
from idtrackerai_validator_server.validation_csv import register_validation_csv
from idtrackerai_validator_server.cvat import register_cvat
from idtrackerai_validator_server.cvat_launch import register_cvat_launch
from idtrackerai_validator_server.data_management import register_data_management
from idtrackerai_validator_server.restore import register_restore
from idtrackerai_validator_server.dropbox_files import register_dropbox_files
from idtrackerai_validator_server.qc import register_qc
from idtrackerai_validator_server.swaps import register_swaps
from idtrackerai_validator_server.monitor import register_monitor
from idtrackerai_validator_server.pipeline_csv import register_pipeline_csv
from idtrackerai_validator_server.vsc_send import register_vsc_send
from idtrackerai_validator_server.resources import register_resources
from idtrackerai_validator_server.gpu_queue import register_gpu_queue
from idtrackerai_validator_server.box_annotations import register_box_annotations
from idtrackerai_validator_server.label_check import register_label_check
from idtrackerai_validator_server.conflict_video import register_conflict_video
from idtrackerai_validator_server.stale_boxes import register_stale_boxes
from idtrackerai_validator_server.review_sets import register_review_sets
from idtrackerai_validator_server.lasting_swaps import register_lasting_swaps
from idtrackerai_validator_server.annotate_pack import cached_contours, register_annotate_pack
from idtrackerai_validator_server.blobs_collection import (
    read_blobs, clear_cache as clear_blobs_cache, session_chunks, has_blobs_collections,
)
from idtrackerai_validator_server import rois as roi_sources
from idtrackerai_validator_server.gdrive_exchange import register_gdrive_exchange
from idtrackerai_validator_server.updater import register_updater, installed_version, detect_install, source_version
from idtrackerai_validator_server.tutorials import register_tutorials


def _optional(module, *names):
    """Attributes of an idtrackerai_validator_server module that needs flyhostel (or another package not
    every install has, see compat.py), or None for each when it does not import (recorded in MISSING)."""
    try:
        mod = importlib.import_module(f"idtrackerai_validator_server.{module}")
    except ImportError as error:
        MISSING[module] = str(error)
        logging.getLogger(__name__).warning("%s left out: %s", module, error)
        return (None,) * len(names) if len(names) > 1 else None
    values = tuple(getattr(mod, name) for name in names)
    return values if len(names) > 1 else values[0]


register_pe_validation = _optional("pe_validation", "register_pe_validation")
register_pe_composition = _optional("pe_composition", "register_pe_composition")
register_ethogram = _optional("ethogram", "register_ethogram")
register_leg_validation = _optional("leg_validation", "register_leg_validation")
register_flight_validation = _optional("flight_validation", "register_flight_validation")
register_flight_predictions = _optional("flight_predictions", "register_flight_predictions")
register_clip_movies = _optional("clip_movies", "register_clip_movies")
register_ethogram_movie = _optional("ethogram_movie", "register_ethogram_movie")
register_deg_labels = _optional("deg_labels", "register_deg_labels")
register_metadata_sync = _optional("metadata_sync", "register_metadata_sync")
register_data_collector = _optional("data_collector", "register_data_collector")
register_pose, get_h5_file, close_h5_files = _optional("pose", "register_pose", "get_h5_file", "close_h5_files")
register_sleap_labels = _optional("sleap_labels", "register_sleap_labels")
register_sleap_train = _optional("sleap_train", "register_sleap_train")
IncubatorEnvironment = _optional("environment", "IncubatorEnvironment")
(sleep_bouts, find_sleep_bout, _sleep_cache, load_interactions, find_interaction,
 interactions_path) = _optional("utils", "sleep_bouts", "find_sleep_bout", "SLEEP_CACHE", "load_interactions",
                                "find_interaction", "interactions_path")
if close_h5_files is None:
    def get_h5_file(*args, **kwargs):
        return None

    def close_h5_files():
        pass
if _sleep_cache is None:
    _sleep_cache = {}
if IncubatorEnvironment is None:
    class IncubatorEnvironment:
        """No incubator readings without flyhostel"""

        def open(self, basedir):
            return None

        def at(self, frame_time):
            return {"temperature": None, "humidity": None}


def _register(register, *args, **kwargs):
    """register(app, ...) unless its module was left out"""
    if register is not None:
        register(app, *args, **kwargs)

# Initialize logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger=logging.getLogger(__name__)
logging.getLogger("idtrackerai_validator_server.backend").setLevel(logging.DEBUG)
logging.getLogger("imgstore").setLevel(logging.WARNING)
logging.getLogger("watchdog.observers").setLevel(logging.WARNING)

# Experiment opened at start (folder relative to $FLYHOSTEL_VIDEOS, FlyHostel1/4X/<date>/arenas/1 for an arena): the
# default view's, i.e. what requests without a view id and new browser tabs start with (views.py)
STARTUP_EXPERIMENT_ = os.environ.get("VALIDATOR_EXPERIMENT", None)
STARTUP_EXPERIMENT = to_relpath(STARTUP_EXPERIMENT_) if STARTUP_EXPERIMENT_ else None

# USE_VAL="True"/"False" forces the tracking source for every experiment; unset,
# each loaded experiment starts from default_use_val() and the "Validated
# tracking" box switches it until the next experiment is loaded.
USE_VAL = os.environ.get("USE_VAL", None)
if USE_VAL is not None:
    USE_VAL = USE_VAL == "True"


def default_use_val(experiment):
    """Validated tracking (the *_VAL tables) for groups, raw tracking for single
    flies; never the validated tables when the experiment has none."""
    if USE_VAL is not None:
        return USE_VAL
    try:
        group = get_number_of_animals(to_flat(experiment)) > 1
    except Exception as error:
        logger.warning("Could not count the animals of %s: %s", experiment, error)
        group = True
    if not group:
        return False
    validated = check_if_validated(generate_database_filename(experiment)) == "_VAL"
    if not validated:
        logger.warning("%s has no validated tables, showing raw tracking", experiment)
    return validated

# Initialize application with CORS settings
FRONTEND_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend")

app = Flask(__name__, static_folder=None)


CORS(app)
# Login form and session cookie when VALIDATOR_USERNAME and VALIDATOR_PASSWORD are set
register_auth(app)

_register(register_pe_validation, get_selected_experiment=lambda: _selected())
_register(register_pe_composition, get_selected_experiment=lambda: _selected())
_register(register_ethogram, get_selected_experiment=lambda: _selected())
_register(register_leg_validation)
_register(register_flight_validation)
_register(register_flight_predictions)
_register(register_clip_movies)
_register(register_ethogram_movie)
_register(register_deg_labels)
register_jobs(app)
register_overview(app)
_register(register_metadata_sync)
register_validation_csv(app, get_selected_experiment=lambda: _selected())
register_cvat(app, get_selected_experiment=lambda: _selected())
register_cvat_launch(app)
register_data_management(app, get_selected_experiment=lambda: _selected(),
                         get_loaded_experiments=lambda: registry.experiments_in_views())
register_restore(app)
register_dropbox_files(app)
register_monitor(app)
register_resources(app)
_register(register_data_collector)
register_pipeline_csv(app)
# experiments being fetched from cv2 are not sent to the VSC meanwhile
register_vsc_send(app, busy=lambda: set(getattr(sys.modules.get("idtrackerai_validator_server.data_collector"), "_fetching", ())))


def _qc_state():
    oe, manager = _current()
    if manager is None:
        return None
    return {"experiment": oe.experiment, "dbfile": manager.dbfile,
            "table": manager.tables["IDENTITY"].__tablename__,
            "n_animals": oe.n_animals, "chunksize": int(oe.chunksize), "framerate": float(oe.framerate)}


register_qc(app, get_state=_qc_state)


def _swaps_state():
    oe, manager = _current()
    if manager is None:
        return None
    return {"experiment": oe.experiment, "dbfile": manager.dbfile, "use_val": bool(manager.use_val),
            "n_animals": int(oe.n_animals), "chunksize": int(oe.chunksize), "framerate": float(oe.framerate)}


register_swaps(app, get_state=_swaps_state)


def _fly_centroid(oe, manager, frame_number, identity):
    """(x, y) of the fly with that identity at that frame (with 1 fly, its only row)."""
    tables = manager.tables
    rows = tables["ROI_0"].query.filter_by(frame_number=frame_number).all()
    if oe.n_animals == 1:
        return (rows[0].x, rows[0].y) if rows else None
    ids = {r.in_frame_index: r.identity for r in tables["IDENTITY"].query.filter_by(frame_number=frame_number).all()}
    return next(((r.x, r.y) for r in rows if ids.get(r.in_frame_index) == identity), None)


def _pose_state():
    oe, manager = _current()
    if manager is None:
        return None
    return {"experiment": oe.experiment, "chunksize": int(oe.chunksize), "framerate": float(oe.framerate),
            "centroid": lambda frame_number, identity: _fly_centroid(oe, manager, frame_number, identity)}


_register(register_pose, get_state=_pose_state)
_register(register_sleap_labels, get_state=_pose_state)
_register(register_sleap_train)


def _ethoscope_rows():
    """(experiment, metadata rows) for the Ethoscope tab: ethoscope_metadata of the database,
    else the metadata sheet rows (not analyzed); light_cycle merged as in the Overview."""
    oe, manager = _current()
    if oe is None:
        return None
    experiment = oe.experiment
    if oe.store_info is not None:
        rows = [dict(r) for r in oe.store_info["flies"]]
    elif manager is not None:
        row = manager.tables["METADATA"].query.filter_by(field="ethoscope_metadata").first()
        if row is None or not row.value:
            return experiment, []
        value = row.value
        rows = None
    else:
        return None
    if rows is None:
        df = pd.read_csv(io.StringIO(value), index_col=0, dtype=str, keep_default_na=False)
        rows = df.to_dict("records")
    for r, extra in zip(rows, _extra_metadata(rows)):
        r["light_cycle"] = extra["light_cycle"]
    return experiment, rows


register_ethoscope(app, get_rows=_ethoscope_rows)


def _frame_size(dbfile):
    import sqlite3
    with sqlite3.connect(f"file:{dbfile}?mode=ro", uri=True) as con:
        values = dict(con.execute("SELECT field, value FROM METADATA WHERE field IN ('frame_width', 'frame_height')").fetchall())
    return int(values.get("frame_width", 1000)), int(values.get("frame_height", 1000))


def _annotate_contours(oe, frame_number):
    """Contours the Annotate tab's proposals are made from: those of the pre-download when its chunk is built
    (annotate_pack.py: segmented with the same config, no frame read), else segmented now"""
    if oe.bundle is None:
        found = cached_contours(oe.experiment, frame_number, int(oe.chunksize))
        if found is not None:
            return found
    return _default_contours(oe, frame_number)[0]


def _annotate_state():
    """The Annotate tab's state of the requesting view's experiment (its callables bound to that experiment: a job
    using them later reads the same recording whatever the views load meanwhile)"""
    oe, manager = _current()
    if manager is None:
        return None
    return {"experiment": oe.experiment, "basedir": os.path.join(os.environ["FLYHOSTEL_VIDEOS"], oe.experiment),
            "dbfile": manager.dbfile, "chunksize": int(oe.chunksize), "n_animals": int(oe.n_animals),
            "contours": lambda frame_number: _annotate_contours(oe, frame_number),
            "size": lambda: _frame_size(manager.dbfile), "config": oe.config}


register_box_annotations(app, get_state=_annotate_state)
register_annotate_pack(app, get_state=_annotate_state)
register_label_check(app, get_state=_annotate_state)
register_stale_boxes(app, get_state=_annotate_state)
def _conflict_state():
    state = _annotate_state()
    return None if state is None else {**state, "framerate": float(_current()[0].framerate)}


register_conflict_video(app, get_state=_conflict_state)
register_review_sets(app)
register_lasting_swaps(app, get_state=_annotate_state)
register_gdrive_exchange(app, get_loaded=lambda: _selected(), get_commit=lambda: GIT_VERSION)
# after every module registering a kind of GPU job (data_collector, sleap_train)
register_gpu_queue(app)

# Clean up previous frames
if os.path.exists(FRAMES_DIR):
    shutil.rmtree(FRAMES_DIR)

def _number_of_animals(experiment, flies=None):
    """Animals tracked: the NX of the name, except in an arena (its idtrackerai conf or
    database; else its rows in the metadata sheets, `flies`)."""
    try:
        return int(get_number_of_animals(to_flat(experiment)))
    except Exception as error:
        logger.warning("Could not count the animals of %s: %s", experiment, error)
        if flies:
            return len(flies)
        return int(re.search(r"(\d+)X", experiment).group(1))


def _db_stamp(experiment):
    """What makes an open experiment outdated: its database's mtime and size (None without database)"""
    try:
        st = os.stat(generate_database_filename(experiment))
        return st.st_mtime_ns, st.st_size
    except OSError:
        return None


def _open_experiment(experiment):
    """Open `experiment` (slash form): an OpenExperiment shared by the views showing it (views.py). Without database,
    only its recording (and the blobs_collections idtrackerai has written) can be shown."""
    basedir = os.path.join(os.environ["FLYHOSTEL_VIDEOS"], experiment)
    stamp = _db_stamp(experiment)
    make_manager = None
    managers = {}
    use_val_default = False
    if has_database(experiment):
        dbfile = generate_database_filename(experiment)
        use_val_default = bool(default_use_val(experiment))

        def make_manager(use_val):
            manager = DatabaseManager(dbfile, experiment, with_fragments=WITH_FRAGMENTS, use_val=use_val)
            logger.info("%s: validated tracking %s", experiment, manager.use_val)
            return manager

        manager = managers[use_val_default] = make_manager(use_val_default)
        _, cap, experiment_metadata, config = load_experiment(experiment, first_chunk, manager)
        if experiment_metadata is None:
            raise RuntimeError(f"Failed to load experiment metadata for {experiment}")
        store_info = None
        blobs = has_blobs_collections(basedir)
    else:
        chunks = session_chunks(basedir)
        flies = sheet_flies(os.environ["FLYHOSTEL_VIDEOS"], experiment)
        reference_hour = next((f["reference_hour"] for f in flies if f.get("reference_hour")), None)
        if reference_hour is None:
            logger.warning("No reference_hour for %s in the metadata sheets: no ZT", experiment)
        # Start where idtrackerai started
        chunk = first_chunk if first_chunk in chunks or not chunks else chunks[0]
        cap, experiment_metadata, config, store_info = load_experiment_without_database(experiment, chunk, reference_hour)
        store_info["flies"] = flies
        blobs = bool(chunks)
    offset, chunksize, framerate = experiment_metadata
    environment = IncubatorEnvironment()
    environment.open(basedir)
    oe = OpenExperiment(
        experiment, make_manager=make_manager, stamp=stamp, cap=cap, offset=offset, chunksize=chunksize,
        framerate=framerate, config=config, store_info=store_info, bundle=bundle_info(basedir), has_blobs=blobs,
        n_animals=_number_of_animals(experiment, store_info["flies"] if store_info else None),
        environment=environment, default_use_val=use_val_default,
    )
    oe.managers.update(managers)
    oe.on_close = lambda: _close_experiment(oe)
    return oe


def _close_experiment(oe):
    """An experiment the registry closed: its frames and contours out of the caches, its recording released (the
    video decoder holds ~1 GB for a 12X; garbage collection alone did not give it back). A request or job still holding
    it reads its frames from the experiment opened again (_read_frame)."""
    _forget_experiment(oe.serial)
    got = oe.reader.acquire(timeout=60)       # not in the middle of a read
    try:
        cap, oe.cap = oe.cap, None
        for close in (getattr(getattr(cap, "_cap", None), "close", None), getattr(cap, "release", None)):
            if close is not None:
                try:
                    close()
                except Exception as error:      # noqa: BLE001
                    logger.warning("Releasing the recording of %s: %s", oe.experiment, error)
    finally:
        if got:
            oe.reader.release()
    _trim_memory()


def _trim_memory():
    """glibc keeps freed memory in its arenas (one per thread that allocated): given back to the system here"""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):       # not glibc (Windows, macOS)
        pass


# view id -> experiment; experiment -> OpenExperiment (at most views.MAX_OPEN open at once)
registry = Registry(_open_experiment, stamp=_db_stamp)
_last_sweep = time.time()
VIEW_COOKIE = "validator_view_{}".format(os.environ.get("BACKEND_PORT", 5000))


def _hinted_experiment():
    """The experiment a tab says it showed (views.EXPERIMENT_HEADER), when it is one; asked only for a view id the
    server does not know"""
    hint = request.headers.get(views_mod.EXPERIMENT_HEADER)
    if not hint:
        return None
    try:
        experiment = to_relpath(hint)
    except Exception:
        return None
    return experiment if os.path.exists(os.path.join(os.environ["FLYHOSTEL_VIDEOS"], experiment, "metadata.yaml")) else None


@app.before_request
def _bind_view():
    """The view of this request (views.Registry.resolve), also for the jobs it starts (CURRENT_VIEW)"""
    view_id = request.headers.get(views_mod.HEADER) or request.args.get(views_mod.PARAM)
    view = registry.resolve(view_id, request.cookies.get(VIEW_COOKIE), _hinted_experiment)
    g.view = view
    CURRENT_VIEW.set(view.id if view is not None else None)
    global _last_sweep
    if time.time() - _last_sweep > 60:        # experiments no view asked about for an hour closed (memory)
        _last_sweep = time.time()
        registry.sweep()


@app.teardown_request
def _end_sessions(error=None):
    # each open experiment's session of this thread (waitress reuses its threads: a session kept open would read an
    # old snapshot of a database written since)
    for oe in registry.open_experiments():
        oe.remove_sessions()


def _view():
    """The requesting view (in a job's thread: the view that started it), else the default view, else None"""
    if has_request_context() and "view" in g:
        return g.view
    view_id = CURRENT_VIEW.get()
    view = registry.get_view(view_id) if view_id else None
    return view if view is not None else registry.default_view()


def _selected():
    """Experiment (slash form) of the requesting view, or None"""
    view = _view()
    return view.experiment if view is not None else None


def _current():
    """(OpenExperiment, DatabaseManager) of the requesting view; (None, None) when it has no experiment, (oe, None)
    without database. Opens the experiment again when it was closed since (views.Registry)."""
    view = _view()
    if view is None or view.experiment is None:
        return None, None
    cached = g.get("current") if has_request_context() else None
    if cached is not None and cached[0].experiment == view.experiment and cached[2] == view.use_val:
        return cached[0], cached[1]
    try:
        oe, manager = registry.for_view(view)
    except Exception as error:     # deleted since, or not readable any more
        logger.error("Cannot open %s for view %s: %s", view.experiment, view.id, error)
        return None, None
    if has_request_context():
        g.current = (oe, manager, view.use_val)
    return oe, manager


def _experiment_info(oe=None):
    if oe is None:
        oe, _ = _current()
    experiment = oe.experiment if oe is not None else None
    basedir = None if experiment is None else os.path.join(os.environ["FLYHOSTEL_VIDEOS"], experiment)
    return {"experiment": experiment, "has_database": bool(oe is not None and oe.has_database),
            "has_blobs": bool(oe is not None and oe.has_blobs),
            # the folder, and where it really is (FlyHostel<N> links point to other drives)
            "basedir": basedir, "realpath": basedir and os.path.realpath(basedir),
            # a minimal bundle: only the scene frames, for the Annotate tab
            "bundle": bool(oe is not None and oe.bundle is not None)}


if STARTUP_EXPERIMENT is not None:
    registry.load("startup", STARTUP_EXPERIMENT)
# Contours of the last frames segmented by /api/preprocess
CONTOURS_CACHE_SIZE = 500
_contours_cache = OrderedDict()
_contours_lock = Lock()

# Bodypart indices to keep (figure this out from step 1)
BODYPARTS_TO_IGNORE = [12, 13, 14, 15, 16, 17]  # ← UPDATE THIS
BODYPARTS_TO_KEEP = [i for i in range(18) if i not in BODYPARTS_TO_IGNORE]

# Map bodypart index to name
BODYPART_NAMES = {
    0: "proboscis",
    1: "thorax",
    2: "abdomen",
    3: "fLL",
    4: "mLL",
    5: "rLL",
    6: "fRL",
    7: "mRL",
    8: "rRL",
    9: "head",
    10: 'lW',
    11: 'rW',
    
}

def get_pose_from_h5(fly_id_str, frame_number, experiment, chunksize):
    """
    Extract pose from H5 file, properly handling chunk offsets.
    
    CRITICAL: The experiment doesn't start at frame 0 of the H5 file.
    It starts at first_chunk * chunksize.
    
    Args:
        fly_id_str: e.g., "FlyHostel1_1X_2026-06-13_17-00-00__01"
        frame_number: frame number in the EXPERIMENT (0-indexed, where 0 is first_chunk*chunksize)
        experiment: experiment path
        chunksize: frames per chunk (from METADATA table)
        first_chunk: first chunk number of this experiment (from constants or METADATA)
    
    Returns:
        Dict {bodypart_name: [x, y]} (coords RELATIVE to centroid) or None
    
    Example:
        If first_chunk=5, chunksize=10000:
        - Experiment frame 0 = Video frame 50000 (chunk 5, position 0)
        - Experiment frame 15000 = Video frame 65000 (chunk 6, position 5000)
    """
    try:
        # Step 6: Open the H5 file and validate bounds
        h5_file = get_h5_file(fly_id_str, experiment)

        if h5_file is None:
            logger.debug(f"Could not open H5 file for {fly_id_str}")
            return None
        
        first_chunk=int(os.path.basename(h5_file["files"][0].decode()).split(".")[0])

        # Step 5: Calculate the index WITHIN this H5 file
        # Each chunk spans [chunk_id * chunksize, (chunk_id + 1) * chunksize)
        # So for a frame in chunk N, the index within that chunk is:
        h5_frame_index = frame_number - (first_chunk * chunksize)

        # tracks shape: (1, 2, 18, total_frames_in_chunk)
        # Validate the index
        if h5_frame_index >= h5_file['tracks'].shape[3]:
            logger.error(
                f"H5 frame index {h5_frame_index} out of bounds "
                f"(max: {h5_file['tracks'].shape[3]}) for {fly_id_str}"
            )
            return None
        
        # Step 7: Extract the coordinates for this frame
        xy_coords = h5_file['tracks'][0, :, :, h5_frame_index]  # shape: (2, 18)
        
        # Step 8: Build and return the pose dict
        pose_dict = {}
        for bp_idx in BODYPARTS_TO_KEEP:
            name = BODYPART_NAMES.get(bp_idx, f"bp_{bp_idx}")
            x = float(xy_coords[0, bp_idx])
            y = float(xy_coords[1, bp_idx])
            pose_dict[name] = [x, y]
        
        return pose_dict
    
    except Exception as e:
        logger.error(f"Error extracting pose for {fly_id_str} frame {frame_number}: {e}")
        logger.error(traceback.print_exc())
        return None
    

def _experiment_required():
    return jsonify({"error": "No experiment loaded. POST to /api/load first."}), 503

@app.route("/api/list", methods=["GET"])
def list():
    """experiments: with a database (index.txt, flat names); not_analyzed: experiments
    of the metadata sheets whose folder has no database (as in the Overview)."""
    try:
        result = list_experiments()
    except Exception as error:
        logger.error("Error listing experiments: %s", error)
        result = {"experiments": [to_flat(_selected())] if _selected() else []}
    try:
        records, _ = scan_not_analyzed(os.environ["FLYHOSTEL_VIDEOS"], set())
        result["not_analyzed"] = sorted(to_flat(r["experiment"]) for r in records)
    except Exception as error:
        logger.error("Error listing not-analyzed experiments: %s", error)
        result["not_analyzed"] = []
    return jsonify(result)

@app.route("/api/load", methods=["POST"])
def load():
    """{"experiment"}: the requesting view (views.py) shows that experiment from now on, opened unless another view has
    it open already (opened again when its database changed since); other views keep theirs."""
    data = request.get_json()
    if not data or "experiment" not in data:
        return jsonify({"error": "experiment field required"}), 400

    try:
        new_experiment = to_relpath(data["experiment"])
    except Exception:
        return jsonify({"error": f"Not an experiment: {data['experiment']}"}), 400

    if not os.path.exists(os.path.join(os.environ["FLYHOSTEL_VIDEOS"], new_experiment, "metadata.yaml")):
        return jsonify({"error": f"Experiment not found: {new_experiment}"}), 404

    view = g.get("view")
    view_id = view.id if view is not None else views_mod.new_id()
    try:
        view, oe = registry.load(view_id, new_experiment)
    except Exception as error:
        traceback.print_exc()
        logger.error("Error loading experiment %s: %s", new_experiment, error)
        return jsonify({"error": str(error)}), 500
    g.view = view
    g.pop("current", None)
    CURRENT_VIEW.set(view.id)
    # what a reload is for: cached sleep bouts of this experiment read again
    flat = to_flat(new_experiment)
    for key in [k for k in _sleep_cache if isinstance(k, tuple) and k and k[0] == flat]:
        _sleep_cache.pop(key, None)
    logger.info("View %s: experiment %s", view.id, new_experiment)

    first_frame = (oe.store_info["chunk"] if oe.store_info else first_chunk) * oe.chunksize
    if oe.bundle is not None:
        first_frame = oe.bundle["first_frame"]
    manager = oe.manager(view.use_val)
    response = jsonify({"message": "success", "first_frame": first_frame, "view": view.id,
                        "use_val": bool(manager is not None and manager.use_val), **_experiment_info(oe)})
    # a new tab of this browser starts with what it loaded last
    response.set_cookie(VIEW_COOKIE, view.id, max_age=30 * 86400, samesite="Lax", httponly=True)
    return response


@app.route("/api/views", methods=["GET"])
def list_views():
    """Views the server knows (one per browser tab), the open experiments and the requesting view"""
    view = _view()
    return jsonify({
        "view": view.id if view is not None else None,
        "default": registry.default,
        "views": registry.views(),
        "open": [{"experiment": oe.experiment, "used": oe.used, "use_val": sorted(oe.managers)}
                 for oe in registry.open_experiments()],
        "max_open": registry.max_open,
    })


def row2dict(row):
    d = {}
    for column in row.__table__.columns:
        d[column.name] = getattr(row, column.name)
    return d


def _recording_range(oe):
    """First and last frame in imgstore's index: the whole recording, tracked or not."""
    try:
        return int(oe.cap._cap.frame_min), int(oe.cap._cap.frame_max)
    except (AttributeError, TypeError, ValueError) as error:
        logger.warning("Cannot read the frame range of the recording: %s", error)
        return None, None


@app.route('/api/frame_range', methods=['GET'])
def get_frame_range():
    """min_frame, max_frame: tracked frames (the recording's without database, null when
    nothing is tracked). recording_min, recording_max: frames that can be shown."""
    oe, manager = _current()
    if oe is None or oe.cap is None:
        return _experiment_required()
    recording_min, recording_max = _recording_range(oe)
    min_frame, max_frame = recording_min, recording_max
    if manager is not None:
        tables = manager.tables
        try:
            # tables["IDENTITY"] is already IDENTITY_VAL or IDENTITY,
            # depending on db_manager.use_val — so this respects app.py's choice.
            # Two queries: sqlite reads MIN or MAX alone from the end of the frame_number index,
            # both in one query scan all of it (49M rows on FlyHostel1_16X: 29 s from the HDD)
            column = tables["IDENTITY"].frame_number
            min_frame = manager.session.query(func.min(column)).scalar()
            max_frame = manager.session.query(func.max(column)).scalar()
        except Exception as error:
            logger.error("Error computing frame range: %s", error)
            min_frame, max_frame = None, None
    return jsonify({"min_frame": min_frame, "max_frame": max_frame, "chunksize": int(oe.chunksize),
                    "recording_min": recording_min, "recording_max": recording_max})

@app.route("/api/framerate", methods=['GET'])
def get_framerate():
    oe, manager = _current()
    if oe is not None and oe.store_info is not None:
        return str(oe.framerate)
    if manager is None:
        return _experiment_required()
    tables = manager.tables
    framerate=tables["METADATA"].query.filter_by(field="framerate").first().value
    return framerate


def _git_version():
    """Commit of the root repository this server runs from, read once at start-up
    (later checkouts do not change the code already running)."""
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    def git(*args):
        return subprocess.run(
            ["git", "-C", root, *args], capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip()
    try:
        return {
            "commit": git("rev-parse", "--short", "HEAD"),
            "date": git("log", "-1", "--format=%cs"),
            "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        }
    except Exception as error:
        # An install without .git (the Docker image) gives it as VALIDATOR_COMMIT / _DATE
        if os.environ.get("VALIDATOR_COMMIT"):
            return {"commit": os.environ["VALIDATOR_COMMIT"],
                    "date": os.environ.get("VALIDATOR_COMMIT_DATE") or None, "dirty": False}
        logging.warning("Could not read the git commit of %s: %s", root, error)
        return {"commit": None, "date": None, "dirty": False}


GIT_VERSION = _git_version()


@app.route("/api/features", methods=['GET'])
def get_features():
    """What this install has (compat.py): flyhostel / idtrackerai / imgstore, and the modules left out"""
    return jsonify(install_features())


def _package_version():
    """Version of the running server: setup.py's in a git checkout (an editable install's metadata can lag
    behind), else the installed package's."""
    install = detect_install()
    return (source_version(install["root"]) if install["kind"] == "git" else None) or installed_version()


PACKAGE_VERSION = _package_version()


@app.route("/api/version", methods=['GET'])
def get_version():
    return jsonify(dict(GIT_VERSION, version=PACKAGE_VERSION))


# "Check for updates" (How to use tab): /api/health, /api/update/*
register_updater(app, get_commit=lambda: GIT_VERSION, get_version=lambda: PACKAGE_VERSION)
# tutorial videos of the How to use tab: /api/tutorials*
register_tutorials(app)


def _extra_metadata(rows):
    """gbx (GBX column, "0" when missing or empty), light_cycle (also from the columns older
    sheets wrote it in, as the Overview: merge_light_cycle) and age (age_min) of each row."""
    flies = [{c: _clean(row.get(c)) for c in LIGHT_CYCLE_COLUMNS} for row in rows]
    merge_light_cycle(flies)
    return [{"gbx": _clean(row.get("GBX")) or "0", "light_cycle": fly.get("light_cycle") or "",
             "age": _clean(row.get("age_min")) or ""} for row, fly in zip(rows, flies)]


@app.route("/api/animal_metadata", methods=['GET'])
def get_animal_metadata():
    """Per identity: sex, genotype, gbx, light_cycle, age (see _extra_metadata)."""
    oe, manager = _current()
    if oe is not None and oe.store_info is not None:
        # Not analyzed: the metadata sheet rows
        result = {}
        flies = oe.store_info["flies"]
        extra = _extra_metadata(flies)
        for i, fly in enumerate(flies):
            identity = fly.get("identity") if len(flies) > 1 else None
            try:
                key = str(int(float(identity))) if identity is not None else str(i if len(flies) == 1 else i + 1)
            except ValueError:
                key = str(i + 1)
            result[key] = {**{k: fly[k] for k in ("sex", "genotype") if k in fly}, **extra[i]}
        return jsonify(result)
    if manager is None:
        return _experiment_required()
    tables = manager.tables
    try:
        row = tables["METADATA"].query.filter_by(field="ethoscope_metadata").first()
        if row is None:
            return jsonify({})
        df = pd.read_csv(io.StringIO(row.value), index_col=0)

        experiment = to_flat(oe.experiment)
        try:
            identities = get_identities(experiment)
        except Exception:
            identities = list(range(1, len(df) + 1))

        def safe(v):
            try:
                return '' if pd.isna(v) else str(v)
            except (TypeError, ValueError):
                return str(v) if v is not None else ''

        # Match rows to flies on the `identity` column: the rows are not necessarily
        # in identity order. Without that column (or with a single animal, whose
        # identity is 0 here but usually 1 in the metadata), fall back to row order.
        by_identity = {}
        if 'identity' in df.columns and len(identities) > 1:
            for _, r in df.iterrows():
                try:
                    by_identity[int(r['identity'])] = r
                except (TypeError, ValueError):
                    pass
            if len(by_identity) != len(df):
                logger.warning("ethoscope_metadata of %s: identity column missing or duplicated, "
                               "matching flies by row order", experiment)
                by_identity = {}

        matched = []
        for i, identity in enumerate(identities):
            if by_identity:
                r = by_identity.get(int(identity))
            else:
                r = df.iloc[i] if i < len(df) else None
            if r is not None:
                matched.append((identity, r))
        extra = _extra_metadata([r for _, r in matched])

        result = {}
        for (identity, r), more in zip(matched, extra):
            entry = dict(more)
            if 'sex' in df.columns:
                entry['sex'] = safe(r.get('sex'))
            if 'genotype' in df.columns:
                entry['genotype'] = safe(r.get('genotype'))
            result[str(identity)] = entry
        return jsonify(result)
    except Exception as e:
        logger.error("Error fetching animal metadata: %s", e)
        return jsonify({})


@app.route('/api/sleep/<direction>/<int:identity>/<int:frame_number>', methods=['GET'])
def navigate_sleep(direction, identity, frame_number):
    """Return the start of the next / previous sleep bout of `identity`.

    direction: "prev" | "next". An ongoing bout is skipped in both directions:
    next goes to the bout after it, prev to the bout before it.
    Returns {"frame_number": N} or {"frame_number": null} when none found.
    """
    oe, manager = _current()
    if manager is None:
        return _experiment_required()
    if direction not in ('prev', 'next'):
        return jsonify({"error": "direction must be prev or next"}), 400

    if find_sleep_bout is None:
        return jsonify({"error": "sleep bouts need flyhostel, which is not installed"}), 503
    experiment = to_flat(oe.experiment)
    bout = find_sleep_bout(sleep_bouts(experiment, identity, oe.framerate), frame_number, direction)
    return jsonify({"frame_number": int(bout[0]) if bout else None})


# Decoded frames kept for the requests that follow: the Annotate tab reads each frame twice (its JPEG, then its
# boxes, which segment it again) in two look-ahead loops at different positions, and imgstore reads forward only
# when asked for the frame right after the last one (any other is a seek, a reopen in another chunk: ~1 s on a
# busy machine). So the reader also goes forward up to READ_FORWARD_MAX frames instead of seeking, keeping them.
FRAME_CACHE_BYTES = 600 * 2**20
READ_FORWARD_MAX = 60
# shared by every open experiment (views.py), one budget
_frame_cache = OrderedDict()   # (OpenExperiment.serial, frame_number) -> (image, actual frame number)
_frame_cache_bytes = 0
_frame_cache_lock = Lock()


def _keep_frame(key, value):
    global _frame_cache_bytes
    with _frame_cache_lock:
        if key in _frame_cache:
            _frame_cache.move_to_end(key)
            return
        _frame_cache[key] = value
        _frame_cache_bytes += value[0].nbytes
        while _frame_cache_bytes > FRAME_CACHE_BYTES and len(_frame_cache) > 1:
            _, (old, _) = _frame_cache.popitem(last=False)
            _frame_cache_bytes -= old.nbytes


def _cached_frame(key):
    with _frame_cache_lock:
        hit = _frame_cache.get(key)
        if hit is not None:
            _frame_cache.move_to_end(key)
        return hit


def _forget_experiment(serial):
    """Frames and contours of a closed experiment out of the caches"""
    global _frame_cache_bytes
    with _frame_cache_lock:
        for key in [k for k in _frame_cache if k[0] == serial]:
            _frame_cache_bytes -= _frame_cache.pop(key)[0].nbytes
    with _contours_lock:
        for key in [k for k in _contours_cache if k[0] == serial]:
            del _contours_cache[key]


def _read_frame(oe, frame_number):
    """(image or None, actual frame number) of an open experiment. Only its reader needs its lock (one per experiment:
    views on other experiments read at the same time): requests overlap (the client prefetches), so images stay in local
    variables (cached ones are never written to)."""
    if oe.closed or oe.cap is None:     # closed since (views.Registry): the experiment as open now
        oe = registry.opened(oe.experiment)
    key = (oe.serial, frame_number)
    hit = _cached_frame(key)
    if hit is not None:
        return hit
    with oe.reader:
        hit = _cached_frame(key)
        if hit is not None:
            return hit
        if oe.cap is None:      # closed while waiting
            return _read_frame(oe, frame_number)
        try:
            start = frame_number
            if oe.reader_at is not None and 1 < frame_number - oe.reader_at <= READ_FORWARD_MAX:
                start = oe.reader_at + 1
            for fn in range(start, frame_number + 1):
                image, (actual, _) = oe.cap.get_image(fn)
                oe.reader_at = fn
                if image is not None:
                    _keep_frame((oe.serial, fn), (image, actual))
            return image, actual
        except (ValueError, AssertionError) as error:
            oe.reader_at = None
            app.logger.error(f"Can't fetch frame {frame_number} of {oe.experiment}: {error}")
            return None, frame_number


@app.route('/api/frame/<int:frame_number>', methods=['GET'])
def get_frame(frame_number):
    """JPEG of `frame_number` (a blank image if it cannot be read); ?w=<px> scales it to that width (thumbnails of
    the Annotate tab's review of easy scenes)."""
    oe, _ = _current()
    if oe is None or oe.cap is None:
        return jsonify({'error': 'Cap could not be loaded'}), 404

    image, frame_number = _read_frame(oe, frame_number)
    if image is None:
        last = oe.last_frame
        image = np.ones((1000, 1000), np.uint8) * 255 if last is None else np.ones_like(last, np.uint8) * 255
    else:
        oe.last_frame = image

    width = request.args.get("w", type=int)
    if width and 16 <= width < image.shape[1]:
        image = cv2.resize(image, (width, max(1, round(image.shape[0] * width / image.shape[1]))),
                           interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 70 if width else 50])
    if not ok:
        return jsonify({'error': f'Could not encode frame {frame_number}'}), 500
    response = send_file(io.BytesIO(jpeg.tobytes()), mimetype="image/jpeg")
    response.headers["X-Frame-Number"] = str(frame_number)
    return response


def _roi_sources(oe):
    return roi_sources.list_sources(
        os.path.join(os.environ["FLYHOSTEL_VIDEOS"], oe.experiment), oe.experiment,
        oe.config if oe.has_database else None,
    )


@app.route('/api/rois', methods=['GET'])
def get_rois():
    """ROIs and segmentation settings of the loaded experiment: its database's idtrackerai
    config, <date>.toml, landmarks.toml and <date>.conf (those present), read-only."""
    oe, _ = _current()
    if oe is None:
        return _experiment_required()
    return jsonify({"experiment": oe.experiment,
                    "sources": [roi_sources.public(s) for s in _roi_sources(oe)]})


@app.route('/api/preprocess/<int:frame_number>', methods=['GET'])
def get_preprocess(frame_number):
    """Contours of `frame_number`, from idtrackerai's segmentation (computed on demand, cached).
    Segmentation takes ~40% of a frame's cost, so /api/frame does not do it.
    ?source=<id of /api/rois> segments with that source's settings (contours and areas)."""
    oe, _ = _current()
    if oe is None or oe.cap is None:
        return jsonify({'error': 'Cap could not be loaded'}), 404
    source_id = request.args.get("source")
    source = None
    if source_id:
        source = next((s for s in _roi_sources(oe) if s["id"] == source_id), None)
        if source is None or "error" in source:
            return jsonify({"contours": [], "error": (source or {}).get("error", f"No source {source_id}")}), 404
    try:
        contours, areas = _default_contours(oe, frame_number, source_id, source, session.get("idtrackerai_config", oe.config))
    except LookupError as error:
        return jsonify({"contours": [], "error": str(error)}), 404
    return jsonify({"contours": contours, "areas": areas, "source": source_id})


def _default_contours(oe, frame_number, source_id=None, source=None, config=None):
    """(contours, areas) of a frame of an open experiment, segmented with its idtrackerai config (or `source`'s),
    cached. LookupError when the frame cannot be read."""
    # an edited file invalidates its contours
    key = (oe.serial, (source_id, source.get("mtime")) if source else None, frame_number)
    with _contours_lock:
        cached = _contours_cache.get(key)
    if cached is None and oe.bundle is not None and source is None:
        # segmented from the original frames when the bundle was made
        cached = bundle_contours(os.path.join(os.environ["FLYHOSTEL_VIDEOS"], oe.experiment), frame_number), None
    if cached is None:
        image, _ = _read_frame(oe, frame_number)
        if image is None:
            raise LookupError(f"Frame {frame_number} cannot be read")
        try:
            if source is None:
                cached = process_frame(image, config or oe.config), None
            else:
                cached = roi_sources.segment(image, source)
        except Exception as error:
            logger.error(error)
            cached = [], None
        with _contours_lock:
            _contours_cache[key] = cached
            while len(_contours_cache) > CONTOURS_CACHE_SIZE:
                _contours_cache.popitem(last=False)
    return cached


def get_pose(db_manager, frame_number):
    identities=get_identities(to_flat(db_manager.experiment))
    pose={}
    for identity in identities:
        pose[str(identity)]=db_manager.get_pose_for_animal(identity, frame_number)
    return pose

def project_to_absolute(pose, centroids):
    centroids_coords={}
    for centroid in centroids:
        centroids_coords[str(centroid["identity"])]=(centroid["x"], centroid["y"])
    
    pose_abs={}
    for identity in centroids_coords:
        pose_={}
        if identity not in pose:
            continue
        for bodypart in pose[identity]:
            if any((coord is None for coord in pose[identity][bodypart])):
                pose_[bodypart]=(None, None)
            else:
                pose_[bodypart]=np.round(np.array(pose[identity][bodypart])-50 + centroids_coords[identity]).tolist()
        
        pose_abs[identity]=pose_
    return pose_abs


def _zt_fields(frame_time, offset):
    """t = seconds since ZT0 and its HH:MM:SS. frame_time is ms since the o'clock hour
    the recording started in; offset is the seconds between ZT0 and that hour."""
    if frame_time is None or offset is None:
        return {"t": None, "ZT": None}
    t = frame_time / 1000 + offset
    hours = str(int(t // 3600)).zfill(2)
    minutes = str(int((t % 3600) // 60)).zfill(2)
    seconds = str(int(t % 60)).zfill(2)
    return {"t": t, "ZT": f"{hours}:{minutes}:{seconds}"}


@app.route('/api/tracking/<int:frame_number>', methods=['GET'])
def get_tracking(frame_number):
    oe, manager = _current()
    if oe is None or oe.cap is None:
        return _experiment_required()

    number_of_animals = oe.n_animals
    logger.debug("Loading tracking data for %s", oe.experiment)
    tables = manager.tables if manager is not None else None

    # source=blobs: rows of idtrackerai's blobs_collection*.npy (e.g. of an ongoing run)
    # instead of ROI_0/IDENTITY
    source = request.args.get("source", "db")
    blobs_info = None

    out = []
    number_of_animals_found = 0
    try:
        chunksize = oe.chunksize

        # frame_time (ms since the marked time) lives in STORE_INDEX, keyed by frame_number;
        # without database, in imgstore's index.db
        if tables is None:
            frame_time = frame_time_from_index(oe.store_info["index_db"], frame_number)
        else:
            try:
                store_row = tables["STORE_INDEX"].query.filter_by(frame_number=frame_number).first()
            except Exception as error:
                app.logger.error(error)
                store_row = None
            frame_time = store_row.frame_time if store_row is not None else None
        zt_fields = {**_zt_fields(frame_time, oe.offset), **oe.environment.at(frame_time)}

        rows = []
        if source == "blobs":
            basedir = os.path.join(os.environ["FLYHOSTEL_VIDEOS"], oe.experiment)
            blob_rows, blobs_info = read_blobs(basedir, frame_number, chunksize)
            for row in blob_rows:
                out.append({"frame_number": frame_number, **zt_fields, **row, "chunksize": chunksize})
            number_of_animals_found = len(out)
        elif tables is not None:
            rows = tables["ROI_0"].query.filter_by(frame_number=frame_number).all()
            identity_table = tables["IDENTITY"].query.filter_by(frame_number=frame_number).all()

        for row in rows:
            identity = None
            local_identity = None
            hit = False
            for id_row in identity_table:
                if row.in_frame_index == id_row.in_frame_index:
                    identity = id_row.identity
                    local_identity = id_row.local_identity
                    hit = True
 
            if not hit:
                identity = None
 
            if row.modified is None:
                modified = 0
            else:
                modified = row.modified
            
            data = {
                "frame_number": frame_number,
                **zt_fields,
                "x": row.x,
                "y": row.y,
                "in_frame_index": row.in_frame_index,
                "fragment": getattr(row, "fragment", -1),
                "area": row.area,
                "identity": identity,
                "local_identity": local_identity,
                "modified": modified,
                "chunksize": chunksize,
            }
 
            number_of_animals_found += 1
            out.append(data)
        
        out = sorted(out, key=lambda x: x["identity"] if x["identity"] is not None else -1)
    except Exception as error:
        app.logger.error(error)
    
    if number_of_animals_found == 0:
        app.logger.warning("No animals found for frame %s", frame_number)
    else:
        app.logger.info("Number of animals found = %s", number_of_animals_found)
 
    # ===== NEW: FETCH POSE DATA FOR EACH ANIMAL FROM H5 FILES =====
    
    pose_absolute = {}
    include_pose = INCLUDE_POSE and request.args.get("pose", "1") != "0" and source != "blobs" and tables is not None
    
    if include_pose:
        try:
            # Get list of fly identities
            experiment=to_flat(oe.experiment)
            square_width=get_square_width(experiment)
            square_height=get_square_height(experiment)


            identities = get_identities(experiment)
            identity_to_fly_id = {i: fly_id for i, fly_id in enumerate(identities)}
           
            for animal in out:
                if animal['identity'] is not None and animal['identity'] in identity_to_fly_id.values():
                    try:
                        fly_id_str=str(animal['identity']).zfill(2)
                        pose_relative = get_pose_from_h5(
                            fly_id_str,
                            frame_number,
                            experiment,
                            chunksize
                        )
                        
                        if pose_relative:
                            # Convert from relative (centroid-relative) to absolute coordinates
                            pose_absolute_animal = {}
                            # Pose is relative to top-left of 200x200 square centered at centroid
                            # Top-left corner is at (centroid_x - 100, centroid_y - 100)
                            square_top_left_x = animal['x'] - square_width//2
                            square_top_left_y = animal['y'] - square_height//2
                            
                            for bodypart_name, (rel_x, rel_y) in pose_relative.items():
                                if rel_x is not None and rel_y is not None:
                                    # The H5 coordinates are relative to centroid
                                    abs_x = round(square_top_left_x  + rel_x, 2)
                                    abs_y = round(square_top_left_y  + rel_y, 2)
                                    pose_absolute_animal[bodypart_name] = [None if np.isnan(abs_x) else abs_x, None if np.isnan(abs_y) else abs_y]
                                else:
                                    pose_absolute_animal[bodypart_name] = [None, None]
                            
                            pose_absolute[str(animal['identity'])] = pose_absolute_animal
                    except Exception as e:
                        logger.error(f"Failed to load pose for identity {animal['identity']}: {e}")
                        logger.error(traceback.print_exc())
        except Exception as e:
            logger.error(f"Error in pose processing: {e}")


     
    data = {
        "tracking_data": out,
        "number_of_animals": number_of_animals,
        "pose": pose_absolute
    }
    if blobs_info is not None:
        data["blobs"] = blobs_info

    response=jsonify(data)
    response.headers['Content-Type'] = 'application/json; charset=utf-8'
    return response


@app.route('/api/interactions/identities', methods=['GET'])
def interaction_identities():
    """Flies with interactions in the loaded experiment: {"available": the interactions index exists, "path": of it,
    "identities": [identity, ...]}"""
    oe, manager = _current()
    if manager is None:
        return _experiment_required()
    experiment = to_flat(oe.experiment)
    try:
        frames = load_interactions(experiment)
        path = interactions_path(experiment)
    except Exception as error:
        logger.warning("Cannot read the interactions of %s: %s", experiment, error)
        return jsonify({"available": False, "path": None, "identities": []})
    return jsonify({"available": os.path.exists(path), "path": path, "identities": sorted(frames)})


@app.route('/api/interaction/<direction>/<int:identity>/<int:frame_number>', methods=['GET'])
def navigate_interaction(direction, identity, frame_number):
    """Return the first frame of the next / previous interaction of `identity` (with any fly), after / before frame_number.

    direction: "prev" | "next". Returns {"frame_number": N} or {"frame_number": null} when none found.
    """
    oe, manager = _current()
    if manager is None:
        return _experiment_required()
    if direction not in ('prev', 'next'):
        return jsonify({"error": "direction must be prev or next"}), 400
    if load_interactions is None:
        return jsonify({"error": "interactions need flyhostel, which is not installed"}), 503
    experiment = to_flat(oe.experiment)
    frames = load_interactions(experiment).get(identity)
    return jsonify({"frame_number": find_interaction(frames, frame_number, direction)})


@app.route('/api/prev_error/<int:frame_number>', methods=['GET'])
def get_prev_error(frame_number):
    manager = _current()[1]
    if manager is None:
        return _experiment_required()
    return get_error(manager, frame_number, "previous")


@app.route('/api/next_error/<int:frame_number>', methods=['GET'])
def get_next_error(frame_number):
    manager = _current()[1]
    if manager is None:
        return _experiment_required()
    return get_error(manager, frame_number, "next")


@app.route('/api/prev_ok/<int:frame_number>', methods=['GET'])
def get_prev_ok(frame_number):
    manager = _current()[1]
    if manager is None:
        return _experiment_required()
    return get_ok(manager, frame_number, "previous")


@app.route('/api/next_ok/<int:frame_number>', methods=['GET'])
def get_next_ok(frame_number):
    manager = _current()[1]
    if manager is None:
        return _experiment_required()
    return get_ok(manager, frame_number, "next")

@app.route('/api/prev_ai/<int:frame_number>', methods=['GET'])
def get_prev_ai(frame_number):
    manager = _current()[1]
    if manager is None:
        return _experiment_required()
    return get_ai(manager, frame_number, "previous")


@app.route('/api/next_ai/<int:frame_number>', methods=['GET'])
def get_next_ai(frame_number):
    manager = _current()[1]
    if manager is None:
        return _experiment_required()
    return get_ai(manager, frame_number, "next")

@app.route('/api/pe/flies', methods=['GET'])
def get_flies():
    if _selected() is None:
        return jsonify([])
    else:
        experiment=to_flat(_selected())
        logger.warning(experiment)
        identities=get_identities(experiment)
        flies = [
            f"{experiment}__{str(identity).zfill(2)}"
            for identity in identities
        ]
        return jsonify(flies)

@app.route('/api/shutdown', methods=['POST'])
def shutdown():
    Timer(0.5, lambda: os._exit(0)).start()
    return jsonify({"message": "Shutting down gracefully..."})


@app.route("/", defaults={"path": ""})
@app.route("/<path:path>")
def serve_frontend(path):
    if path.startswith("api/"):
        return jsonify({"error": "unknown endpoint"}), 404

    candidate = os.path.join(FRONTEND_DIR, path)
    if path and os.path.isfile(candidate):
        # Hashed filenames — safe to cache hard.
        return send_from_directory(FRONTEND_DIR, path, max_age=31536000)

    # index.html must never be cached, or a rebuilt bundle won't be picked up.
    return send_from_directory(FRONTEND_DIR, "index.html", max_age=0)

@app.route("/api/use_val", methods=["GET"])
def get_use_val():
    manager = _current()[1]
    return jsonify({
        "use_val": bool(manager.use_val) if manager is not None else bool(USE_VAL)
    })

@app.route("/api/current_experiment", methods=["GET"])
def current_experiment():
    """The requesting view's experiment (views.py; without a view id: the browser's last, else the server's last)"""
    view = _view()
    return jsonify({**_experiment_info(), "view": view.id if view is not None else None})


@app.route("/api/use_val", methods=["POST"])
def set_use_val():
    """Switch the requesting view's tracking source; the next /api/load starts
    again from default_use_val()."""
    data = request.get_json() or {}
    use_val = bool(data.get("use_val"))

    view = _view()
    oe, manager = _current()
    if oe is None:
        return jsonify({"error": "no experiment loaded"}), 400
    if manager is None:
        return jsonify({"error": f"{oe.experiment} has no database"}), 400

    registry.set_use_val(view.id, use_val)
    g.pop("current", None)
    manager = oe.manager(use_val)
    logger.info("View %s, %s: validated tracking %s", view.id, oe.experiment, manager.use_val)
    return jsonify({"use_val": bool(manager.use_val)})

def shutdown_server():
    logger.debug("Gracefully shutting down...")
    close_h5_files()
    for oe in registry.open_experiments():
        oe.close()
    logger.debug("DB connection closed. Bye!")
 


def get_first_non_zero_frame(manager, frame_number: int, direction=True):
    sql_session = manager.session
    tables = manager.tables

    if direction == "next":
        filter_condition = tables["IDENTITY"].frame_number > frame_number
    elif direction == "previous":
        filter_condition = tables["IDENTITY"].frame_number < frame_number
    else:
        raise Exception(f"direction must be either next or previous. direction={direction}")

    subquery = (
        sql_session.query(
            tables["IDENTITY"].frame_number,
            func.min(tables["IDENTITY"].identity).label("min_identity")
        )
        .filter(filter_condition)
        .group_by(tables["IDENTITY"].frame_number)
        .subquery()
    )

    if direction=="previous":
        result = (
            sql_session.query(subquery)
            .filter(subquery.c.min_identity != 0)
            .order_by(-subquery.c.frame_number)
            .first()
        )
    
    elif direction=="next":
        result = (
            sql_session.query(subquery)
            .filter(subquery.c.min_identity != 0)
            .order_by(subquery.c.frame_number)
            .first()
        )

    return result.frame_number if result else None

def get_ok(manager, frame_number, direction):
    frame_number= get_first_non_zero_frame(manager, frame_number, direction)
    logger.debug("get_ok %s", frame_number)
    return jsonify({"frame_number": frame_number})


def get_error(manager, frame_number, direction):
    tables = manager.tables

    if direction=="next":
        query=tables["IDENTITY"].query.filter(tables["IDENTITY"].frame_number>frame_number, tables["IDENTITY"].identity==0)
        hit=query.first()
    elif direction=="previous":
        query=tables["IDENTITY"].query.filter(tables["IDENTITY"].frame_number<frame_number, tables["IDENTITY"].identity==0)
        hit=query.order_by(-tables["IDENTITY"].id).first()
    else:
        raise Exception(f"direction must be either next or previous. direction={direction}")

    if hit:
        frame_number=hit.frame_number
    else:
        frame_number=None

    return jsonify({"frame_number": frame_number})


def get_ai(manager, frame_number, direction):
    tables = manager.tables

    if direction=="next":
        query=tables["AI"].query.filter(tables["AI"].frame_number>frame_number)
        hit=query.order_by(tables["AI"].frame_number).first()
    elif direction=="previous":
        query=tables["AI"].query.filter(tables["AI"].frame_number<frame_number)
        hit=query.order_by(-tables["AI"].frame_number).first()
    else:
        raise Exception(f"direction must be either next or previous. direction={direction}")

    if hit:
        frame_number=hit.frame_number
        ai=hit.ai
    else:
        frame_number=None
        ai=None

    return jsonify({"frame_number": frame_number, "ai": ai})


def get_parser():

    ap=argparse.ArgumentParser()
    ap.add_argument("--port", default=5000, type=int)
    ap.add_argument("--host",default="0.0.0.0")
    return ap

if __name__ == "__main__":

    ap=get_parser()
    args=ap.parse_args()
    app.run(port=args.port, host=args.host, debug=True)  # or set debug=False for production