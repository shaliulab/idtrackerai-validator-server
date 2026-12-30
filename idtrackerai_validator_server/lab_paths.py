"""Every lab-specific path, host and tool location the validator uses, in one place.

    from idtrackerai_validator_server import lab_paths
    lab_paths.SLEAP_LABELS_DIR

Each entry is read once, when this module is first imported: the environment variable named next
to it, else the default shown (the lab server's layout). To run the validator elsewhere, set the
variables; do not edit the defaults. `~` is the user's home folder (os.path.expanduser: %USERPROFILE%
on Windows, never $HOME). Where the existing code expanded `~` in the variable's value too, the entry
uses `_user_env` (else `_env`): kept exactly as before.

Not here: $FLYHOSTEL_VIDEOS (required, read where it is used: `os.environ["FLYHOSTEL_VIDEOS"]`), paths
inside an experiment folder (`<basedir>/flyhostel/validation/...`: the pipeline's layout, not the lab's),
and the system's temporary folder (tempfile: $TMPDIR / %TEMP%; the validator makes its temporary
files and folders there with prefixes `pe_record_`, `pe_composition_`, `fh_viewer_metadata_`, and
the Drive exchange's in $EXCHANGE_CACHE).
"""
import os
import shutil
import tempfile

from idtrackerai_validator_server.oscompat import find_tool


def _env(name, default):
    """$name, else default (as given: a `~` in $name is not expanded)."""
    return os.environ.get(name, default)


def _user_env(name, default):
    """$name, else default, with `~` expanded in either."""
    return os.path.expanduser(os.environ.get(name, default))


HOME = os.path.expanduser("~")


# --- Data roots on the lab server ---------------------------------------------------------------
# $FLYHOSTEL_VIDEOS is required by the server; only the Monitor tab falls back to this default
MONITOR_FLYHOSTEL_VIDEOS = _env("FLYHOSTEL_VIDEOS", "/flyhostel_data/videos")
# copy of $FLYHOSTEL_VIDEOS the Data management tab compares experiments with
FLYHOSTEL_BACKUP = _env("FLYHOSTEL_BACKUP", "/flyhostel_data/backup")
# CSV exports of the metadata sheets (Overview: experiments not analyzed yet)
FLYHOSTEL_METADATA = _env("FLYHOSTEL_METADATA", "/flyhostel_data/metadata")
# deepethogram projects (DEG labels: <DEG_PROJECTS>/DEG/FlyHostel_deepethogram[_47fps]; Dropbox restore)
DEG_PROJECTS = _env("DEG_PROJECTS", "/flyhostel_data/fiftyone/FlyBehaviors")
# SLEAP training files (labels_train*.slp, SLEAP_DATA/)
SLEAP_LABELS_DIR = _env("SLEAP_LABELS_DIR", "/flyhostel_data/fiftyone/FlyBehaviors")
# SLEAP models (sleap-train's runs folder)
SLEAP_MODELS_DIR = _env("SLEAP_MODELS_DIR", os.path.join(SLEAP_LABELS_DIR, "models"))
# output of the middle-leg movement detector (Leg movements tab)
LEG_MOVEMENTS_DIR = _env("LEG_MOVEMENTS_DIR", "/flyhostel_data/sync_paper_data/modelling/leg_movements")
# reviews of the Leg movements tab (default: leg_annotations.db next to the PE annotations, see pe_validation)
LEG_ANNOTATIONS_DB = os.environ.get("LEG_ANNOTATIONS_DB")       # None: next to PE_ANNOTATIONS_DB
# predictions of the leg-kick classifier shown in the Leg movements tab (written by the modelling scripts)
LEG_GUI_PREDICTIONS = os.environ.get("LEG_GUI_PREDICTIONS")     # None: model/gui_predictions.csv in LEG_MOVEMENTS_DIR
# pose contact around each leg event (contact_timing.py of the analysis repository; Ethograms tab's leg events)
LEG_CONTACT_TIMING = os.environ.get("LEG_CONTACT_TIMING")       # None: model/contact_timing.csv in LEG_MOVEMENTS_DIR
# review queues of the Leg movements tab, written by the modelling scripts (selections "model" and "deg_missed")
LEG_MODEL_QUEUE = os.environ.get("LEG_MODEL_QUEUE")             # None: model/queue.csv in LEG_MOVEMENTS_DIR
LEG_DIFFICULT_QUEUE = os.environ.get("LEG_DIFFICULT_QUEUE")     # None: model/difficult_queue.csv in LEG_MOVEMENTS_DIR (not read yet)
# deepethogram bouts the detector missed (fly, event = synthetic id >= 900000, start, end, leg = both, p_middle empty,
# model = why it was missed and the deepethogram clip)
LEG_DEG_MISSED_QUEUE = os.environ.get("LEG_DEG_MISSED_QUEUE")   # None: model/deg_missed_queue.csv in LEG_MOVEMENTS_DIR
# flight / jump candidates of the flight detector (Flight tab): candidates/<fly>.csv, traces/<fly>.feather, queue.csv
FLIGHT_DIR = _env("FLIGHT_DIR", "/flyhostel_data/sync_paper_data/modelling/flight")
# reviews of the Flight tab (default: flight_annotations.db next to leg_annotations.db)
FLIGHT_ANNOTATIONS_DB = os.environ.get("FLIGHT_ANNOTATIONS_DB")   # None: next to the Leg movements tab's database
# the flight classifier's calls of every candidate (fly, start, end, type, p_airborne, p_rest, p_tumbling, call, model_version;
# written by the modelling scripts): the Ethograms tab's "Flight" lane (flight_predictions.py)
FLIGHT_PREDICTIONS = _env("FLIGHT_PREDICTIONS", os.path.join(FLIGHT_DIR, "model", "predictions_all12X.csv"))
# ethoscope result databases (<machine_id>/<machine_name>/<date>_<time>/*.db)
ETHOSCOPE_RESULTS = _env("ETHOSCOPE_RESULTS", "/ethoscope_data/results")
# audit of the PE classifier (PE tab's audit mode; calib.csv was the earlier default:
# /home/vibflysleep/FlySleepLab_Dropbox/Antonio/FSLLab/Projects/FlyHostel4/code/scripts/proboscis_extension/v3/calib.csv)
PE_AUDIT_CSV = _env("PE_AUDIT_CSV", "/home/vibflysleep/FlySleepLab_Dropbox/Antonio/FSLLab/Projects/FlyHostel4/"
                                    "code/scripts/proboscis_extension/v3/pnf_audit.csv")


def pe_annotations_db_path():
    """$PE_ANNOTATIONS_DB, else pe_annotations.db in $FLYHOSTEL_VIDEOS, else in $XDG_DATA_HOME/flyhostel
    (default ~/.local/share/flyhostel, made when missing)."""
    if os.environ.get("PE_ANNOTATIONS_DB"):
        return os.environ["PE_ANNOTATIONS_DB"]
    videos = os.environ.get("FLYHOSTEL_VIDEOS")
    if videos:
        return os.path.join(videos, "pe_annotations.db")
    base = os.environ.get("XDG_DATA_HOME", os.path.join(HOME, ".local", "share"))
    path = os.path.join(base, "flyhostel")
    os.makedirs(path, exist_ok=True)
    return os.path.join(path, "pe_annotations.db")


# --- Lab tools: conda environments, executables and scripts ---------------------------------------
MAMBAFORGE = os.path.join(HOME, "mambaforge")
CONDA_ENVS = os.path.join(MAMBAFORGE, "envs")
# validation pipeline env (make-identogram, auto-annotate-qc, integrate-human-annotations, ...): Annotate tab, CVAT launch
FLYHOSTEL_VALIDATION_ENV = _user_env("FLYHOSTEL_VALIDATION_ENV", "~/mambaforge/envs/rapids-23.04")
# vsc-scripts' manual validation (main.sh: send an experiment to CVAT)
FLYHOSTEL_VALIDATION_SCRIPTS = _user_env("FLYHOSTEL_VALIDATION_SCRIPTS", "~/opt/vsc-scripts/manual/validation")
# YOLOv7 + solver proposal of the Annotate tab (~/opt/yolov7/yolov7/workflow/propose.py, installed in the yolov7 env)
YOLOV7_CVAT = _user_env("YOLOV7_CVAT", "~/mambaforge/envs/yolov7/bin/yolov7-cvat")
# python with deepethogram (makes missing DEG video folders)
DEG_PYTHON = _env("DEG_PYTHON", os.path.join(CONDA_ENVS, "rapids-23.04", "bin", "python"))
# metadata sheet downloader; its folder also holds download_metadata_sheets and the python of the batch download
DOWNLOAD_FLYHOSTEL_METADATA = _env("DOWNLOAD_FLYHOSTEL_METADATA",
                                   "/home/vibflysleep/mambaforge/envs/rapids-23.04/bin/download_flyhostel_metadata")
# SLEAP env (compress_slp.py's check, sleap-train)
SLEAP_PYTHON = _env("SLEAP_PYTHON", os.path.join(CONDA_ENVS, "sleap", "bin", "python"))
SLEAP_TRAIN = _env("SLEAP_TRAIN", os.path.join(CONDA_ENVS, "sleap", "bin", "sleap-train"))
# h5repack: $H5REPACK, else on PATH, else mambaforge's base env
H5REPACK = os.environ.get("H5REPACK") or shutil.which("h5repack") or os.path.join(MAMBAFORGE, "bin", "h5repack")
# Data collector: roi-proposer (its env's python also runs detect_arenas), idtrackerai v4 (conf-convert,
# preprocess-sample), imgstore-crop-arenas (flyhostel-pipeline env: ffmpeg with NVENC)
ROI_PROPOSER = _env("ROI_PROPOSER", os.path.join(CONDA_ENVS, "roi-proposer", "bin", "roi-proposer"))
IDTRACKERAI_V4_BIN = _env("IDTRACKERAI_V4_BIN", os.path.join(CONDA_ENVS, "idtrackeraiv4", "bin"))
CROP_ARENAS = _env("CROP_ARENAS", os.path.join(CONDA_ENVS, "flyhostel-pipeline", "bin", "imgstore-crop-arenas"))
# nextflow pipelines shown in the Monitor tab
NEXTFLOW_PIPELINES = _env("NEXTFLOW_PIPELINES", "/home/vibflysleep/opt/vsc-scripts/nextflow/pipelines")
# the idtrackerai pipeline's experiment list, edited from the Data collector (pipeline_csv.py), and who may
# change it besides a browser on the server (comma-separated logins; unset: the login of $VALIDATOR_USERNAME;
# "*": anyone reaching the app)
IDTRACKERAI_CSV = _env("IDTRACKERAI_CSV", os.path.join(NEXTFLOW_PIPELINES, "idtrackerai_v3", "idtrackerai.csv"))
PIPELINE_USERS = os.environ.get("VALIDATOR_PIPELINE_USERS")
# executables found by name: $VAR, else PATH (rclone / ffmpeg: else the server's conda env, Library\bin on Windows)
RCLONE = find_tool("rclone", "RCLONE")
FFMPEG = find_tool("ffmpeg", "FFMPEG")
# Leg movements / Flight tabs (clip_movies.py): ffmpeg encoding the chunks of partial movies on demand, as encode_stream.nf
# (default the flyhostel-pipeline env's, else $FFMPEG), encoding processes at once, x264 threads each
CLIP_FFMPEG = _env("CLIP_FFMPEG", os.path.join(CONDA_ENVS, "flyhostel-pipeline", "bin", "ffmpeg"))
CLIP_ENCODE_WORKERS = int(os.environ.get("CLIP_ENCODE_WORKERS", "2"))
CLIP_ENCODE_THREADS = int(os.environ.get("CLIP_ENCODE_THREADS", "4"))
NVIDIA_SMI = _env("NVIDIA_SMI", "nvidia-smi")
PE_RECORD_CHROME = _env("PE_RECORD_CHROME", "google-chrome")
# npm building the web interface when an update changes it (updater.py): $NPM, else the lab's Node.js
# install, else npm on PATH
_LAB_NPM = os.path.join(HOME, "opt", "node-v18.16.0-linux-x64", "bin", "npm")
NPM = os.environ.get("NPM") or (_LAB_NPM if os.path.isfile(_LAB_NPM) else find_tool("npm"))
# systemd tools restarting a server run as a user unit (updater.py)
SYSTEMCTL = _env("SYSTEMCTL", "systemctl")
SYSTEMD_RUN = _env("SYSTEMD_RUN", "systemd-run")


# --- Releases ("Check for updates", updater.py) -------------------------------------------------------
# GitHub repository whose latest release is offered, and the API / web base URLs (tests point them at a
# local copy); $GITHUB_TOKEN, when set, is sent to the API (60 requests an hour per address without)
UPDATE_REPO = _env("VALIDATOR_UPDATE_REPO", "shaliulab/idtrackerai-validator-server")
UPDATE_API = _env("VALIDATOR_UPDATE_API", "https://api.github.com").rstrip("/")
UPDATE_WEB = _env("VALIDATOR_UPDATE_WEB", "https://github.com").rstrip("/")
# where the lab's packages are fetched from when an update moves a non-editable install of them
LAB_GITHUB = _env("VALIDATOR_LAB_GITHUB", "https://github.com/shaliulab")
# Tutorial videos of the How to use tab (tutorials.py): a release asset of $VALIDATOR_UPDATE_REPO under its
# own tag, downloaded once (size and sha256 checked) into $VALIDATOR_TUTORIALS_DIR and served from there;
# $VALIDATOR_TUTORIALS_URL replaces the base the file name is appended to (a mirror, or a local http server
# in tests); a file copied into the folder by hand is used as it is
TUTORIALS_URL = _env("VALIDATOR_TUTORIALS_URL", "")


# --- Remote hosts and remotes (ssh aliases of ~/.ssh/config, rclone remotes, URLs) ----------------
# recording computer (Data collector fetch): ssh alias, its videos folder, its read-only http listing
COLLECTOR_REMOTE_HOST = _env("COLLECTOR_REMOTE_HOST", "cv2")
COLLECTOR_REMOTE_ROOT = _env("COLLECTOR_REMOTE_ROOT", "/home/vibflysleep/flyhostel_data/videos")
COLLECTOR_HTTP = _env("COLLECTOR_HTTP", "http://10.43.205.5:8000")
# ethoscope computer (Ethoscope tab's download): ssh alias and its results folder
ETHOSCOPE_REMOTE_HOST = _env("ETHOSCOPE_REMOTE_HOST", "cv1")
ETHOSCOPE_REMOTE_RESULTS = _env("ETHOSCOPE_REMOTE_RESULTS", "/ethoscope_data/results")
# VSC (KU Leuven HPC) the Data collector sends experiments to (vsc_send.py): ssh host (an alias of
# ~/.ssh/config: `login` → login.hpc.kuleuven.be), user ("" = the one ~/.ssh/config gives), its
# $FLYHOSTEL_VIDEOS ("" = asked over ssh) and how the VSC reaches this computer (the pull command
# shown when the VSC firewall blocks the push); the Data collector's settings override them
VSC_HOST = _env("VSC_HOST", "login")
VSC_USER = _env("VSC_USER", "")
VSC_VIDEOS = _env("VSC_VIDEOS", "")
VSC_PULL_HOST = _env("VSC_PULL_HOST", "cv3")
# where the VSC firewall is opened (KU Leuven authenticator), shown when cv3 cannot connect
VSC_FIREWALL_URL = _env("VSC_FIREWALL_URL", "https://firewall.vscentrum.be/")
# hours a "Connect to VSC" (one KU Leuven two-factor approval, vsc_connect.py) is kept open; the
# Data collector's setting overrides it
VSC_PERSIST_HOURS = _env("VSC_PERSIST_HOURS", "8")
# rclone path of the Dropbox copy of $FLYHOSTEL_VIDEOS (the leading slash reaches the team folder)
DROPBOX_REMOTE = _env("DROPBOX_REMOTE", "dropbox:/Data/flyhostel_data/videos").rstrip("/")
# rclone remote + folder shared with the annotators (Drive exchange)
GDRIVE_REMOTE = _env("GDRIVE_REMOTE", "gdrive:FlyHostelExchange")
# CVAT ($CVAT_HOST, $CVAT_USERNAME, $CVAT_PASSWORD, $CVAT_PUBLIC_URL; no default host) and the incubator
# ($FLYHOSTEL_ENVIRONMENT, $INCUBATOR_URL) are read where they are used (cvat.py) or by flyhostel.


# --- This program's configuration (~/.config) -------------------------------------------------------
CONFIG_DIR = os.path.join(HOME, ".config", "idtrackerai-validator")
# settings of "Send to VSC" (host, user, videos, pull_host), saved by the Data collector
VSC_CONFIG = _env("VSC_CONFIG", os.path.join(CONFIG_DIR, "vsc.json"))
# key signing the session cookie (made on first start)
VALIDATOR_SECRET_KEY_FILE = _env("VALIDATOR_SECRET_KEY_FILE", os.path.join(CONFIG_DIR, "secret_key"))
# TLS certificate made by scripts/make_tls_certificates.sh (cert.pem, key.pem, ca.pem); the server uses
# $VALIDATOR_CERTFILE / $VALIDATOR_KEYFILE, links.py only checks whether this one exists
DEFAULT_TLS_CERTFILE = os.path.join(CONFIG_DIR, "tls", "cert.pem")
# Drive exchange settings saved by the tab (remote, annotator name)
EXCHANGE_CONFIG = _user_env("EXCHANGE_CONFIG", "~/.config/idtrackerai-validator/exchange.json")
# experiments each person hid from the Annotate tab's validation queue
ANNOTATE_QUEUE_FILE = _env("ANNOTATE_QUEUE_FILE", os.path.join(CONFIG_DIR, "annotate_queue.json"))
# Annotate tab's label check: findings people marked as fine (label_check.py)
LABEL_CHECK_FINE = _env("LABEL_CHECK_FINE", os.path.join(CONFIG_DIR, "label_check_fine.json"))
# Windows bundle installs (scripts/windows/install.ps1): the install folder the updater recognizes
WINDOWS_INSTALL_DIR = _env("VALIDATOR_WINDOWS_INSTALL_DIR",
                           os.path.join(os.environ.get("LOCALAPPDATA", os.path.join(HOME, "AppData", "Local")),
                                        "idtrackerai-validator"))
# googleapi's list of metadata sheets (SHEETS); its token lives next to it
GOOGLEAPI_CONFIG = _user_env("GOOGLEAPI_CONFIG", "~/.config/googleapi/config.yaml")


# --- Caches, logs and state (~/.cache) --------------------------------------------------------------
CACHE_DIR = os.path.join(HOME, ".cache", "idtrackerai-validator")
# last "Send to VSC" of each experiment (vsc_send.py)
VSC_SENT_FILE = _env("VSC_SENT_FILE", os.path.join(CACHE_DIR, "vsc_sent.json"))
# the ssh ControlMaster socket of "Connect to VSC" and its state (vsc_connect.py; made 0700). A unix
# socket path holds ~104 bytes and ssh adds 17 characters while making it, so the default is short:
# $XDG_RUNTIME_DIR/idtv-vsc (/run/user/<uid>/idtv-vsc), else (no XDG_RUNTIME_DIR, or not writable)
# <tmp>/idtv-vsc-<uid> (v1.23.0's ~/.cache/idtrackerai-validator/vsc-ssh/<40-char %C> was too long)
VSC_CONTROL_DIR_SET = bool(os.environ.get("VSC_CONTROL_DIR"))
VSC_CONTROL_FALLBACK = os.path.join("/tmp" if os.path.isdir("/tmp") and os.name != "nt" else tempfile.gettempdir(),
                                    f"idtv-vsc-{os.getuid() if hasattr(os, 'getuid') else 'u'}")
VSC_CONTROL_DIR = _user_env("VSC_CONTROL_DIR",
                            os.path.join(os.environ["XDG_RUNTIME_DIR"], "idtv-vsc") if os.environ.get("XDG_RUNTIME_DIR")
                            else VSC_CONTROL_FALLBACK)
# QC tab (qc.py; swap check in swaps/, pose QC in pose/)
QC_CACHE_DIR = _env("QC_CACHE_DIR", os.path.join(CACHE_DIR, "qc"))
# "Check for updates" (updater.py): status.json of the last update, update.log of every one, downloads,
# copies of the web interface kept for a rollback
UPDATE_DIR = _env("VALIDATOR_UPDATE_DIR", os.path.join(CACHE_DIR, "update"))
# tutorial videos of the How to use tab (tutorials.py; ~25 MB each)
TUTORIALS_DIR = _env("VALIDATOR_TUTORIALS_DIR", os.path.join(CACHE_DIR, "tutorials"))
# Annotate tab's easy scenes
CONTINUITY_CACHE_DIR = _env("CONTINUITY_CACHE_DIR", os.path.join(CACHE_DIR, "continuity"))
# Annotate tab's check of the saved labels before Integrate (label_check.py)
LABEL_CHECK_CACHE = _env("LABEL_CHECK_CACHE", os.path.join(CACHE_DIR, "label_check"))
# learned scorer of the Annotate tab's scenes (scene_scorer.py: model.pkl, made by scripts/train_scene_scorer.py)
SCENE_SCORER_DIR = _env("SCENE_SCORER_DIR", os.path.join(CACHE_DIR, "scene_scorer"))
SCENE_SCORER_MODEL = os.path.join(SCENE_SCORER_DIR, "model.pkl")
# the scorer of the proposals with merged blobs split in two (scripts/train_scene_scorer.py --split)
SCENE_SCORER_MODEL_SPLIT = os.path.join(SCENE_SCORER_DIR, "model_split.pkl")
# easy scenes of the Annotate tab: "rules" (continuity.classify_scenes, default) or "learned" (scene_scorer.py)
ANNOTATE_EASY_METHOD = _env("ANNOTATE_EASY_METHOD", "rules")
# tracker of the Annotate tab's continuity proposal: "2" (continuity.RunV2, default; also asked with
# ?proposal=continuity2 whatever this says) or "1" (continuity.Run, the default until v1.48.0)
ANNOTATE_CONTINUITY_VERSION = _env("ANNOTATE_CONTINUITY_VERSION", "2")
# continuity v2 proposals split merged blobs (two touching flies segmented as one) in two boxes: "1" on (default),
# else off (also asked per request with /api/annotate/frame?split=1|0)
ANNOTATE_SPLIT_MERGED = _env("ANNOTATE_SPLIT_MERGED", "1")
# Annotate tab's fragment solver (fragment_solver.py) and Decisions queue: "1" offered (default; each person still
# ticks "Fragment solver" in the tab to use it), "0" not offered; the last run's decisions per experiment are kept in
# $CONTINUITY_CACHE_DIR/<flat>.solver.json
ANNOTATE_FRAGMENT_SOLVER = _env("ANNOTATE_FRAGMENT_SOLVER", "1")
# Annotate tab's pre-download (annotate_pack.py): per experiment the scene frames as H.264, contours, frame data
ANNOTATE_PACK_CACHE = _env("ANNOTATE_PACK_CACHE", os.path.join(CACHE_DIR, "annotate_pack"))
# Annotate tab's videos of the most doubtful scenes (conflict_video.py): <flat name>/<id>.mp4 + .json, the oldest deleted
# above CONFLICT_VIDEO_GB; processes drawing one
CONFLICT_VIDEO_CACHE = _env("CONFLICT_VIDEO_CACHE", os.path.join(CACHE_DIR, "conflict_video"))
CONFLICT_VIDEO_GB = _env("CONFLICT_VIDEO_GB", "5")
CONFLICT_VIDEO_WORKERS = _env("CONFLICT_VIDEO_WORKERS", "2")
# Ethograms tab's movies of a fly for a stretch of its ethogram (ethogram_movie.py), made on demand from the single-fly crops:
# <fly>/<key>.mp4 + .json, deleted ETHOGRAM_MOVIE_MAX_AGE_H hours after they were made (default 72: 3 days) and, oldest first,
# while the folder holds more than ETHOGRAM_MOVIE_GB; processes drawing them at once. Nothing outside this folder is deleted.
ETHOGRAM_MOVIE_CACHE = _env("ETHOGRAM_MOVIE_CACHE", os.path.join(CACHE_DIR, "ethogram_movies"))
ETHOGRAM_MOVIE_MAX_AGE_H = _env("ETHOGRAM_MOVIE_MAX_AGE_H", "72")
ETHOGRAM_MOVIE_GB = _env("ETHOGRAM_MOVIE_GB", "5")
ETHOGRAM_MOVIE_WORKERS = _env("ETHOGRAM_MOVIE_WORKERS", "2")
# Review clips tab (review_sets.py): imported review sets (proposed corrections, redone clips) with their verdicts
# (<set>/set.json, rows/, files/, verdicts/<flat>.jsonl, verdicts.csv: what the next step reads); kept, so not a cache
REVIEW_SETS = _env("REVIEW_SETS", os.path.join(CONFIG_DIR, "review_sets"))
# their clips (correction_clip.py, crop_clip.py), made on demand; processes drawing them at once
REVIEW_CLIP_CACHE = _env("REVIEW_CLIP_CACHE", os.path.join(CACHE_DIR, "review_clips"))
REVIEW_CLIP_WORKERS = _env("REVIEW_CLIP_WORKERS", "1")
# sources of `review_sets import-swaps18` / `import-crops12x` (read only): the proposals of the swap scan of 2026-12, the list
# of the 55 redone 12X clips of item 35 and the staging folder holding the new crops (read by their clips)
SWAP_SCAN_CORRECTIONS = _env("SWAP_SCAN_CORRECTIONS", "/home/vibflysleep/flyhostel_backups/swap_scan_2026-12/corrections")
ITEM35_CLIP_VIDEO = _env("ITEM35_CLIP_VIDEO", "/home/vibflysleep/flyhostel_backups/item35_2026-12-02/clip_video")
ITEM35_STAGE = _env("ITEM35_STAGE", "/media/vibflysleep/FLYHOSTEL4_HDD/item35_redo_undo/stage")
# folder of the OpenSans-*.ttf written on them (not there: matplotlib's DejaVu)
VIDEO_FONTS = _env("VIDEO_FONTS", "/usr/share/fonts/truetype/open-sans")
# processes making the Annotate tab's frame data and easy scenes (annotate_workers.py)
ANNOTATE_WORKERS = _env("ANNOTATE_WORKERS", str(max(1, min(3, (os.cpu_count() or 2) // 8))))
# last Data management scan (dropbox.json, dropbox_hashes.json, restore.json, ... next to it)
DATA_MANAGEMENT_CACHE = _user_env("DATA_MANAGEMENT_CACHE", "~/.cache/idtrackerai-validator/data_management.json")
# Drive exchange downloads and minimal bundles
EXCHANGE_CACHE = _user_env("EXCHANGE_CACHE", "~/.cache/idtrackerai-validator/exchange")
# GPU queue state (.lock and .scheduler next to it)
GPU_QUEUE_FILE = _env("GPU_QUEUE_FILE", os.path.join(CACHE_DIR, "gpu_queue.json"))
# scheduled fetches of the Data collector (.lock and .scheduler next to it)
COLLECTOR_SCHEDULE_FILE = _env("COLLECTOR_SCHEDULE_FILE", os.path.join(CACHE_DIR, "fetch_schedule.json"))
# idtrackerai.csv edits (pipeline_csv.py): a copy of the file before each one (last 50) and the audit log
IDTRACKERAI_CSV_BACKUPS = _env("IDTRACKERAI_CSV_BACKUPS", os.path.join(CACHE_DIR, "idtrackerai_csv_backups"))
IDTRACKERAI_CSV_LOG = _env("IDTRACKERAI_CSV_LOG", os.path.join(CACHE_DIR, "idtrackerai_csv.jsonl"))
# logs of DEG label writes, SLEAP label changes and copies of .slp files before their first write
DEG_LABELS_LOG = _env("DEG_LABELS_LOG", os.path.join(CACHE_DIR, "deg_labels.jsonl"))
SLEAP_LABELS_LOG = _env("SLEAP_LABELS_LOG", os.path.join(CACHE_DIR, "sleap_labels.jsonl"))
SLEAP_BACKUPS = _env("SLEAP_BACKUPS", os.path.join(CACHE_DIR, "slp_backups"))
# configs and logs of the SLEAP trainings started here
SLEAP_TRAIN_DIR = _env("SLEAP_TRAIN_DIR", os.path.join(CACHE_DIR, "sleap_train"))
# CLIs: compressed / uploaded .slp files
COMPRESS_SLP_LOG = _user_env("COMPRESS_SLP_LOG", "~/.cache/idtrackerai-validator/compressed_slp.jsonl")
UPLOAD_SLP_LOG = _user_env("UPLOAD_SLP_LOG", "~/.cache/idtrackerai-validator/uploaded_slp.jsonl")
