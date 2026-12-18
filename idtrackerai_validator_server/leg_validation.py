"""
leg_validation.py  —  validation of the middle-leg movement detector (Leg movements tab).

The detector (scripts/analyses/arousability/leg_movements.py of the FlyHostel analysis repository) finds repeated movements of a
middle leg while the thorax stays in place, from the raw pose only, and writes per fly:

    $LEG_MOVEMENTS_DIR/events/<fly>.csv       one row per event: event, start, end (s since ZT0), leg (mL, mR, both), strokes,
                                              strokes_per_s, amplitude, front_strokes, hind_strokes, thorax_displacement, alone,
                                              immobile_s, tip_score, jump_fraction, clean (pose quality: clean = the tip of the
                                              middle leg is scored well and moves smoothly, not in single-frame jumps)
    $LEG_MOVEMENTS_DIR/traces/<fly>.feather   what the detector saw, from 3 s before to 3 s after every event (30 Hz): event, t,
                                              speed (thorax), and per leg (mL, mR, fL, fR, rL, rR) the distance of the tip from
                                              its resting position (body lengths) and stroke_<leg>

The counting step (leg_movements_per_fly.py) writes $LEG_MOVEMENTS_DIR/model/movements.csv: every event of its population (middle
legs alone, while immobile) with the classifier's p_middle, movement (counted as a real movement), near (during a contact with
another fly or just after it) and partner (that fly). Every event shown gets those columns when it is in the file, and the
selections movements, movements_near and movements_away sample the counted movements (all, near another fly, away from others).
Besides the verdict, a review says whether the moving leg touches the other fly, during the movement or in the second before it
(touches: yes, the leg clearly lands on it; graze, it barely brushes it or one cannot tell; no, a gap stays; no_partner = no other fly
in the clip). Databases made before graze existed are rebuilt once at start-up to allow it (the CHECK of the column).
Separately, touched_by_partner (yes / no) says whether the other fly touches the focal fly (any part of the partner on any part of
the focal fly, during the movement or in the second before it): touches is what the focal fly's moving leg does, touched_by_partner
what the partner does, so an event can be no and yes. The column is added at start-up to databases made before it.
body_movement (still / jolt / moves_away) says whether the focal fly's body moves during the shaded window of the event: still = only
the leg moves (a pure rejection), jolt = the body shifts or pushes but the fly stays in place, moves_away = it walks off, runs, flies
or jumps (an arousal reaction). Movement just before or after the window goes in the notes. Column body_movement (TEXT, NULL = not
said) added at start-up to databases made before it, old rows NULL.

The leg-kick classifier's predictions ($LEG_MOVEMENTS_DIR/model/gui_predictions.csv, or $LEG_GUI_PREDICTIONS; written by the
modelling scripts, read again whenever the file changes, optional) give every scored event p_middle / rejection_call (the event is a
rejection: verdict middle), p_touch / touch_call (the moving leg touches the other fly) and side_call (left / right / both), with
the thresholds used (middle_threshold, touch_threshold: never hard-coded here), oof (1: the model did not train on this event) and
model_version. Each event shown gets them (prediction) and, when reviewed, whether the review agrees with each call (compare,
compare_predictions). Two selections use them: disagreements (reviewed events where a call disagrees with the review, the model's
most confident first) and difficult (events the model is unsure of, sampled as the other selections).

The selection deg_missed ("deepethogram bouts missed by the detector") is the queue $LEG_MOVEMENTS_DIR/model/deg_missed_queue.csv
($LEG_DEG_MISSED_QUEUE; same columns as queue.csv: fly, event, start, end, leg, p_middle, model), in the order of the file. Its rows
are not detector events: event is a synthetic id (>= DEG_EVENT_MIN, 900000), leg is both, p_middle is empty and model says why the
detector missed the bout and names the deepethogram clip (deg_reason, deg_clip). start / end are s since ZT0 of the pose's t, as the
detector's; frame_start / frame_end (frame numbers since chunk 0, optional) are what the tab and /api/clips/status place them with
when the file has them. They have no detector columns, trace, movements or prediction (never looked up by
their event id), and their reviews go to the same table, keyed on fly + start + end as every review.

Two detectors write the same tables: v1 (the events up to 2026-12-16, 82,547) and the looser v2 of 2026-12-17 (130,124 more,
numbered after v1's, whose numbers are unchanged); the column detector of the events and of the predictions file says which
(detector_version in the answers, None in older files; ?detector=v1|v2 keeps one of them in every selection but deg_missed). The
predictions file is rebuilt for all of them, and its touch columns may be empty for v2 events for a while: those calls are None
(shown "—"), never "no", and are neither compared with a review nor make an event difficult.

Sizes (2026-12-17: 212,671 events of 334 flies, 26 MB of predictions, 1 GB of traces): the predictions are read once per file
change (~85 MB in memory) and looked up for many events at once (one MultiIndex.get_indexer, not a .loc per row: 1.2 s for 1400
events); the events of every fly once per change of the events folder (_all_events); difficult_events once per predictions /
events change; traces only per fly asked, the last TRACE_CACHE_FLIES kept (all of them would be ~2 GB). /api/legs/events answers
gzip when the browser takes it (16 MB of JSON for the 15,937 difficult events).

Events are not tied to the loaded experiment: the tab plays each fly's HLS movie (motionmapper/<NN>/movie, as the Ethograms tab)
at the time of the event, so a random sample can mix flies of every experiment. Verdicts go to their own sqlite file,
$LEG_ANNOTATIONS_DB (default: leg_annotations.db next to pe_annotations.db), keyed on the fly and the start and end of the event.
"""
import collections
import datetime
import gzip
import io
import json
import os
import os.path
import re
import sqlite3
import threading

import numpy as np
import pandas as pd
from flask import Response, jsonify, request, session

from idtrackerai_validator_server.ethogram import FLY_PATTERN, _fly_dir
from idtrackerai_validator_server.oscompat import username
from idtrackerai_validator_server.pe_validation import PE_DB
from idtrackerai_validator_server import lab_paths

LEG_MOVEMENTS_DIR = lab_paths.LEG_MOVEMENTS_DIR
LEG_DB = lab_paths.LEG_ANNOTATIONS_DB or os.path.join(os.path.dirname(os.path.abspath(PE_DB)), "leg_annotations.db")

# what the reviewer sees in the clip (keys 1-7 in the tab)
VERDICTS = ("middle", "groom", "walk", "posture", "pose_error", "other", "unsure")
WHICH_LEG = ("left", "right", "both")
TOUCHES = ("yes", "graze", "no", "no_partner")
TOUCHED_BY_PARTNER = ("yes", "no")
BODY_MOVEMENT = ("still", "jolt", "moves_away")   # the focal fly's body during the shaded window (keys s / j / m in the tab)
# the review fields besides fly / start / end / event / leg (what /api/legs/keypoints gives as review, the export's columns)
REVIEW_FIELDS = ("verdict", "which_leg", "touches", "touched_by_partner", "body_movement", "notes")
MOVEMENT_COLUMNS = ["p_middle", "movement", "near", "partner"]
MOVEMENT_SELECTIONS = {"movements": None, "movements_near": True, "movements_away": False}
IMMOBILE_S = 10   # "while immobile": immobile in the sleep trace for at least this long when the event starts
EVENT_COLUMNS = ["event", "start", "end", "leg", "strokes", "strokes_per_s", "amplitude", "front_strokes", "hind_strokes",
                 "thorax_displacement", "alone", "immobile_s", "tip_score", "jump_fraction", "clean"]
LEGS = ("mL", "mR", "fL", "fR", "rL", "rR")
DETECTORS = ("v1", "v2")      # the detector column of events/<fly>.csv and gui_predictions.csv (v2: the looser one of 2026-12-17)
TRACE_CACHE_FLIES = 4         # traces/<fly>.feather kept in memory (~22 MB for the fly with the most events; 1 GB on disk in all)
GZIP_MIN_BYTES = 64 * 1024    # answers of /api/legs/events larger than this go gzip when the browser takes it

_CACHE = {}   # path -> (mtime, DataFrame): events, queues (small)
_TRACES = collections.OrderedDict()    # path -> (mtime, DataFrame), the last TRACE_CACHE_FLIES read
_LOCK = threading.Lock()


def _read_cached(path, reader):
    mtime = os.path.getmtime(path)
    hit = _CACHE.get(path)
    if hit and hit[0] == mtime:
        return hit[1]
    df = reader(path)
    _CACHE[path] = (mtime, df)
    return df


def _events_path(fly):
    return os.path.join(LEG_MOVEMENTS_DIR, "events", f"{fly}.csv")


def _traces_path(fly):
    return os.path.join(LEG_MOVEMENTS_DIR, "traces", f"{fly}.feather")


def _rounded(values):
    """start / end rounded as _key does (Python's round, not numpy's: the same floats as leg_annotations.db's keys)"""
    return [round(float(v), 3) for v in values]


def _with_keys(df):
    """df with _s / _e: start and end rounded as _key, what reviews and predictions are joined on"""
    if "_s" in df.columns and "_e" in df.columns:
        return df
    return df.assign(_s=_rounded(df["start"]), _e=_rounded(df["end"]))


def _read_events(path):
    if os.path.getsize(path) <= 1:     # a fly without events: empty csv
        return _with_keys(pd.DataFrame(columns=EVENT_COLUMNS + ["detector"]))
    df = pd.read_csv(path, dtype={"detector": str})
    if "event" not in df.columns:      # tables written before the detector numbered its events
        df.insert(0, "event", np.arange(len(df)))
    if "detector" not in df.columns:   # tables written before the v2 detector: unknown (None), counted as v1 by ?detector=v1
        df["detector"] = None
    return _with_keys(df)


def _by_detector(df, detector):
    """Only the events of one detector (v1 / v2; events of older tables without the column count as v1), or all"""
    if detector not in DETECTORS or "detector" not in df.columns:
        return df
    return df.loc[df["detector"].fillna("v1").to_numpy() == detector]


def fly_events(fly):
    return _read_cached(_events_path(fly), _read_events)


def _events_stamp():
    """What the events folder holds now: (name, mtime, size) of every fly's csv (~5 ms for 334 flies)"""
    folder = os.path.join(LEG_MOVEMENTS_DIR, "events")
    if not os.path.isdir(folder):
        return (folder,)
    out = []
    with os.scandir(folder) as it:
        for d in it:
            if d.name.endswith(".csv") and FLY_PATTERN.match(d.name[:-4]):
                st = d.stat()
                out.append((d.name, st.st_mtime_ns, st.st_size))
    return (folder,) + tuple(sorted(out))


_ALL = {"stamp": None, "df": None}


def _all_events():
    """The events of every fly in one table (with fly), made again only when a file of the events folder changed (212,671 rows:
    ~0.4 s from the per-fly tables, 4 s cold)"""
    stamp = _events_stamp()
    with _LOCK:
        if _ALL["stamp"] == stamp and _ALL["df"] is not None:
            return _ALL["df"]
    parts = [fly_events(name[:-4]).assign(fly=name[:-4]) for name, _, _ in stamp[1:]]
    parts = [p for p in parts if len(p)]
    df = pd.concat(parts, ignore_index=True) if parts else _with_keys(pd.DataFrame(columns=["fly"] + EVENT_COLUMNS + ["detector"]))
    with _LOCK:
        _ALL.update(stamp=stamp, df=df)
    return df


_COUNTS = {"stamp": None, "counts": None}


def fly_counts():
    """{fly: (events, events while immobile, {detector: events})}, made again only when the events folder changed"""
    stamp = _events_stamp()
    with _LOCK:
        if _COUNTS["stamp"] == stamp:
            return _COUNTS["counts"]
    df = _all_events()
    counts = {}
    if len(df):
        immobile = (df["immobile_s"].fillna(0) >= IMMOBILE_S).groupby(df["fly"]).sum()
        versions = df.groupby(["fly", df["detector"].fillna("")]).size()
        n = df.groupby("fly").size()
        for fly, k in n.items():
            v = versions.get(fly)
            counts[fly] = (int(k), int(immobile.get(fly, 0)), {} if v is None else {d: int(c) for d, c in v.items() if d})
    with _LOCK:
        _COUNTS.update(stamp=stamp, counts=counts)
    return counts


def all_flies():
    folder = os.path.join(LEG_MOVEMENTS_DIR, "events")
    if not os.path.isdir(folder):
        return []
    return sorted(name[:-4] for name in os.listdir(folder) if name.endswith(".csv") and FLY_PATTERN.match(name[:-4]))


def has_movie(fly):
    return os.path.exists(os.path.join(_fly_dir(fly), "movie", "movie.m3u8"))


def _key(start, end):
    # events are identified by their fly, start and end (ms precision, as the csv)
    return (round(float(start), 3), round(float(end), 3))


def _init_db():
    verdicts = ",".join(f"'{v}'" for v in VERDICTS)
    legs = ",".join(f"'{v}'" for v in WHICH_LEG)
    with sqlite3.connect(LEG_DB) as c:
        c.execute(f"""
            CREATE TABLE IF NOT EXISTS leg_annotations (
                fly         TEXT    NOT NULL,
                start       REAL    NOT NULL,
                end         REAL    NOT NULL,
                event       INTEGER,
                leg         TEXT,
                verdict     TEXT    CHECK (verdict IS NULL OR verdict IN ({verdicts})),
                which_leg   TEXT    CHECK (which_leg IS NULL OR which_leg IN ({legs})),
                notes       TEXT,
                reviewer    TEXT,
                reviewed_at TEXT    NOT NULL,
                PRIMARY KEY (fly, start, end)
            )""")
        columns = [r[1] for r in c.execute("PRAGMA table_info(leg_annotations)")]
        if "touches" not in columns:
            touches = ",".join(f"'{v}'" for v in TOUCHES)
            c.execute(f"ALTER TABLE leg_annotations ADD COLUMN touches TEXT CHECK (touches IS NULL OR touches IN ({touches}))")
        else:
            _allow_new_touches(c)
        if "touched_by_partner" not in columns:
            values = ",".join(f"'{v}'" for v in TOUCHED_BY_PARTNER)
            c.execute("ALTER TABLE leg_annotations ADD COLUMN touched_by_partner TEXT "
                      f"CHECK (touched_by_partner IS NULL OR touched_by_partner IN ({values}))")
        if "body_movement" not in columns:
            values = ",".join(f"'{v}'" for v in BODY_MOVEMENT)
            c.execute("ALTER TABLE leg_annotations ADD COLUMN body_movement TEXT "
                      f"CHECK (body_movement IS NULL OR body_movement IN ({values}))")


def _allow_new_touches(c):
    """SQLite cannot change a CHECK: rebuild the table when its touches column predates a value of TOUCHES (rows kept)"""
    sql = c.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='leg_annotations'").fetchone()[0]
    if all(f"'{v}'" in sql for v in TOUCHES):
        return
    start = sql.index("touches TEXT CHECK")
    end = sql.index("))", start) + 2
    touches = ",".join(f"'{v}'" for v in TOUCHES)
    new_sql = sql[:start] + f"touches TEXT CHECK (touches IS NULL OR touches IN ({touches}))" + sql[end:]
    columns = ",".join(r[1] for r in c.execute("PRAGMA table_info(leg_annotations)"))
    c.execute("BEGIN")
    c.execute(new_sql.replace("CREATE TABLE leg_annotations", "CREATE TABLE leg_annotations_new", 1))
    c.execute(f"INSERT INTO leg_annotations_new ({columns}) SELECT {columns} FROM leg_annotations")
    c.execute("DROP TABLE leg_annotations")
    c.execute("ALTER TABLE leg_annotations_new RENAME TO leg_annotations")
    c.execute("COMMIT")


def _annotations(flies=None):
    with sqlite3.connect(LEG_DB) as c:
        c.row_factory = sqlite3.Row
        if flies is None:
            rows = c.execute("SELECT * FROM leg_annotations").fetchall()
        else:
            flies = list(flies)
            rows = []
            for i in range(0, len(flies), 500):
                part = flies[i:i + 500]
                rows += c.execute(f"SELECT * FROM leg_annotations WHERE fly IN ({','.join('?' * len(part))})", part).fetchall()
    return {(r["fly"], *_key(r["start"], r["end"])): dict(r) for r in rows}


def _flag(df, column):
    if column not in df.columns:
        return pd.Series(False, index=df.index)
    return df[column].astype(str).str.lower() == "true"


def _select(df, which):
    """which: all, or any of clean, alone, immobile joined by _ (alone_immobile, clean_alone_immobile...)"""
    keep = pd.Series(True, index=df.index)
    tokens = set(which.split("_"))
    if "immobile" in tokens:
        keep &= df["immobile_s"].fillna(0) >= IMMOBILE_S
    if "alone" in tokens:
        keep &= _flag(df, "alone")
    if "clean" in tokens:
        keep &= _flag(df, "clean")
    return df.loc[keep]


def model_queue_path():
    return lab_paths.LEG_MODEL_QUEUE or os.path.join(LEG_MOVEMENTS_DIR, "model", "queue.csv")


def deg_missed_path():
    return lab_paths.LEG_DEG_MISSED_QUEUE or os.path.join(LEG_MOVEMENTS_DIR, "model", "deg_missed_queue.csv")


# ── deepethogram bouts missed by the detector (model/deg_missed_queue.csv) ──
DEG_EVENT_MIN = 900000                 # the queue's synthetic event ids start here; the detector numbers its events from 0
DEG_COLUMNS = ["deg_missed", "deg_note", "deg_reason", "deg_clip", "deg_first", "deg_last", "frame_start", "frame_end"]
_DEG_CLIP = re.compile(r"\(([^()]*)\)\s*$")
_DEG_FRAMES = re.compile(r"_(\d+)_(\d+)_\d+_\d+$")    # <experiment>_rejections_<first frame>_<last frame>_<n>_<id>
_DEG_PREFIX = re.compile(r"^\s*deepethogram bout missed:\s*", re.I)


def _read_deg_missed(path):
    q = pd.read_csv(path, dtype={"fly": str, "leg": str, "model": str}, keep_default_na=False, na_values={"start": [""],
                    "end": [""], "event": [""], "p_middle": [""]})
    for column in ("fly", "event", "start", "end"):
        if column not in q.columns:
            raise ValueError(f"{path}: no column {column}")
    q = q.assign(start=_number(q["start"]), end=_number(q["end"]), event=_number(q["event"]))
    q = q.loc[q["fly"].map(lambda f: bool(FLY_PATTERN.match(f))) & q["start"].notna() & q["end"].notna()
              & q["event"].notna()].copy()
    q["event"] = q["event"].astype(np.int64)
    note = q["model"].fillna("").astype(str) if "model" in q.columns else pd.Series("", index=q.index)
    q["leg"] = q["leg"].where(q["leg"] != "", None) if "leg" in q.columns else "both"
    q["p_middle"] = None           # empty in the file: never a number of the classifier
    q["deg_missed"] = True
    q["deg_note"] = note
    q["deg_clip"] = note.map(lambda t: (m.group(1) if (m := _DEG_CLIP.search(t)) else None))
    q["deg_reason"] = note.map(lambda t: _DEG_PREFIX.sub("", _DEG_CLIP.sub("", t)).strip() or None)
    # the deepethogram clip's frames (frame numbers since chunk 0, as /api/ethogram/<fly>/locate)
    frames = q["deg_clip"].map(lambda c: (m.groups() if c and (m := _DEG_FRAMES.search(c)) else (None, None)))
    q["deg_first"] = pd.array([None if f is None else int(f) for f, _ in frames], dtype="Int64")
    q["deg_last"] = pd.array([None if f is None else int(f) for _, f in frames], dtype="Int64")
    # the bout's own frames (frame numbers since chunk 0) when the file has them: the tab locates the bout with them
    for column in ("frame_start", "frame_end"):
        values = _number(q[column]) if column in q.columns else pd.Series(np.nan, index=q.index)
        q[column] = pd.array([None if pd.isna(v) else int(v) for v in values], dtype="Int64")
    return q[["fly", "event", "start", "end", "leg", "p_middle"] + DEG_COLUMNS].reset_index(drop=True)


def deg_missed_queue():
    """The deepethogram bouts the detector missed, in the order of the file, or None without file"""
    path = deg_missed_path()
    if not os.path.exists(path):
        return None
    return _read_cached(path, _read_deg_missed)


def is_deg_fly(fly):
    q = deg_missed_queue()
    return q is not None and bool((q["fly"] == fly).any())


def _model_queue():
    """The events to review next chosen by leg_movements_model.py (model/queue.csv: fly, event, ...), in the order of the file"""
    path = model_queue_path()
    if not os.path.exists(path):
        return None
    q = pd.read_csv(path, usecols=["fly", "event"]).reset_index().rename(columns={"index": "_order"})
    q = q.loc[pd.to_numeric(q["event"], errors="coerce").notna()].astype({"event": np.int64})
    # one merge with every fly's events (one per fly: 0.9 s for the 185 flies of movements.csv)
    return _all_events().merge(q, on=["fly", "event"]).sort_values("_order").drop(columns="_order").reset_index(drop=True)


def _movements():
    """model/movements.csv of leg_movements_per_fly.py (fly, event, p_middle, movement, near, partner), or None"""
    path = os.path.join(LEG_MOVEMENTS_DIR, "model", "movements.csv")
    if not os.path.exists(path):
        return None
    return _read_cached(path, lambda p: pd.read_csv(p, usecols=["fly", "event"] + MOVEMENT_COLUMNS))


def _movement_events(near):
    """The events counted as movements (near: True near another fly, False away, None all), with the detector's columns"""
    m = _movements()
    if m is None:
        return None
    m = m.loc[m["movement"].astype(str).str.lower() == "true"]
    if near is not None:
        m = m.loc[(m["near"].astype(str).str.lower() == "true") == near]
    keys = m[["fly", "event"]].drop_duplicates()
    return _all_events().merge(keys, on=["fly", "event"]).sort_values(["fly", "event"]).reset_index(drop=True)


def _with_movements(df):
    """The columns of movements.csv for the events in it (None for the others, and for the deepethogram bouts, whose synthetic
    event ids are not the detector's)"""
    m = _movements()
    if m is None or df.empty:
        return df.assign(**{c: None for c in MOVEMENT_COLUMNS})
    synthetic = _synthetic(df)
    if synthetic.all():
        return df.assign(**{c: None for c in MOVEMENT_COLUMNS})
    out = df.drop(columns=MOVEMENT_COLUMNS, errors="ignore").merge(m, on=["fly", "event"], how="left")
    out = out.astype({c: object for c in MOVEMENT_COLUMNS})
    out.loc[_synthetic(out).to_numpy(), MOVEMENT_COLUMNS] = None
    return out


def _synthetic(df):
    """Rows of the deepethogram queue (deg_missed), never matched to a detector event by their id"""
    if "deg_missed" in df.columns:
        return df["deg_missed"].fillna(False).astype(bool).reset_index(drop=True)
    return pd.Series(False, index=range(len(df)))


# ── the classifier's predictions (model/gui_predictions.csv) ──
PREDICTION_COLUMNS = ["p_middle", "rejection_call", "p_touch", "touch_call", "side_call", "middle_threshold", "touch_threshold",
                      "oof", "model_version", "p_partner_touch", "partner_touch_call", "partner_touch_threshold", "detector"]
# Every threshold comes from the file's columns (middle_threshold, touch_threshold, partner_touch_threshold; the models are
# retrained with new ones: 2026-12-16 touch 0.35, partner touch 0.52). This is only the last resort for older files that give
# p_partner_touch without a partner_touch_threshold column (the partner model of 2026-12-01 used 0.4): the threshold shown for
# them, and the call derived when they lack the partner_touch_call column too. Never applied over a call or threshold the file gives.
PARTNER_TOUCH_THRESHOLD_FALLBACK = 0.4
DIFFICULT_BAND = 0.15        # difficult: p_middle within this of middle_threshold, or p_touch within this of touch_threshold
DISAGREE_KINDS = ("rejection", "touch", "side")
TOUCH_REVIEW = {"yes": True, "graze": True, "no": False}       # touches -> the leg touches the other fly (no_partner: no comparison)
_PREDICTIONS = {"stamp": None, "df": None, "error": None}


def predictions_path():
    return lab_paths.LEG_GUI_PREDICTIONS or os.path.join(LEG_MOVEMENTS_DIR, "model", "gui_predictions.csv")


def _number(series):
    return pd.to_numeric(series, errors="coerce")


def _read_predictions(path):
    df = pd.read_csv(path, dtype={"fly": str, "side_call": str, "model_version": str, "detector": str})
    missing = [c for c in ("fly", "start", "end", "p_middle") if c not in df.columns]
    if missing:
        raise ValueError(f"{os.path.basename(path)} lacks the columns {missing}")
    derive_partner = "p_partner_touch" in df.columns and "partner_touch_call" not in df.columns
    df.attrs["partner_threshold_column"] = "partner_touch_threshold" in df.columns
    df.attrs["partner_columns"] = "p_partner_touch" in df.columns
    for c in PREDICTION_COLUMNS + ["event"]:
        if c not in df.columns:
            df[c] = np.nan
    for c in ["start", "end", "event", "p_middle", "rejection_call", "p_touch", "touch_call", "middle_threshold", "touch_threshold",
              "oof", "p_partner_touch", "partner_touch_call", "partner_touch_threshold"]:
        df[c] = _number(df[c])
    if df.attrs["partner_columns"]:
        # a row with p_partner_touch but no threshold of its own: the file's (another row's), else the old model's
        has = df["p_partner_touch"].notna() & df["partner_touch_threshold"].isna()
        given = df["partner_touch_threshold"].dropna()
        df.loc[has, "partner_touch_threshold"] = float(given.iloc[0]) if len(given) else PARTNER_TOUCH_THRESHOLD_FALLBACK
    if derive_partner:
        has = df["p_partner_touch"].notna()
        df.loc[has, "partner_touch_call"] = (df.loc[has, "p_partner_touch"] >=
                                             df.loc[has, "partner_touch_threshold"]).astype(float)
    # the file gives the calls; derive them only when a row has none, from the row's own threshold
    calls = df["rejection_call"].isna() & df["middle_threshold"].notna()
    df.loc[calls, "rejection_call"] = (df.loc[calls, "p_middle"] >= df.loc[calls, "middle_threshold"]).astype(float)
    df["side_call"] = df["side_call"].where(df["side_call"].isin(WHICH_LEG))
    df["detector"] = df["detector"].where(df["detector"].isin(DETECTORS))
    df["_s"], df["_e"] = _rounded(df["start"]), _rounded(df["end"])     # as _key: the reviews' keys
    attrs = dict(df.attrs)
    df = df.drop_duplicates(["fly", "_s", "_e"], keep="last").set_index(["fly", "_s", "_e"])
    df.attrs.update(attrs)
    return df


def predictions():
    """(DataFrame indexed by fly and the event's start and end rounded to ms as leg_annotations.db, or None; error or None).
    Read again whenever the file's mtime or size changes; a file being rewritten that cannot be read keeps the last good copy."""
    path = predictions_path()
    try:
        st = os.stat(path)
    except OSError:
        _PREDICTIONS.update(stamp=None, df=None, error=None)
        return None, None
    stamp = (path, st.st_mtime_ns, st.st_size)
    with _LOCK:
        if _PREDICTIONS["stamp"] == stamp:
            return _PREDICTIONS["df"], _PREDICTIONS["error"]
    try:
        df = _read_predictions(path)
        arrays = {c: df[c].to_numpy() for c in PREDICTION_COLUMNS + ["event"]}
        with _LOCK:
            _PREDICTIONS.update(stamp=stamp, df=df, arrays=arrays, error=None)
    except Exception as e:          # noqa: BLE001  half-written or wrong format
        with _LOCK:
            _PREDICTIONS.update(stamp=stamp, error=f"cannot read {path}: {e}")
    return _PREDICTIONS["df"], _PREDICTIONS["error"]


def _value(v):
    if v is None or (isinstance(v, float) and not np.isfinite(v)) or v is pd.NA:
        return None
    if isinstance(v, (np.floating, float)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def _prediction_record(row):
    """One row of gui_predictions.csv as the client gets it"""
    p = {c: _value(row.get(c)) for c in PREDICTION_COLUMNS}
    for c in ("rejection_call", "touch_call", "oof", "partner_touch_call"):
        if p[c] is not None:
            p[c] = int(p[c])
    if p["touch_call"] is not None and (p["rejection_call"] != 1 or p["p_touch"] is None):
        p["touch_call"] = None          # touch is only called for rejections with a score
    if p["touch_call"] is None and p["rejection_call"] == 1 and p["p_touch"] is not None and p["touch_threshold"] is not None:
        p["touch_call"] = int(p["p_touch"] >= p["touch_threshold"])
    p["event"] = _value(row.get("event"))
    # partner_touch_threshold: the row's, filled by _read_predictions for rows with p_partner_touch (None without partner model)
    return p


def _margin(p, threshold):
    """How sure the call is, 0 (at the threshold) to 1 (at 0 or 1): the distance from the threshold over the room on that side, so
    calls with different thresholds compare"""
    if p is None or threshold is None:
        return None
    room = (1 - threshold) if p >= threshold else threshold
    return abs(p - threshold) / room if room > 0 else 0.0


def compare_predictions(prediction, review, written_at=None):
    """Does the review (a leg_annotations row: verdict, which_leg, touches; or None) agree with each call of the prediction?
    {rejection, touch, side: True agree / False disagree / None not compared, disagree: kinds that disagree, margins: how sure the
    model was of each call (_margin; side has no probability of its own: the rejection call's, as the side is only meaningful
    for a rejection), confidence: the largest margin of the disagreeing calls}.
    rejection: verdict middle = rejection, any other verdict = not; unsure or no verdict: not compared.
    touch: only when the verdict is middle and the model made a touch call; touches yes / graze = touch, no = no touch.
    side: which_leg vs side_call, when both are given.
    in_sample: oof 0 for a review older than the predictions file (written_at, ISO UTC as reviewed_at): the model trained on it, so a
    disagreement means less; an event reviewed after the file was written has oof 0 too, but the model never saw it."""
    out = {"rejection": None, "touch": None, "side": None, "disagree": [], "margins": {}, "confidence": None, "in_sample": False}
    if not prediction or not review:
        return out
    verdict = review.get("verdict")
    if verdict and verdict != "unsure" and prediction.get("rejection_call") is not None:
        out["rejection"] = (verdict == "middle") == (prediction["rejection_call"] == 1)
    touched = TOUCH_REVIEW.get(review.get("touches"))
    if verdict == "middle" and touched is not None and prediction.get("touch_call") is not None:
        out["touch"] = touched == (prediction["touch_call"] == 1)
    if review.get("which_leg") and prediction.get("side_call"):
        out["side"] = review["which_leg"] == prediction["side_call"]
    out["disagree"] = [k for k in DISAGREE_KINDS if out[k] is False]
    rejection = _margin(prediction.get("p_middle"), prediction.get("middle_threshold"))
    margins = {"rejection": rejection, "side": rejection,
               "touch": _margin(prediction.get("p_touch"), prediction.get("touch_threshold"))}
    out["margins"] = {k: None if v is None else round(v, 4) for k, v in margins.items()}
    known = [margins[k] for k in out["disagree"] if margins[k] is not None]
    out["confidence"] = round(max(known), 4) if known else None
    reviewed_at = review.get("reviewed_at")
    out["in_sample"] = bool(prediction.get("oof") == 0 and verdict and reviewed_at and written_at and reviewed_at < written_at)
    return out


def predictions_written_at():
    """When the predictions file read was written (ISO, UTC: comparable with reviewed_at), or None"""
    stamp = _PREDICTIONS["stamp"]
    return datetime.datetime.utcfromtimestamp(stamp[1] / 1e9).isoformat() if stamp else None


def is_difficult(prediction):
    """The model is unsure: p_middle within DIFFICULT_BAND of middle_threshold, or a rejection whose p_touch is within it of
    touch_threshold"""
    if not prediction:
        return False
    p, t = prediction.get("p_middle"), prediction.get("middle_threshold")
    if p is not None and t is not None and abs(p - t) <= DIFFICULT_BAND + 1e-9:
        return True
    pt, tt = prediction.get("p_touch"), prediction.get("touch_threshold")
    return prediction.get("rejection_call") == 1 and pt is not None and tt is not None and abs(pt - tt) <= DIFFICULT_BAND + 1e-9


def predictions_of(flies, starts, ends):
    """The prediction records of many events at once (None where the file has none): one get_indexer on the file's index instead
    of a .loc per event (~0.8 ms each: 1.2 s for the 1400 events of a sample)"""
    n = len(flies)
    preds, _ = predictions()
    if preds is None or not n:
        return [None] * n
    arrays = _PREDICTIONS.get("arrays")
    keys = pd.MultiIndex.from_arrays([list(flies), _rounded(starts), _rounded(ends)])
    positions = preds.index.get_indexer(keys)
    names = PREDICTION_COLUMNS + ["event"]
    return [None if i < 0 else _prediction_record({c: arrays[c][i] for c in names}) for i in positions]


def _prediction_of(preds, fly, start, end):
    if preds is None:
        return None
    try:
        row = preds.loc[(fly, *_key(start, end))]
    except KeyError:
        return None
    return _prediction_record(row)


def _events_of(keys):
    """The detector's rows of the events {(fly, start, end) rounded to ms} that are still in its tables, with fly (one merge with
    the table of every fly)"""
    keys = pd.DataFrame(list(keys), columns=["fly", "_s", "_e"]).drop_duplicates()
    if keys.empty:
        return _with_keys(pd.DataFrame(columns=["fly"] + EVENT_COLUMNS + ["detector"]))
    return _all_events().merge(keys, on=["fly", "_s", "_e"], how="inner").reset_index(drop=True)


def disagreement_events(kind="any", flies=None):
    """Reviewed events where the review disagrees with a call of the model (kind: any, rejection, touch or side), the model's
    most confident first (any: the largest margin of the disagreeing calls; a kind: that call's margin); None without
    predictions file"""
    preds, _ = predictions()
    if preds is None:
        return None
    reviews = _annotations(flies if flies is not None else preds.index.get_level_values(0).unique())
    scored = {}      # (fly, start, end) -> how sure the model was of the disagreeing call
    for key, review in reviews.items():
        c = compare_predictions(_prediction_of(preds, *key), review)
        if c["disagree"] and (kind == "any" or kind in c["disagree"]):
            confidence = c["confidence"] if kind == "any" else c["margins"].get(kind)
            scored[key] = confidence if confidence is not None else -1
    df = _events_of(scored)
    if df.empty:
        return df
    df["_conf"] = [scored[(f, *_key(s, e))] for f, s, e in zip(df["fly"], df["start"], df["end"])]
    return df.sort_values(["_conf", "fly", "start"], ascending=[False, True, True], kind="mergesort").drop(columns="_conf") \
             .reset_index(drop=True)


_DIFFICULT = {"stamp": None, "df": None}


def difficult_events():
    """Every event the model is unsure of (is_difficult), reviewed or not; None without predictions file. Made again only when the
    predictions file or the events folder changed (15,937 of 212,671 events on 2026-12-17; ~1 s)"""
    preds, _ = predictions()
    if preds is None:
        return None
    stamp = (_PREDICTIONS["stamp"], _events_stamp())
    with _LOCK:
        if _DIFFICULT["stamp"] == stamp:
            return _DIFFICULT["df"]
    band = DIFFICULT_BAND + 1e-9      # as is_difficult, on the whole table at once
    unsure = (preds["p_middle"] - preds["middle_threshold"]).abs() <= band
    touch = (preds["rejection_call"] == 1) & ((preds["p_touch"] - preds["touch_threshold"]).abs() <= band)
    df = _events_of(preds.index[(unsure | touch).fillna(False).to_numpy()]).sort_values(["fly", "event"]) \
        .reset_index(drop=True)
    with _LOCK:
        _DIFFICULT.update(stamp=stamp, df=df)
    return df


def predictions_info():
    preds, error = predictions()
    info = {"path": predictions_path(), "available": preds is not None, "error": error, "difficult_band": DIFFICULT_BAND,
            "kinds": list(DISAGREE_KINDS)}
    if preds is not None:
        versions = [v for v in preds["model_version"].dropna().unique().tolist()]
        info.update(n=int(len(preds)), model_versions=versions,
                    middle_threshold=_value(preds["middle_threshold"].dropna().iloc[0]) if preds["middle_threshold"].notna().any() else None,
                    touch_threshold=_value(preds["touch_threshold"].dropna().iloc[0]) if preds["touch_threshold"].notna().any() else None,
                    partner_touch_threshold=_value(preds["partner_touch_threshold"].dropna().iloc[0])
                    if preds["partner_touch_threshold"].notna().any() else None,
                    # True: the file has p_partner_touch without partner_touch_threshold (the fallback is shown / used)
                    partner_touch_threshold_assumed=bool(preds.attrs.get("partner_columns")
                                                         and not preds.attrs.get("partner_threshold_column")),
                    mtime=datetime.datetime.fromtimestamp(_PREDICTIONS["stamp"][1] / 1e9).isoformat(timespec="seconds"))
    return info


# ── pose contact around each event (model/contact_timing.csv of contact_timing.py; optional) ──
# Frames with a pose contact in [start - 2 s, start), [start, end] and (end, end + 2 s]: the focal fly's moving leg on another fly
# (leg_contact_*) and another fly on the focal fly (partner_contact_*). "yes" from CONTACT_MIN_FRAMES frames on.
CONTACT_WINDOWS = ("before", "during", "after")
CONTACT_KINDS = ("leg", "partner")
CONTACT_MIN_FRAMES = 2
_CONTACTS = {"stamp": None, "df": None, "error": None}


def contact_timing_path():
    return lab_paths.LEG_CONTACT_TIMING or os.path.join(LEG_MOVEMENTS_DIR, "model", "contact_timing.csv")


def _read_contacts(path):
    df = pd.read_csv(path, dtype={"fly": str})
    if not {"fly", "event"} <= set(df.columns):
        raise ValueError(f"{os.path.basename(path)} lacks the columns fly / event")
    for kind in CONTACT_KINDS:
        for w in CONTACT_WINDOWS:
            c = f"{kind}_contact_{w}"
            df[c] = _number(df[c]) if c in df.columns else np.nan
    df["event"] = _number(df["event"])
    df = df.dropna(subset=["event"]).astype({"event": int}).drop_duplicates(["fly", "event"], keep="last")
    return df.set_index(["fly", "event"])


def contacts():
    """(DataFrame of contact_timing.csv indexed by fly and event, or None; error or None): read again when the file changes (it
    may still be being written: a file that cannot be read keeps the last good copy, with the error)"""
    path = contact_timing_path()
    try:
        st = os.stat(path)
    except OSError:
        _CONTACTS.update(stamp=None, df=None, error=None)
        return None, None
    stamp = (path, st.st_mtime_ns, st.st_size)
    if _CONTACTS["stamp"] != stamp:
        try:
            _CONTACTS.update(stamp=stamp, df=_read_contacts(path), error=None)
        except Exception as e:          # noqa: BLE001  half-written or wrong format
            _CONTACTS.update(stamp=stamp, error=f"cannot read {path}: {e}")
    return _CONTACTS["df"], _CONTACTS["error"]


def contact_record(row):
    """{leg: {before, during, after}, partner: {...}}: each {frames, yes} (yes = frames >= CONTACT_MIN_FRAMES), None when the
    column or value is missing"""
    out = {}
    for kind in CONTACT_KINDS:
        out[kind] = {}
        for w in CONTACT_WINDOWS:
            v = _value(row.get(f"{kind}_contact_{w}")) if row is not None else None
            out[kind][w] = None if v is None else {"frames": int(v), "yes": bool(v >= CONTACT_MIN_FRAMES)}
    return out


def fly_keypoints(fly):
    """Every leg event of a fly for the Ethograms tab: the detector's events and the events of the predictions file (the
    classifier's population: scored), joined on start / end rounded to ms, in time order, each with its prediction, pose contact
    (contact_timing.csv) and review (leg_annotations.db)"""
    detector = fly_events(fly) if os.path.exists(_events_path(fly)) else _with_keys(pd.DataFrame(columns=EVENT_COLUMNS))
    rows = {}
    for r in _records(detector[[c for c in EVENT_COLUMNS + ["detector", "_s", "_e"] if c in detector.columns]]):
        # detector: in the detector's table (True) or only in the predictions file; detector_version: v1 / v2 (None: not said)
        rows[(r["_s"], r["_e"])] = {"event": r.get("event"), "start": float(r["start"]), "end": float(r["end"]),
                                    "leg": r.get("leg"), "strokes": _value(r.get("strokes")), "detector": True,
                                    "detector_version": r.get("detector")}
    preds, _ = predictions()
    if preds is not None and fly in preds.index.get_level_values(0):
        part = preds.xs(fly, level=0, drop_level=False)
        for (_, s, e), row in zip(part.index, part.to_dict("records")):
            entry = rows.setdefault((s, e), {"event": _value(row.get("event")), "start": float(row["start"]),
                                             "end": float(row["end"]), "leg": None, "strokes": None, "detector": False,
                                             "detector_version": None})
            entry["prediction"] = _prediction_record(row)
            if not entry.get("detector_version"):
                entry["detector_version"] = entry["prediction"].get("detector")
    cont, _ = contacts()
    reviews = _annotations([fly])
    out = []
    for key in sorted(rows):
        r = rows[key]
        p = r.setdefault("prediction", None)
        r["scored"] = p is not None
        event = r["event"] if r["event"] is not None else (p or {}).get("event")
        r["event"] = None if event is None else int(event)
        row = None
        if cont is not None and r["event"] is not None:
            try:
                row = cont.loc[(fly, r["event"])]
            except KeyError:
                row = None
        r["contact"] = contact_record(row) if row is not None else None
        a = reviews.get((fly, *key))
        r["review"] = None if not a else {k: a.get(k) for k in REVIEW_FIELDS + ("reviewer", "reviewed_at")}
        out.append(r)
    return out


def _records(df):
    df = df.astype(object).where(pd.notna(df), None)
    return df.to_dict("records")


def _reviewed_at(df):
    """reviewed_at of each row of df (fly, start, end) in leg_annotations.db, None where not reviewed: one merge, not a _key per
    row (212,671 rows: 0.6 s)"""
    df = _with_keys(df)
    done = _annotations(df["fly"].unique())
    if not done:
        return np.full(len(df), None, dtype=object)
    ann = pd.DataFrame([(f, s, e, a.get("reviewed_at")) for (f, s, e), a in done.items()], columns=["fly", "_s", "_e", "_at"])
    return df[["fly", "_s", "_e"]].merge(ann, on=["fly", "_s", "_e"], how="left")["_at"].to_numpy(dtype=object)


def read_trace(fly):
    """traces/<fly>.feather, the last TRACE_CACHE_FLIES flies kept in memory (read again when the file changes)"""
    path = _traces_path(fly)
    mtime = os.path.getmtime(path)
    with _LOCK:
        hit = _TRACES.get(path)
        if hit and hit[0] == mtime:
            _TRACES.move_to_end(path)
            return hit[1]
    df = pd.read_feather(path)
    with _LOCK:
        _TRACES[path] = (mtime, df)
        _TRACES.move_to_end(path)
        while len(_TRACES) > TRACE_CACHE_FLIES:
            _TRACES.popitem(last=False)
    return df


def _round_floats(v, digits=4):
    return round(v, digits) if isinstance(v, float) and np.isfinite(v) else v


def _plain(v):
    """numpy scalars and pandas' NA for json.dumps"""
    if v is pd.NA or v is pd.NaT:
        return None
    if isinstance(v, np.generic):
        return _value(v.item())
    raise TypeError(f"not JSON serializable: {type(v)}")


def json_answer(payload):
    """JSON of payload, gzip when the browser takes it and it is large (16 MB for 15,937 events, ~2 MB gzip)"""
    body = json.dumps(payload, separators=(",", ":"), default=_plain).encode()
    if len(body) >= GZIP_MIN_BYTES and "gzip" in (request.headers.get("Accept-Encoding") or ""):
        r = Response(gzip.compress(body, compresslevel=5), mimetype="application/json")
        r.headers["Content-Encoding"] = "gzip"
        r.headers["Vary"] = "Accept-Encoding"
        return r
    return Response(body, mimetype="application/json")


def _reviewer():
    return session.get("user") or username() or "anonymous"


def _comparison(fly, start, end, review):
    """compare_predictions of an event just saved (None without prediction), so the tab's marks follow the save"""
    prediction = _prediction_of(predictions()[0], fly, start, end)
    return compare_predictions(prediction, review, predictions_written_at()) if prediction else None


def register_leg_validation(app):
    """Attach the /api/legs/* routes to the Flask `app`."""
    _init_db()

    def _check(fly, deg=False):
        if not fly or not FLY_PATTERN.match(fly):
            return jsonify({"error": f"invalid fly id {fly}"}), 400
        if not os.path.exists(_events_path(fly)) and not (deg and is_deg_fly(fly)):
            return jsonify({"error": f"no leg movement events for {fly} in {LEG_MOVEMENTS_DIR}/events"}), 404
        return None

    @app.route("/api/legs/flies", methods=["GET"])
    def legs_flies():
        """Flies with detector output: events, events while immobile, reviewed events, whether the fly has a movie."""
        flies = all_flies()
        reviewed = {}
        for (fly, _, _), row in _annotations().items():
            if row["verdict"]:
                reviewed[fly] = reviewed.get(fly, 0) + 1
        out = []
        counts = fly_counts()
        for fly in flies:
            n, immobile, versions = counts.get(fly, (0, 0, {}))
            out.append({"fly": fly, "events": n, "immobile": immobile, "reviewed": reviewed.get(fly, 0),
                        "has_movie": has_movie(fly), "has_traces": os.path.exists(_traces_path(fly)), "by_detector": versions})
        return jsonify({"directory": LEG_MOVEMENTS_DIR, "database": LEG_DB, "verdicts": VERDICTS,
                        "immobile_s": IMMOBILE_S, "detectors": DETECTORS, "flies": out})

    @app.route("/api/legs/events", methods=["GET"])
    def legs_events():
        """The events to review, with their verdicts.
        ?fly=<fly>: every event of the fly, in time order; or ?sample=N[&seed=S]: the events already reviewed (in the order they
        were reviewed), then N events not reviewed yet, in a random order of the events of every fly (with a movie or not:
        has_movie says) that depends only on the seed and the selection, so a review can be continued later. &which=all, or
        clean, alone, immobile joined by _ (_select). &detector=v1|v2: only that detector's events (not for deg_missed)."""
        which = request.args.get("which", "all")
        fly = request.args.get("fly")
        detector = request.args.get("detector") or None
        if detector is not None and detector not in DETECTORS:
            return jsonify({"error": f"detector must be one of {DETECTORS}"}), 400
        if which == "deg_missed":
            df = deg_missed_queue()
            if df is None:
                return jsonify({"error": f"no {deg_missed_path()}: the queue of deepethogram bouts missed by the detector"}), 404
            if fly:
                err = _check(fly, deg=True)
                if err:
                    return err
                df = df.loc[df["fly"] == fly].sort_values("start")
        elif fly:
            err = _check(fly)
            if err:
                return err
            df = _by_detector(_select(fly_events(fly), which).assign(fly=fly), detector).sort_values("start")
        else:
            n = request.args.get("sample", type=int)
            if not n:
                return jsonify({"error": "pass ?fly= or ?sample="}), 400
            seed = request.args.get("seed", default=0, type=int)
        if which in ("disagreements", "difficult") and predictions()[0] is None:
            return jsonify({"error": f"no predictions of the classifier ({predictions_path()}): " +
                                     (predictions()[1] or "the file is not there yet")}), 404
        if which == "disagreements":
            # reviewed events the model disagrees with, its most confident first (not sampled: every one of them)
            kind = request.args.get("disagree", "any")
            if kind != "any" and kind not in DISAGREE_KINDS:
                return jsonify({"error": f"disagree must be any or one of {DISAGREE_KINDS}"}), 400
            df = _by_detector(disagreement_events(kind, flies=[fly] if fly else None), detector)
        elif which == "deg_missed":
            pass       # the whole file in its order (not sampled), as the model's queue
        elif fly and which == "difficult":
            df = difficult_events()
            df = _by_detector(df.loc[df["fly"] == fly], detector).sort_values("start")
        elif not fly and which == "model":
            # the review queue of leg_movements_model.py (events where its classifier is least sure, or high-scoring events during
            # contacts), in the order of the file
            df = _model_queue()
            if df is None:
                return jsonify({"error": "no model/queue.csv in LEG_MOVEMENTS_DIR: run leg_movements_model.py"}), 404
            df = _by_detector(df, detector)
        elif not fly:
            if which == "difficult":
                # events the model is unsure of, sampled as the other selections (same seed = same queue)
                df = difficult_events()
                if df.empty:
                    return jsonify([])
            elif which in MOVEMENT_SELECTIONS:
                # the movements counted by leg_movements_per_fly.py
                df = _movement_events(MOVEMENT_SELECTIONS[which])
                if df is None:
                    return jsonify({"error": "no model/movements.csv in LEG_MOVEMENTS_DIR: run leg_movements_per_fly.py"}), 404
                if df.empty:
                    return jsonify([])
            else:
                # every fly with events, movie or not: the queue must not change when movies are deleted or remade
                df = _select(_all_events(), which)
                if df.empty:
                    return jsonify([])
            # the detector filter before the shuffle: the queue of a seed is the same each time for the same filter
            df = _by_detector(df, detector)
            df = df.sample(frac=1, random_state=seed)
            reviewed_at = pd.Series(_reviewed_at(df), index=df.index)
            done = reviewed_at.notna()
            df = pd.concat([df.loc[done].assign(_at=reviewed_at[done]).sort_values("_at").drop(columns="_at"),
                            df.loc[~done].head(n)])
        notes = _annotations(df["fly"].unique())
        df = _with_movements(df[["fly"] + [c for c in EVENT_COLUMNS + ["detector"] + DEG_COLUMNS if c in df.columns]]
                             .reset_index(drop=True))
        rows = _records(df)
        movies = {f: has_movie(f) for f in df["fly"].unique()}
        written_at = predictions_written_at()
        deg = [bool(r.get("deg_missed")) for r in rows]
        found = predictions_of([r["fly"] for r in rows], [r["start"] for r in rows], [r["end"] for r in rows])
        for r, is_deg, prediction in zip(rows, deg, found):
            a = notes.get((r["fly"], *_key(r["start"], r["end"])), {})
            if is_deg:
                r["p_middle"] = None
                prediction = None
            for c in ("amplitude", "strokes_per_s", "thorax_displacement", "tip_score", "jump_fraction", "p_middle"):
                if c in r:
                    r[c] = _round_floats(r[c])
            version = r.pop("detector", None) or (prediction or {}).get("detector")
            r.update(deg_missed=is_deg, verdict=a.get("verdict"), which_leg=a.get("which_leg"), touches=a.get("touches"),
                     touched_by_partner=a.get("touched_by_partner"), body_movement=a.get("body_movement"),
                     notes=a.get("notes") or "",
                     reviewer=a.get("reviewer"), reviewed_at=a.get("reviewed_at"), has_movie=movies[r["fly"]],
                     detector_version=None if is_deg else version, prediction=prediction,
                     # compared only with a review (None otherwise: the client reads it as nothing compared)
                     compare=compare_predictions(prediction, a, written_at) if prediction and a else None)
        return json_answer(rows)

    @app.route("/api/legs/predictions", methods=["GET"])
    def legs_predictions():
        """About the classifier's predictions file: path, available, error, n, model_versions, thresholds, mtime."""
        return jsonify(predictions_info())

    @app.route("/api/legs/keypoints", methods=["GET"])
    def legs_keypoints():
        """Every leg event of ?fly= with its prediction, pose contact and review (fly_keypoints): the Ethograms tab's leg events.
        A fly without detector output nor predictions answers an empty list (200), so the tab simply shows none."""
        fly = request.args.get("fly")
        if not fly or not FLY_PATTERN.match(fly):
            return jsonify({"error": f"invalid fly id {fly}"}), 400
        _, contact_error = contacts()
        info = predictions_info()
        return jsonify({
            "fly": fly, "events": fly_keypoints(fly), "predictions": info,
            "contacts": {"path": contact_timing_path(), "available": _CONTACTS["df"] is not None, "error": contact_error,
                         "min_frames": CONTACT_MIN_FRAMES, "window_s": 2},
            "partner_touch_threshold": info.get("partner_touch_threshold"), "has_movie": has_movie(fly)})

    @app.route("/api/legs/trace", methods=["GET"])
    def legs_trace():
        """Trace of one event (?fly=&event=): t, speed, and per leg its distance from rest and stroke flags, as lists."""
        fly = request.args.get("fly")
        err = _check(fly)
        if err:
            return err
        event = request.args.get("event", type=int)
        if event is not None and event >= DEG_EVENT_MIN:
            return jsonify({"error": f"event {event} is a deepethogram bout the detector missed: it has no trace"}), 404
        path = _traces_path(fly)
        if not os.path.exists(path):
            return jsonify({"error": f"no traces for {fly}: rerun the detector (leg_movements.py) to write {path}"}), 404
        df = read_trace(fly)
        df = df.loc[df["event"].to_numpy() == event].sort_values("t")
        if df.empty:
            return jsonify({"error": f"no trace for event {event} of {fly}"}), 404
        out = {"t": df["t"].round(4).tolist(), "speed": df["speed"].astype(float).round(4).tolist()}
        for leg in LEGS:
            out[leg] = [None if not np.isfinite(v) else round(float(v), 4) for v in df[leg]]
            out[f"stroke_{leg}"] = df[f"stroke_{leg}"].astype(int).tolist()
        return jsonify(out)

    @app.route("/api/legs/annotate", methods=["POST"])
    def legs_annotate():
        """{fly, event, start, end, leg, verdict, which_leg, touches, touched_by_partner, body_movement, notes}: saves the review
        of an event; all of verdict, which_leg, touches, touched_by_partner, body_movement and notes empty deletes it."""
        d = request.get_json(force=True)
        need = ("fly", "start", "end")
        if not all(k in d for k in need):
            return jsonify({"error": f"need {need}"}), 400
        err = _check(d["fly"], deg=True)
        if err:
            return err
        verdict, which_leg, notes = d.get("verdict") or None, d.get("which_leg") or None, (d.get("notes") or "").strip() or None
        touches = d.get("touches") or None
        if touches is not None and touches not in TOUCHES:
            return jsonify({"error": f"touches must be one of {TOUCHES}"}), 400
        touched_by_partner = d.get("touched_by_partner") or None
        if touched_by_partner is not None and touched_by_partner not in TOUCHED_BY_PARTNER:
            return jsonify({"error": f"touched_by_partner must be one of {TOUCHED_BY_PARTNER}"}), 400
        body_movement = d.get("body_movement") or None
        if body_movement is not None and body_movement not in BODY_MOVEMENT:
            return jsonify({"error": f"body_movement must be one of {BODY_MOVEMENT}"}), 400
        if verdict is not None and verdict not in VERDICTS:
            return jsonify({"error": f"verdict must be one of {VERDICTS}"}), 400
        if which_leg is not None and which_leg not in WHICH_LEG:
            return jsonify({"error": f"which_leg must be one of {WHICH_LEG}"}), 400
        start, end = _key(d["start"], d["end"])
        with sqlite3.connect(LEG_DB) as c:
            if all(v is None for v in (verdict, which_leg, touches, touched_by_partner, body_movement, notes)):
                c.execute("DELETE FROM leg_annotations WHERE fly=? AND start=? AND end=?", (d["fly"], start, end))
                return jsonify({"ok": True, "deleted": True, "compare": _comparison(d["fly"], start, end, None)})
            c.execute("""
                INSERT INTO leg_annotations (fly, start, end, event, leg, verdict, which_leg, touches, touched_by_partner,
                                             body_movement, notes, reviewer, reviewed_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(fly, start, end) DO UPDATE SET event=excluded.event, leg=excluded.leg, verdict=excluded.verdict,
                    which_leg=excluded.which_leg, touches=excluded.touches,
                    touched_by_partner=excluded.touched_by_partner, body_movement=excluded.body_movement, notes=excluded.notes,
                    reviewer=excluded.reviewer,
                    reviewed_at=excluded.reviewed_at
            """, (d["fly"], start, end, d.get("event"), d.get("leg"), verdict, which_leg, touches, touched_by_partner,
                  body_movement, notes, _reviewer(),
                  datetime.datetime.utcnow().isoformat()))
        review = {"verdict": verdict, "which_leg": which_leg, "touches": touches}
        return jsonify({"ok": True, "reviewer": _reviewer(), "compare": _comparison(d["fly"], start, end, review)})

    @app.route("/api/legs/export", methods=["GET"])
    def legs_export():
        """Every review as CSV, with the detector's columns of the event (empty if the event is no longer in its output)."""
        notes = pd.DataFrame(list(_annotations().values()))
        if notes.empty:
            notes = pd.DataFrame(columns=["fly", "start", "end", "event", "leg", "verdict", "which_leg", "notes", "reviewer",
                                          "reviewed_at", "touches", "touched_by_partner", "body_movement"])
        detector = []
        for fly in notes["fly"].unique():
            if os.path.exists(_events_path(fly)):
                ev = fly_events(fly).drop(columns=["event", "leg", "_s", "_e"], errors="ignore").assign(fly=fly)
                ev["start"], ev["end"] = ev["start"].round(3), ev["end"].round(3)
                detector.append(ev)
        if detector:
            notes = notes.merge(pd.concat(detector, ignore_index=True), on=["fly", "start", "end"], how="left")
        buffer = io.StringIO()
        notes.sort_values(["fly", "start"]).to_csv(buffer, index=False)
        return Response(buffer.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=leg_annotations.csv"})
