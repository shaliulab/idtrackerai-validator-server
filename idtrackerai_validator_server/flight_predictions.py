"""
flight_predictions.py  —  the flight classifier's calls on the Ethograms tab's "Flight" lane (next to the Leg events lane).

$FLIGHT_PREDICTIONS (lab_paths; default model/predictions_all12X.csv in $FLIGHT_DIR, written by the modelling scripts) has one row
per flight candidate of the candidate finder (the Flight tab's candidates/<fly>.csv): fly, start, end (s since ZT0: the pose's t, the
convention of the leg events' gui_predictions.csv, so the client maps them to movie time with the same ztClock as the leg events),
type (candidate type), p_airborne, p_rest, p_tumbling, call (airborne = flight or jump, tumbling = slips while climbing the glass,
rest = not a flight event), model_version. 67,544 rows of 114 flies on 2026-12-18 (54,214 rest, 11,863 tumbling, 1,467 airborne).

The file is read once per change of its mtime / size (a half-written file keeps the last good copy, with `error`) and split per
fly then (`_STATE["by_fly"]`: fly -> table sorted by start), so a request is one dict lookup plus the fly's reviews; nothing is read
at start. The Flight tab's reviews (flight_annotations.db, flight_validation.FLIGHT_DB) are joined on fly + start + end rounded to
ms, as everywhere: `review` {verdict, displaced, partner_contact, notes, reviewer, reviewed_at}; `oof` = reviewed before the file
was written (the owner's labels are the model's training set, so their p is out of fold).

GET /api/flight/keypoints?fly=[&rest=1]: the fly's airborne and tumbling candidates (rest only with rest=1, or when reviewed: a
rest call the owner labelled is kept, `call` rest, so a disagreement shows), time order; `counts` per call of the whole fly;
`predictions` (`predictions_info`). A fly the file does not have answers an empty list (200).
GET /api/flight/predictions[?experiment=]: path, available, error, n, counts, model_versions, mtime, and per fly of the experiment
(fly ids starting with it) the counts per call.
"""
import os
import sqlite3
import threading

import numpy as np
import pandas as pd
from flask import jsonify, request

from idtrackerai_validator_server import lab_paths
from idtrackerai_validator_server import flight_validation as fv
from idtrackerai_validator_server.ethogram import FLY_PATTERN

CALLS = ("airborne", "tumbling", "rest")
SHOWN_CALLS = ("airborne", "tumbling")
REQUIRED = ("fly", "start", "end", "p_airborne", "p_rest", "p_tumbling", "call")
REVIEW_FIELDS = ("verdict", "displaced", "partner_contact", "notes", "reviewer", "reviewed_at")
_STATE = {"stamp": None, "by_fly": None, "info": None, "error": None, "mtime": None}
_LOCK = threading.Lock()


def predictions_path():
    return lab_paths.FLIGHT_PREDICTIONS


def _rounded(values):
    """as flight_validation._key (Python's round): the keys of flight_annotations.db"""
    return [round(float(v), 3) for v in values]


def _read(path):
    df = pd.read_csv(path, dtype={"fly": str, "type": str, "call": str, "model_version": str})
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{os.path.basename(path)} lacks the columns {missing}")
    for c in ("type", "model_version"):
        if c not in df.columns:
            df[c] = None
    for c in ("start", "end", "p_airborne", "p_rest", "p_tumbling"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.loc[df["start"].notna() & df["end"].notna() & df["fly"].notna()]
    df["call"] = df["call"].str.strip().str.lower().where(lambda s: s.isin(CALLS))
    df["_s"], df["_e"] = _rounded(df["start"]), _rounded(df["end"])
    df = df.drop_duplicates(["fly", "_s", "_e"], keep="last").sort_values(["fly", "start"], kind="mergesort")
    by_fly = {fly: part.reset_index(drop=True) for fly, part in df.groupby("fly", sort=False)}
    counts = df["call"].value_counts()
    info = {"n": int(len(df)), "counts": {c: int(counts.get(c, 0)) for c in CALLS},
            "model_versions": sorted(str(v) for v in df["model_version"].dropna().unique()), "flies": len(by_fly)}
    return by_fly, info


def predictions():
    """(fly -> DataFrame sorted by start, or None; error or None). Read again whenever the file's mtime or size changes; a file
    being rewritten that cannot be read keeps the last good copy."""
    path = predictions_path()
    try:
        st = os.stat(path)
    except OSError:
        with _LOCK:
            _STATE.update(stamp=None, by_fly=None, info=None, error=None, mtime=None)
        return None, None
    stamp = (path, st.st_mtime_ns, st.st_size)
    with _LOCK:
        if _STATE["stamp"] == stamp:
            return _STATE["by_fly"], _STATE["error"]
    try:
        by_fly, info = _read(path)
        with _LOCK:
            _STATE.update(stamp=stamp, by_fly=by_fly, info=info, error=None, mtime=st.st_mtime)
    except Exception as e:          # noqa: BLE001  half-written or wrong format
        with _LOCK:
            _STATE.update(stamp=stamp, error=f"cannot read {path}: {e}")
    return _STATE["by_fly"], _STATE["error"]


def predictions_info(experiment=None):
    by_fly, error = predictions()
    info = dict(_STATE["info"] or {})
    mtime = _STATE["mtime"]
    out = {"path": predictions_path(), "available": by_fly is not None, "error": error, "mtime": mtime, **info}
    if experiment and by_fly is not None:
        prefix = experiment + "__"
        out["experiment"] = experiment
        out["by_fly"] = {fly: _counts(df) for fly, df in by_fly.items() if fly.startswith(prefix)}
    return out


def _counts(df):
    c = df["call"].value_counts()
    return {k: int(c.get(k, 0)) for k in CALLS}


def _reviews(fly):
    """{(start, end) rounded: review} of the fly in the Flight tab's database; {} when it is not there (never made here)"""
    db = fv.FLIGHT_DB
    if not os.path.exists(db):
        return {}
    try:
        with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as c:
            c.row_factory = sqlite3.Row
            rows = c.execute("SELECT * FROM flight_annotations WHERE fly = ?", (fly,)).fetchall()
    except sqlite3.Error:
        return {}
    return {fv._key(r["start"], r["end"]): dict(r) for r in rows}


def _num(v, digits=4):
    return None if v is None or not np.isfinite(v) else round(float(v), digits)


def fly_keypoints(fly, rest=False):
    """The fly's candidates for the Ethograms tab: airborne and tumbling calls (rest too with rest=True, or when the owner labelled
    it), time order, with their review; and the counts per call of every candidate of the fly"""
    by_fly, _ = predictions()
    df = None if by_fly is None else by_fly.get(fly)
    if df is None or df.empty:
        return [], {c: 0 for c in CALLS}
    reviews = _reviews(fly)
    written = _STATE["mtime"]
    out = []
    cols = {c: df[c].to_numpy() for c in ("start", "end", "_s", "_e", "type", "call", "p_airborne", "p_rest", "p_tumbling",
                                          "model_version")}
    for i in range(len(df)):
        call = cols["call"][i]
        a = reviews.get((cols["_s"][i], cols["_e"][i]))
        if not (rest or call in SHOWN_CALLS or a):
            continue
        review = None
        if a:
            review = {k: a.get(k) for k in REVIEW_FIELDS}
        oof = None
        if a and a.get("reviewed_at") and written:
            try:
                oof = pd.Timestamp(a["reviewed_at"]).timestamp() < written
            except (ValueError, TypeError):
                oof = None
        mv = cols["model_version"][i]
        out.append({"start": float(cols["start"][i]), "end": float(cols["end"][i]),
                    "type": None if pd.isna(cols["type"][i]) else str(cols["type"][i]),
                    "call": None if pd.isna(call) else call,
                    "p_airborne": _num(cols["p_airborne"][i]), "p_rest": _num(cols["p_rest"][i]),
                    "p_tumbling": _num(cols["p_tumbling"][i]),
                    "model_version": None if pd.isna(mv) else str(mv), "review": review, "oof": oof})
    return out, _counts(df)


def register_flight_predictions(app):
    """Attach /api/flight/keypoints and /api/flight/predictions to the Flask `app`."""

    @app.route("/api/flight/keypoints", methods=["GET"])
    def flight_keypoints():
        fly = request.args.get("fly")
        if not fly or not FLY_PATTERN.match(fly):
            return jsonify({"error": f"invalid fly id {fly}"}), 400
        rest = request.args.get("rest") in ("1", "true", "yes")
        events, counts = fly_keypoints(fly, rest=rest)
        return jsonify({"fly": fly, "events": events, "counts": counts, "predictions": predictions_info(),
                        "has_movie": fv.legs.has_movie(fly)})

    @app.route("/api/flight/predictions", methods=["GET"])
    def flight_predictions_info():
        return jsonify(predictions_info(request.args.get("experiment")))
