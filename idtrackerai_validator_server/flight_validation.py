"""
flight_validation.py  —  labelling of flight / jump candidates (Flight tab), the training data of a flight detector.

The candidate finder of the analysis repository writes per fly, in $FLIGHT_DIR:

    candidates/<fly>.csv       one row per candidate: event (per fly), start, end (s since ZT0: the pose file's t, as the Leg
                               movements tab's events), frame, type ("displacement burst", "flight/jump (wings open)", "wing
                               opening, no displacement"), burst (0/1), wings (0/1), peak_speed_bl_s, net_disp_bl_2s, max_sep_bl,
                               max_lat_bl, wing_score
    traces/<fly>.feather       from 3 s before to 3 s after every candidate, one row per pose frame: event, t, speed_bl_s,
                               wing_sep_bl (~0.3 at rest), wing_lat_bl, lW_score, rW_score
    queue.csv                  fly, event, start, end, type: the review order (selection "queue", the default)

Files are discovered when asked (a new recording's flies appear without restart). As in the Leg movements tab (whose helpers are
reused: leg_validation), candidates are not tied to the loaded experiment: the tab plays each fly's HLS movie at the candidate's time.
Reviews go to their own sqlite file, $FLIGHT_ANNOTATIONS_DB (default flight_annotations.db next to leg_annotations.db), keyed on
the fly and the start and end of the candidate (ms precision): verdict (VERDICTS), displaced (the fly ends somewhere else: yes / no),
partner_contact (another fly touches it or is touched, during the candidate or the second before: yes / no / no_partner), notes,
reviewer, reviewed_at.
"""
import collections
import datetime
import io
import os
import os.path
import re
import sqlite3
import threading

import numpy as np
import pandas as pd
from flask import Response, jsonify, request

from idtrackerai_validator_server import lab_paths
from idtrackerai_validator_server import leg_validation as legs
from idtrackerai_validator_server.ethogram import FLY_PATTERN

FLIGHT_DIR = lab_paths.FLIGHT_DIR
FLIGHT_DB = lab_paths.FLIGHT_ANNOTATIONS_DB or os.path.join(os.path.dirname(os.path.abspath(legs.LEG_DB)),
                                                            "flight_annotations.db")

# what the reviewer sees in the clip (keys 1-9 in the tab, in this order; append new ones: stored values and keys stay)
VERDICTS = ("flight", "jump", "aborted_flight", "wing_display", "walk", "pose_error", "other", "unsure", "groom", "tumbling")
DISPLACED = ("yes", "no")
PARTNER_CONTACT = ("yes", "no", "no_partner")
SELECTIONS = ("queue", "random", "fly")
CANDIDATE_COLUMNS = ["event", "start", "end", "frame", "type", "burst", "wings", "peak_speed_bl_s", "net_disp_bl_2s",
                     "max_sep_bl", "max_lat_bl", "wing_score"]
TRACE_COLUMNS = ("speed_bl_s", "wing_sep_bl", "wing_lat_bl", "lW_score", "rW_score")
TRACE_FILES = 4          # traces files kept in memory (~500k rows each)
REVIEW_FIELDS = ("verdict", "displaced", "partner_contact", "notes")

_key = legs._key
_records = legs._records
_reviewer = legs._reviewer
_CACHE = {}               # candidates: path -> (mtime, DataFrame)
_TRACES = collections.OrderedDict()   # path -> (mtime, DataFrame sorted by event, t; event values; offsets)
_TRACES_LOCK = threading.Lock()


def _candidates_path(fly):
    return os.path.join(FLIGHT_DIR, "candidates", f"{fly}.csv")


def _traces_path(fly):
    return os.path.join(FLIGHT_DIR, "traces", f"{fly}.feather")


def _queue_path():
    return os.path.join(FLIGHT_DIR, "queue.csv")


def _read_candidates(path):
    if os.path.getsize(path) <= 1:     # a fly without candidates
        return pd.DataFrame(columns=CANDIDATE_COLUMNS)
    df = pd.read_csv(path)
    if "event" not in df.columns:
        df.insert(0, "event", np.arange(len(df)))
    return df


def fly_candidates(fly):
    path = _candidates_path(fly)
    mtime = os.path.getmtime(path)
    hit = _CACHE.get(path)
    if hit and hit[0] == mtime:
        return hit[1]
    df = _read_candidates(path)
    _CACHE[path] = (mtime, df)
    return df


def all_flies():
    folder = os.path.join(FLIGHT_DIR, "candidates")
    if not os.path.isdir(folder):
        return []
    return sorted(name[:-4] for name in os.listdir(folder) if name.endswith(".csv") and FLY_PATTERN.match(name[:-4]))


def trace_of(fly, event):
    """Rows of the fly's traces file for one candidate (sorted by t), or None when the candidate has none. The last TRACE_FILES
    files are kept, sorted by event, so a candidate is two binary searches."""
    path = _traces_path(fly)
    mtime = os.path.getmtime(path)
    with _TRACES_LOCK:
        hit = _TRACES.get(path)
        if hit and hit[0] == mtime:
            _TRACES.move_to_end(path)
        else:
            df = pd.read_feather(path, columns=["event", "t", *TRACE_COLUMNS]).sort_values(["event", "t"], kind="mergesort") \
                .reset_index(drop=True)
            hit = (mtime, df, df["event"].to_numpy())
            _TRACES[path] = hit
            while len(_TRACES) > TRACE_FILES:
                _TRACES.popitem(last=False)
    _, df, events = hit
    a, b = np.searchsorted(events, event, "left"), np.searchsorted(events, event, "right")
    return df.iloc[a:b] if b > a else None


def _init_db():
    def check(column, values):
        return f"CHECK ({column} IS NULL OR {column} IN ({','.join(repr(v) for v in values)}))"
    with sqlite3.connect(FLIGHT_DB) as c:
        c.execute(f"""
            CREATE TABLE IF NOT EXISTS flight_annotations (
                fly             TEXT    NOT NULL,
                start           REAL    NOT NULL,
                end             REAL    NOT NULL,
                event           INTEGER,
                type            TEXT,
                verdict         TEXT    {check('verdict', VERDICTS)},
                displaced       TEXT    {check('displaced', DISPLACED)},
                partner_contact TEXT    {check('partner_contact', PARTNER_CONTACT)},
                notes           TEXT,
                reviewer        TEXT,
                reviewed_at     TEXT    NOT NULL,
                PRIMARY KEY (fly, start, end)
            )""")
        _allow_new_verdicts(c)


def _allow_new_verdicts(c):
    """SQLite cannot change a CHECK: when the verdict column's CHECK predates a value of VERDICTS (groom, v1.18.0; tumbling,
    v1.24.0), rebuild the
    table with the new CHECK in one transaction, every row copied (the counts are compared before the old table goes)"""
    sql = c.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='flight_annotations'").fetchone()[0]
    start = sql.find("verdict")
    start = sql.find("CHECK", start)
    end = sql.index("))", start) + 2
    if all(f"'{v}'" in sql[start:end] for v in VERDICTS):
        return
    new_sql = sql[:start] + f"CHECK (verdict IS NULL OR verdict IN ({','.join(repr(v) for v in VERDICTS)}))" + sql[end:]
    columns = ",".join(r[1] for r in c.execute("PRAGMA table_info(flight_annotations)"))
    c.commit()
    c.execute("BEGIN IMMEDIATE")
    try:
        c.execute("DROP TABLE IF EXISTS flight_annotations_new")
        # after a first rebuild (RENAME) sqlite keeps the name quoted: CREATE TABLE "flight_annotations" (v1.18.0's live file)
        c.execute(re.sub(r'^\s*CREATE\s+TABLE\s+(IF\s+NOT\s+EXISTS\s+)?(["`\[]?)flight_annotations(["`\]]?)',
                         "CREATE TABLE flight_annotations_new", new_sql, count=1, flags=re.IGNORECASE))
        c.execute(f"INSERT INTO flight_annotations_new ({columns}) SELECT {columns} FROM flight_annotations")
        before = c.execute("SELECT COUNT(*) FROM flight_annotations").fetchone()[0]
        after = c.execute("SELECT COUNT(*) FROM flight_annotations_new").fetchone()[0]
        if before != after:
            raise RuntimeError(f"flight_annotations migration: {before} rows, {after} copied")
        c.execute("DROP TABLE flight_annotations")
        c.execute("ALTER TABLE flight_annotations_new RENAME TO flight_annotations")
        c.execute("COMMIT")
    except BaseException:
        c.execute("ROLLBACK")
        raise


def _annotations(flies=None):
    with sqlite3.connect(FLIGHT_DB) as c:
        c.row_factory = sqlite3.Row
        if flies is None:
            rows = c.execute("SELECT * FROM flight_annotations").fetchall()
        else:
            flies = list(flies)
            rows = []
            for i in range(0, len(flies), 500):
                part = flies[i:i + 500]
                rows += c.execute(f"SELECT * FROM flight_annotations WHERE fly IN ({','.join('?' * len(part))})", part).fetchall()
    return {(r["fly"], *_key(r["start"], r["end"])): dict(r) for r in rows}


def _every_candidate():
    parts = [fly_candidates(f).assign(fly=f) for f in all_flies()]
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame(columns=["fly"] + CANDIDATE_COLUMNS)
    return pd.concat(parts, ignore_index=True)


def queue_candidates():
    """The candidates of queue.csv (fly, event, ...) in the order of the file, with the candidate files' columns (rows whose fly or
    event is no longer there are left out); None without queue.csv"""
    path = _queue_path()
    if not os.path.exists(path):
        return None
    q = pd.read_csv(path, usecols=["fly", "event"]).reset_index().rename(columns={"index": "_order"})
    parts = []
    for fly, rows in q.groupby("fly"):
        if not FLY_PATTERN.match(str(fly)) or not os.path.exists(_candidates_path(fly)):
            continue
        parts.append(fly_candidates(fly).assign(fly=fly).merge(rows[["event", "_order"]], on="event"))
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame(columns=["fly"] + CANDIDATE_COLUMNS)
    return pd.concat(parts, ignore_index=True).sort_values("_order", kind="mergesort").drop(columns="_order") \
        .reset_index(drop=True)


def reviewed_first(df, limit=None):
    """The rows already reviewed, in the order they were reviewed, then the others in df's order (the first `limit` of them)"""
    if df.empty:
        return df
    done = _annotations(df["fly"].unique())
    at = pd.Series([done.get((f, *_key(s, e)), {}).get("reviewed_at") for f, s, e in zip(df["fly"], df["start"], df["end"])],
                   index=df.index)
    rest = df.loc[at.isna()]
    if limit is not None:
        rest = rest.head(limit)
    done_rows = df.loc[at.notna()]
    done_rows = done_rows.iloc[np.argsort(at[at.notna()].to_numpy(), kind="stable")]
    return pd.concat([done_rows, rest])


def _type_filter(df, kind):
    return df if not kind or kind == "all" else df.loc[df["type"] == kind]


def register_flight_validation(app):
    """Attach the /api/flight/* routes to the Flask `app`."""
    _init_db()

    def _check(fly):
        if not fly or not FLY_PATTERN.match(fly):
            return jsonify({"error": f"invalid fly id {fly}"}), 400
        if not os.path.exists(_candidates_path(fly)):
            return jsonify({"error": f"no flight candidates for {fly} in {FLIGHT_DIR}/candidates"}), 404
        return None

    @app.route("/api/flight/flies", methods=["GET"])
    def flight_flies():
        """Flies with candidates (candidates, reviewed, has_movie, has_traces), the candidate types, the verdicts, whether queue.csv
        exists, where the files and the reviews are."""
        reviewed = collections.Counter(fly for (fly, _, _), row in _annotations().items() if row["verdict"])
        out, types = [], collections.Counter()
        for fly in all_flies():
            df = fly_candidates(fly)
            types.update(df["type"].dropna().astype(str))
            out.append({"fly": fly, "candidates": int(len(df)), "reviewed": reviewed.get(fly, 0), "has_movie": legs.has_movie(fly),
                        "has_traces": os.path.exists(_traces_path(fly))})
        return jsonify({"directory": FLIGHT_DIR, "database": FLIGHT_DB, "verdicts": VERDICTS, "displaced": DISPLACED,
                        "partner_contact": PARTNER_CONTACT, "has_queue": os.path.exists(_queue_path()),
                        "types": [{"type": t, "n": n} for t, n in sorted(types.items())], "flies": out})

    @app.route("/api/flight/events", methods=["GET"])
    def flight_events():
        """The candidates to review, with their reviews. ?selection=
        queue (default): queue.csv's candidates, those reviewed first (in the order they were reviewed), then the others in the
            file's order;
        random&sample=N&seed=S: the candidates reviewed first, then N not reviewed yet, in a random order of every fly's candidates
            that depends only on the seed and the type filter (a review can be continued later);
        fly&fly=<fly>: every candidate of the fly, in time order.
        &type=<candidate type> (or all) keeps only that type."""
        selection = request.args.get("selection", "queue")
        kind = request.args.get("type", "all")
        if selection not in SELECTIONS:
            return jsonify({"error": f"selection must be one of {SELECTIONS}"}), 400
        if selection == "fly":
            fly = request.args.get("fly")
            err = _check(fly)
            if err:
                return err
            df = _type_filter(fly_candidates(fly).assign(fly=fly), kind).sort_values("start", kind="mergesort")
        elif selection == "queue":
            df = queue_candidates()
            if df is None:
                return jsonify({"error": f"no queue.csv in {FLIGHT_DIR}"}), 404
            df = reviewed_first(_type_filter(df, kind))
        else:
            n = request.args.get("sample", type=int)
            if not n or n < 1:
                return jsonify({"error": "random needs ?sample=N"}), 400
            seed = request.args.get("seed", default=0, type=int)
            df = _type_filter(_every_candidate(), kind)
            df = reviewed_first(df.sample(frac=1, random_state=seed), limit=n)
        if df.empty:
            return jsonify([])
        notes = _annotations(df["fly"].unique())
        rows = _records(df[["fly"] + [c for c in CANDIDATE_COLUMNS if c in df.columns]])
        movies = {f: legs.has_movie(f) for f in df["fly"].unique()}
        for r in rows:
            a = notes.get((r["fly"], *_key(r["start"], r["end"])), {})
            r.update(verdict=a.get("verdict"), displaced=a.get("displaced"), partner_contact=a.get("partner_contact"),
                     notes=a.get("notes") or "", reviewer=a.get("reviewer"), reviewed_at=a.get("reviewed_at"),
                     has_movie=movies[r["fly"]])
        return jsonify(rows)

    @app.route("/api/flight/trace", methods=["GET"])
    def flight_trace():
        """Trace of one candidate (?fly=&event=): t and TRACE_COLUMNS as lists (null where not finite)."""
        fly = request.args.get("fly")
        err = _check(fly)
        if err:
            return err
        event = request.args.get("event", type=int)
        if event is None:
            return jsonify({"error": "need ?event="}), 400
        if not os.path.exists(_traces_path(fly)):
            return jsonify({"error": f"no traces for {fly} ({_traces_path(fly)})"}), 404
        df = trace_of(fly, event)
        if df is None:
            return jsonify({"error": f"no trace for candidate {event} of {fly}"}), 404
        out = {"t": df["t"].round(4).tolist()}
        for c in TRACE_COLUMNS:
            if c in df.columns:
                out[c] = [None if not np.isfinite(v) else round(float(v), 4) for v in df[c]]
        return jsonify(out)

    @app.route("/api/flight/annotate", methods=["POST"])
    def flight_annotate():
        """{fly, event, start, end, type, verdict, displaced, partner_contact, notes}: saves the review of a candidate; verdict,
        displaced, partner_contact and notes all empty deletes it."""
        d = request.get_json(force=True, silent=True) or {}
        need = ("fly", "start", "end")
        if not all(k in d for k in need):
            return jsonify({"error": f"need {need}"}), 400
        err = _check(d["fly"])
        if err:
            return err
        verdict, displaced = d.get("verdict") or None, d.get("displaced") or None
        contact, notes = d.get("partner_contact") or None, (d.get("notes") or "").strip() or None
        for name, value, allowed in (("verdict", verdict, VERDICTS), ("displaced", displaced, DISPLACED),
                                     ("partner_contact", contact, PARTNER_CONTACT)):
            if value is not None and value not in allowed:
                return jsonify({"error": f"{name} must be one of {allowed}"}), 400
        try:
            start, end = _key(d["start"], d["end"])
        except (TypeError, ValueError):
            return jsonify({"error": "start and end must be numbers"}), 400
        with sqlite3.connect(FLIGHT_DB) as c:
            if verdict is None and displaced is None and contact is None and notes is None:
                c.execute("DELETE FROM flight_annotations WHERE fly=? AND start=? AND end=?", (d["fly"], start, end))
                return jsonify({"ok": True, "deleted": True})
            at = datetime.datetime.utcnow().isoformat()
            c.execute("""
                INSERT INTO flight_annotations (fly, start, end, event, type, verdict, displaced, partner_contact, notes, reviewer,
                                                reviewed_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(fly, start, end) DO UPDATE SET event=excluded.event, type=excluded.type, verdict=excluded.verdict,
                    displaced=excluded.displaced, partner_contact=excluded.partner_contact, notes=excluded.notes,
                    reviewer=excluded.reviewer, reviewed_at=excluded.reviewed_at
            """, (d["fly"], start, end, d.get("event"), d.get("type"), verdict, displaced, contact, notes, _reviewer(), at))
        return jsonify({"ok": True, "reviewer": _reviewer(), "reviewed_at": at})

    @app.route("/api/flight/export", methods=["GET"])
    def flight_export():
        """Every review as CSV, with the candidate files' columns (empty when the candidate is no longer there)."""
        notes = pd.DataFrame(list(_annotations().values()))
        if notes.empty:
            notes = pd.DataFrame(columns=["fly", "start", "end", "event", "type", "verdict", "displaced", "partner_contact", "notes",
                                          "reviewer", "reviewed_at"])
        found = []
        for fly in notes["fly"].unique():
            if FLY_PATTERN.match(str(fly)) and os.path.exists(_candidates_path(fly)):
                ev = fly_candidates(fly).drop(columns=["event", "type"], errors="ignore").assign(fly=fly)
                ev["start"], ev["end"] = ev["start"].round(3), ev["end"].round(3)
                found.append(ev)
        if found:
            notes = notes.merge(pd.concat(found, ignore_index=True), on=["fly", "start", "end"], how="left")
        buffer = io.StringIO()
        notes.sort_values(["fly", "start"]).to_csv(buffer, index=False)
        return Response(buffer.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=flight_annotations.csv"})
