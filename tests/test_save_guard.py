"""Write validated tables (save-human-annotations) replaces the _VAL tables with the last integration of a range:
save_plan tells what it writes and which frames now in the tables it would drop, and the save POST refuses (409
"drop") to drop any unless "allow_drop". Synthetic experiment: chunks of 100 frames, 2 rows a frame."""
import os
import sqlite3
import time

import numpy as np
import pandas as pd
import pytest
from flask import Flask

from idtrackerai_validator_server import box_annotations as ba
from idtrackerai_validator_server import label_check

CHUNKSIZE = 100
START = 1_700_000_000          # METADATA date_time: the folder's hour, frame_time counts from it


def _write_val(dbfile, first, last):
    """IDENTITY_VAL of frames first..last (2 rows each), as save-human-annotations writes it"""
    frames = np.repeat(np.arange(first, last + 1), 2)
    with sqlite3.connect(dbfile) as conn:
        conn.execute("DROP TABLE IF EXISTS IDENTITY_VAL")
        conn.execute("CREATE TABLE IDENTITY_VAL (id BIGINT, frame_number BIGINT, in_frame_index FLOAT, local_identity INTEGER, identity INTEGER)")
        conn.executemany("INSERT INTO IDENTITY_VAL VALUES (?, ?, ?, 1, 1)",
                         [(i, int(f), float(i % 2)) for i, f in enumerate(frames)])
        conn.execute("CREATE INDEX id_val_fn ON IDENTITY_VAL (frame_number)")
    conn.close()


def _write_feather(basedir, first, last, gap=None):
    frames = np.repeat(np.arange(first, last + 1), 2)
    if gap is not None:
        frames = frames[(frames < gap[0]) | (frames > gap[1])]
    folder = os.path.join(basedir, "flyhostel", "validation")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "IDENTITY_VAL.feather")
    pd.DataFrame({"frame_number": frames, "in_frame_index": 0.0, "local_identity": 1, "identity": 1}).to_feather(path)
    stamp = time.time() + len(os.listdir(folder)) + np.random.random()      # a new mtime: plans are cached by it
    os.utime(path, (stamp, stamp))


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    basedir = str(tmp_path)
    dbfile = os.path.join(basedir, "exp.db")
    with sqlite3.connect(dbfile) as conn:
        conn.execute("CREATE TABLE METADATA (field TEXT, value TEXT)")
        conn.execute("INSERT INTO METADATA VALUES ('date_time', ?)", (str(START),))
        conn.execute("CREATE TABLE STORE_INDEX (frame_number INTEGER, frame_time INTEGER)")
        # the machine tables (empty): frame times are read with them (tracking_rows)
        conn.execute("CREATE TABLE ROI_0 (frame_number INTEGER, in_frame_index INTEGER, x REAL, y REAL, fragment INTEGER, area INTEGER, modified INTEGER, class_name TEXT)")
        conn.execute("CREATE TABLE IDENTITY (frame_number INTEGER, in_frame_index INTEGER, local_identity INTEGER, identity INTEGER)")
        conn.executemany("INSERT INTO STORE_INDEX VALUES (?, ?)", [(f, f * 100) for f in range(0, 2000)])   # 10 frames/s
    conn.close()
    # chunks of a ZT range: one ZT hour = chunks 2 h .. 2 h + 1 here (no recording to read)
    monkeypatch.setattr(label_check, "chunk_range", lambda b, d, n, s, e: (int(s * 2), int(e * 2) - 1))
    ba._save_plans.clear()
    return {"experiment": "FlyHostel1/1X/2026-01-01_00-00-00", "basedir": basedir, "dbfile": dbfile,
            "n_animals": 1, "chunksize": CHUNKSIZE}


def test_plan_narrow_write_drops_the_rest(experiment):
    _write_val(experiment["dbfile"], 200, 999)          # chunks 2-9 written before (a whole night)
    _write_feather(experiment["basedir"], 400, 599)     # integrated: chunks 4-5 only
    plan = ba.save_plan(experiment, 2.0, 3.0)           # ZT 2-3 = chunks 4-5
    assert plan["range"] == [400, 600]
    assert plan["new"] == {"rows": 400, "frames": 200, "first": 400, "last": 599}
    assert plan["current"] == {"rows": 1600, "frames": 800, "first": 200, "last": 999}
    lost = plan["lost"]
    assert (lost["frames"], lost["rows"], lost["first"], lost["last"], lost["n_spans"]) == (600, 1200, 200, 999, 2)
    assert [(s["first"], s["last"], s["frames"], s["rows"]) for s in lost["spans"]] == [(200, 399, 200, 400), (600, 999, 400, 800)]
    start_hour = START - START % 3600
    assert lost["first_clock"] == pytest.approx(start_hour % 86400 + 20.0)
    assert lost["spans"][1]["last_clock"] == pytest.approx(start_hour % 86400 + 99.9)


def test_plan_same_or_wider_range_drops_nothing(experiment):
    _write_val(experiment["dbfile"], 400, 599)
    _write_feather(experiment["basedir"], 200, 999)
    assert ba.save_plan(experiment, 1.0, 5.0)["lost"] is None              # ZT 1-5: chunks 2-9
    assert ba.save_plan(experiment)["lost"] is None                        # the feathers' range (--frames-from-annotation)
    _write_feather(experiment["basedir"], 200, 999, gap=(500, 509))        # a hole in the integration: those frames go
    lost = ba.save_plan(experiment, 1.0, 5.0)["lost"]
    assert (lost["frames"], lost["rows"], lost["first"], lost["last"]) == (10, 20, 500, 509)


def test_plan_without_tables(experiment):
    _write_feather(experiment["basedir"], 200, 999)
    plan = ba.save_plan(experiment)
    assert plan["current"] is None and plan["lost"] is None and plan["new"]["rows"] == 1600


@pytest.fixture
def client(experiment, monkeypatch):
    app = Flask(__name__)
    app.secret_key = "test"
    monkeypatch.setattr(ba, "env_executable", lambda env, name: "/bin/true")
    ba.register_box_annotations(app, get_state=lambda: experiment)
    return app.test_client()


def test_post_save_asks_before_dropping(experiment, client):
    _write_val(experiment["dbfile"], 200, 999)
    _write_feather(experiment["basedir"], 400, 599)
    r = client.get("/api/annotate/save_plan?start_zt=2&end_zt=3")
    assert r.status_code == 200 and r.get_json()["lost"]["frames"] == 600
    r = client.post("/api/annotate/integrate", json={"mode": "save", "start_zt": 2, "end_zt": 3})
    assert r.status_code == 409
    assert r.get_json()["drop"]["lost"]["rows"] == 1200
    r = client.post("/api/annotate/integrate", json={"mode": "save", "start_zt": 2, "end_zt": 3, "allow_drop": True})
    assert r.status_code == 202
    _wait(r.get_json()["id"])


def test_post_save_without_loss_goes_on(experiment, client):
    _write_val(experiment["dbfile"], 400, 599)
    _write_feather(experiment["basedir"], 200, 999)
    r = client.post("/api/annotate/integrate", json={"mode": "save", "start_zt": 1, "end_zt": 5})
    assert r.status_code == 202
    _wait(r.get_json()["id"])


def _wait(job_id):
    from idtrackerai_validator_server.jobs import _jobs
    for _ in range(100):
        if _jobs[str(job_id)].status != "running":
            return
        time.sleep(0.05)
