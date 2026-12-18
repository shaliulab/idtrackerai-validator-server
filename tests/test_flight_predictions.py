"""The Ethograms tab's Flight lane (flight_predictions.py, /api/flight/keypoints and /api/flight/predictions):

- synthetic: a predictions file of two flies (airborne, tumbling, rest, a row without call, a duplicate), a flight_annotations.db
  with reviews: only airborne / tumbling by default, rest with ?rest=1 or when reviewed, time order, the reviews joined on
  start / end rounded to ms, `oof`, counts, the per-experiment info, bad fly ids, a fly the file lacks, a file rewritten (read
  again), a half-written file (the last good copy kept with `error`), no file, no database (never made);
- real (read only; FLIGHT_REAL=0 skips): $FLIGHT_PREDICTIONS (lab_paths) holds every review of /flyhostel_data/videos/
  flight_annotations.db, and the times line up with the ethogram's: for the owner's labelled flights of
  FlyHostel4_12X_2026-11-20_17-00-00, ethogram.frame_to_zt(first_chunk × chunksize + the candidate finder's own `frame` of
  candidates/<fly>.csv) is the row's start (within 1 ms, its rounding), i.e. the lane places them where the Leg events lane places a leg event of the same t.

python -m unittest tests.test_flight_predictions"""
import os
import sqlite3
import tempfile
import time
import unittest

import pandas as pd
from flask import Flask

from idtrackerai_validator_server import flight_predictions as fp
from idtrackerai_validator_server import flight_validation as fv
from idtrackerai_validator_server import lab_paths

EXP = "FlyHostel4_12X_2026-11-20_17-00-00"
A, B, OTHER = f"{EXP}__01", f"{EXP}__02", "FlyHostel1_12X_2026-11-11_17-00-00__03"
COLUMNS = ["fly", "start", "end", "type", "p_airborne", "p_rest", "p_tumbling", "call", "model_version"]
ROWS = [
    (A, 300.5, 300.7, "flight/jump (wings open)", 0.91, 0.05, 0.04, "airborne", "2026-12-17"),
    (A, 100.0, 100.2, "displacement burst", 0.10, 0.20, 0.70, "tumbling", "2026-12-17"),
    (A, 200.1234, 200.25, "wing opening, no displacement", 0.01, 0.97, 0.02, "rest", "2026-12-17"),
    (A, 250.0, 250.1, "displacement burst", 0.02, 0.96, 0.02, "rest", "2026-12-17"),     # rest, reviewed: kept
    (A, 260.0, 260.1, "displacement burst", 0.30, 0.40, 0.30, "", "2026-12-17"),         # no call
    (B, 50.0, 50.0, "displacement burst", 0.60, 0.20, 0.20, "airborne", "2026-12-17"),
    (B, 50.0, 50.0, "displacement burst", 0.70, 0.10, 0.20, "airborne", "2026-12-17"),   # duplicate: the last one kept
    (OTHER, 10.0, 10.5, "displacement burst", 0.05, 0.05, 0.90, "tumbling", "2026-12-17"),
]


def write_predictions(path, rows=ROWS):
    pd.DataFrame(rows, columns=COLUMNS).to_csv(path, index=False)


def make_reviews(path):
    fv_saved = fv.FLIGHT_DB
    fv.FLIGHT_DB = path
    try:
        fv._init_db()
    finally:
        fv.FLIGHT_DB = fv_saved
    with sqlite3.connect(path) as c:
        c.executemany("INSERT INTO flight_annotations (fly, start, end, event, type, verdict, reviewer, reviewed_at) "
                      "VALUES (?,?,?,?,?,?,?,?)",
                      [(A, 300.5, 300.7, 1, "flight/jump (wings open)", "flight", "owner", "2026-12-09T10:00:00"),
                       (A, 250.0, 250.1, 2, "displacement burst", "walk", "owner", "2026-12-09T11:00:00"),
                       # reviewed after the file was written: not out of fold
                       (A, 100.0, 100.2, 3, "displacement burst", "tumbling", "owner", "2099-01-01T00:00:00")])


class FlightPredictionsTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.csv = os.path.join(self.tmp.name, "predictions_all12X.csv")
        self.db = os.path.join(self.tmp.name, "flight_annotations.db")
        write_predictions(self.csv)
        make_reviews(self.db)
        self.saved = (lab_paths.FLIGHT_PREDICTIONS, fv.FLIGHT_DB)
        lab_paths.FLIGHT_PREDICTIONS, fv.FLIGHT_DB = self.csv, self.db
        fp._STATE.update(stamp=None, by_fly=None, info=None, error=None, mtime=None)
        app = Flask(__name__)
        fp.register_flight_predictions(app)
        self.client = app.test_client()

    def tearDown(self):
        lab_paths.FLIGHT_PREDICTIONS, fv.FLIGHT_DB = self.saved
        fp._STATE.update(stamp=None, by_fly=None, info=None, error=None, mtime=None)
        self.tmp.cleanup()

    def get(self, url, status=200, **params):
        r = self.client.get(url, query_string=params)
        self.assertEqual(r.status_code, status, r.get_data(as_text=True)[:300])
        return r.get_json()

    def test_default_hides_rest_but_keeps_reviewed(self):
        d = self.get("/api/flight/keypoints", fly=A)
        self.assertEqual([(e["start"], e["call"]) for e in d["events"]],
                         [(100.0, "tumbling"), (250.0, "rest"), (300.5, "airborne")])
        self.assertEqual(d["counts"], {"airborne": 1, "tumbling": 1, "rest": 2})
        e = {x["start"]: x for x in d["events"]}
        self.assertEqual(e[300.5]["review"]["verdict"], "flight")
        self.assertEqual(e[300.5]["review"]["reviewer"], "owner")
        self.assertEqual(e[250.0]["review"]["verdict"], "walk")
        self.assertIs(e[300.5]["oof"], True)
        self.assertIs(e[100.0]["oof"], False)          # reviewed after the file
        self.assertEqual((e[300.5]["p_airborne"], e[300.5]["p_tumbling"], e[300.5]["p_rest"]), (0.91, 0.04, 0.05))
        self.assertEqual(e[300.5]["type"], "flight/jump (wings open)")
        self.assertEqual(e[300.5]["model_version"], "2026-12-17")
        self.assertTrue(d["predictions"]["available"])
        self.assertEqual(d["predictions"]["n"], 7)

    def test_rest_on_request(self):
        d = self.get("/api/flight/keypoints", fly=A, rest=1)
        self.assertEqual([e["start"] for e in d["events"]], [100.0, 200.1234, 250.0, 260.0, 300.5])
        self.assertIsNone(d["events"][3]["call"])      # empty call: None, never a made-up one
        self.assertIsNone(d["events"][1]["review"])

    def test_duplicate_and_zero_length(self):
        d = self.get("/api/flight/keypoints", fly=B)
        self.assertEqual(len(d["events"]), 1)
        self.assertEqual(d["events"][0]["p_airborne"], 0.7)
        self.assertEqual(d["events"][0]["start"], d["events"][0]["end"])

    def test_unknown_and_bad_fly(self):
        d = self.get("/api/flight/keypoints", fly="FlyHostel9_12X_2026-01-01_17-00-00__01")
        self.assertEqual(d["events"], [])
        self.assertEqual(d["counts"], {"airborne": 0, "tumbling": 0, "rest": 0})
        self.get("/api/flight/keypoints", 400, fly="../etc")
        self.get("/api/flight/keypoints", 400)

    def test_info_per_experiment(self):
        d = self.get("/api/flight/predictions", experiment=EXP)
        self.assertEqual(set(d["by_fly"]), {A, B})
        self.assertEqual(d["by_fly"][A], {"airborne": 1, "tumbling": 1, "rest": 2})
        self.assertEqual(d["counts"], {"airborne": 2, "tumbling": 2, "rest": 2})
        self.assertEqual(d["model_versions"], ["2026-12-17"])
        self.assertNotIn("by_fly", self.get("/api/flight/predictions"))

    def test_rewritten_and_half_written(self):
        self.get("/api/flight/keypoints", fly=A)
        time.sleep(0.01)
        write_predictions(self.csv, ROWS + [(A, 400.0, 400.1, "displacement burst", 0.8, 0.1, 0.1, "airborne", "2026-12-18")])
        d = self.get("/api/flight/keypoints", fly=A)
        self.assertEqual(d["events"][-1]["start"], 400.0)
        self.assertEqual(d["predictions"]["model_versions"], ["2026-12-17", "2026-12-18"])
        with open(self.csv, "w") as f:
            f.write("fly,start\n")                    # a file being written: columns missing
        d = self.get("/api/flight/keypoints", fly=A)
        self.assertEqual(d["events"][-1]["start"], 400.0)     # the last good copy
        self.assertIn("cannot read", d["predictions"]["error"])

    def test_no_file_no_database(self):
        os.remove(self.csv)
        d = self.get("/api/flight/keypoints", fly=A)
        self.assertEqual(d["events"], [])
        self.assertFalse(d["predictions"]["available"])
        write_predictions(self.csv)
        fv.FLIGHT_DB = os.path.join(self.tmp.name, "missing.db")
        d = self.get("/api/flight/keypoints", fly=A)
        self.assertTrue(all(e["review"] is None for e in d["events"]))
        self.assertFalse(os.path.exists(fv.FLIGHT_DB))       # read only: never made here

    def test_performance_many_rows(self):
        rows = [(f"{EXP}__{i % 12 + 1:02d}", float(k), float(k) + 0.1, "displacement burst", 0.1, 0.8, 0.1,
                 ("airborne", "tumbling", "rest", "rest", "rest")[k % 5], "v") for i in range(12) for k in range(i, 120000, 12)]
        write_predictions(self.csv, rows)
        t = time.time()
        self.get("/api/flight/keypoints", fly=A)
        first = time.time() - t
        t = time.time()
        d = self.get("/api/flight/keypoints", fly=f"{EXP}__05")
        again = time.time() - t
        self.assertEqual(len(d["events"]), 4000)
        self.assertLess(first, 5)
        self.assertLess(again, 0.5, "a fly once the file is read")


REAL_CSV = "/flyhostel_data/sync_paper_data/modelling/flight/model/predictions_all12X.csv"
REAL_DB = "/flyhostel_data/videos/flight_annotations.db"
REAL_VIDEOS = "/flyhostel_data/videos"


@unittest.skipIf(os.environ.get("FLIGHT_REAL") == "0" or not os.path.exists(REAL_CSV) or not os.path.exists(REAL_DB),
                 "real files not here (or FLIGHT_REAL=0)")
class RealFilesTest(unittest.TestCase):

    def setUp(self):
        self.saved = (lab_paths.FLIGHT_PREDICTIONS, fv.FLIGHT_DB)
        lab_paths.FLIGHT_PREDICTIONS, fv.FLIGHT_DB = REAL_CSV, REAL_DB
        fp._STATE.update(stamp=None, by_fly=None, info=None, error=None, mtime=None)

    def tearDown(self):
        lab_paths.FLIGHT_PREDICTIONS, fv.FLIGHT_DB = self.saved
        fp._STATE.update(stamp=None, by_fly=None, info=None, error=None, mtime=None)

    def test_default_path(self):
        if not os.environ.get("FLIGHT_PREDICTIONS"):
            self.assertEqual(self.saved[0], REAL_CSV)

    def test_every_review_found(self):
        with sqlite3.connect(f"file:{REAL_DB}?mode=ro", uri=True) as c:
            reviews = c.execute("SELECT fly, start, end, verdict FROM flight_annotations").fetchall()
        self.assertGreater(len(reviews), 0)
        found = 0
        for fly in {r[0] for r in reviews}:
            events, _ = fp.fly_keypoints(fly)
            found += sum(1 for e in events if e["review"])
        self.assertEqual(found, len(reviews))

    @unittest.skipUnless(os.path.isdir(os.path.join(REAL_VIDEOS, "FlyHostel4", "12X", "2026-11-20_17-00-00")),
                         "FlyHostel4_12X_2026-11-20 not here")
    def test_times_line_up_with_the_ethogram(self):
        os.environ.setdefault("FLYHOSTEL_VIDEOS", REAL_VIDEOS)
        from idtrackerai_validator_server import ethogram
        n = 0
        for fly in (f"{EXP}__02", f"{EXP}__12", f"{EXP}__03"):
            labelled = [e for e in fp.fly_keypoints(fly)[0] if (e["review"] or {}).get("verdict") == "flight"]
            if not labelled:
                continue
            cand = pd.read_csv(os.path.join(fv.FLIGHT_DIR, "candidates", f"{fly}.csv"))
            props = ethogram._properties(fly)
            origin = props["first_chunk"] * props["chunksize"]
            for e in labelled[:3]:
                row = cand.iloc[(cand["start"] - e["start"]).abs().argmin()]
                self.assertAlmostEqual(row["start"], e["start"], places=3)
                # the candidate's own frame is at the event's ZT (start is rounded to ms: zt_to_frame may give the next frame)
                self.assertAlmostEqual(ethogram.frame_to_zt(EXP, origin + int(row["frame"])), e["start"], delta=0.0011)
                self.assertLessEqual(abs(ethogram.zt_to_frame(EXP, e["start"]) - origin - int(row["frame"])), 1)
                n += 1
        self.assertGreater(n, 0)


if __name__ == "__main__":
    unittest.main()
