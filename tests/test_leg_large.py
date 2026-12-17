"""The leg-movement data since the v2 detector (2026-12-17: 212,671 events instead of 82,547, a detector column v1 / v2, touch
columns of the predictions empty for v2 events for a while): the detector filter and detector_version, empty touch calls never
counted as "no", the batch lookup of the predictions, the caches (every fly's events, difficult events, fly counts: made again when
a file changes; traces: only the last TRACE_CACHE_FLIES kept), gzip answers. Synthetic flies in a temporary folder:
python -m unittest tests.test_leg_large

With the real files (read only; LEG_REAL=0 skips it): the difficult selection is the modelling scripts' difficult_queue.csv (the same
rule), every event has v1 or v2, and the queue of 15,937 rows is answered in seconds."""
import gzip
import json
import os
import sqlite3
import tempfile
import time
import unittest

import numpy as np
import pandas as pd
from flask import Flask

from idtrackerai_validator_server import lab_paths
from idtrackerai_validator_server import leg_validation as lv

A = "FlyHostel9_3X_2030-01-01_17-00-00__01"
B = "FlyHostel9_3X_2030-01-01_17-00-00__02"
N1, N2 = 10, 10          # v1 events 0..9, v2 events 10..19 (numbered after v1's, as the real tables)
REAL = os.environ.get("LEG_REAL", "1") != "0" and os.path.exists(os.path.join(lab_paths.LEG_MOVEMENTS_DIR, "model",
                                                                               "gui_predictions.csv"))


def events_table(offset):
    n = N1 + N2
    start = offset + 100.0 + 7.3 * np.arange(n) + 0.0004
    return pd.DataFrame({
        "event": np.arange(n), "start": start, "end": start + 1.25, "leg": ["mL", "mR"] * (n // 2), "strokes": 3,
        "strokes_per_s": 2.123456789, "amplitude": 0.1234567, "front_strokes": 0, "hind_strokes": 1, "thorax_displacement": 0.01,
        "tip_score": 0.9, "jump_fraction": 0.1, "alone": True, "clean": True, "immobile_s": [20.0] * n,
        "detector": ["v1"] * N1 + ["v2"] * N2})


def predictions_table(fly, ev):
    rows = []
    for _, r in ev.iterrows():
        v2 = r["detector"] == "v2"
        p = 0.55 if r["event"] % 3 == 0 else 0.9          # every third event: difficult by p_middle
        rows.append({"fly": fly, "event": r["event"], "start": r["start"], "end": r["end"], "p_middle": p,
                     "rejection_call": int(p >= 0.5), "p_touch": None if v2 else 0.8, "touch_call": None if v2 else 1.0,
                     "side_call": "left", "middle_threshold": 0.5, "touch_threshold": 0.35, "oof": 1, "model_version": "2026-12-17",
                     "p_partner_touch": None if v2 else 0.2, "partner_touch_call": None if v2 else 0.0,
                     "partner_touch_threshold": 0.52, "detector": r["detector"]})
    return rows


class LegLargeTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = os.path.join(self.tmp.name, "leg_movements")
        for sub in ("events", "model", "traces"):
            os.makedirs(os.path.join(self.dir, sub))
        preds = []
        for k, fly in enumerate((A, B)):
            ev = events_table(1000 * k)
            ev.to_csv(os.path.join(self.dir, "events", f"{fly}.csv"), index=False)
            preds += predictions_table(fly, ev)
        pd.DataFrame(preds).to_csv(os.path.join(self.dir, "model", "gui_predictions.csv"), index=False)
        self.db = os.path.join(self.tmp.name, "leg_annotations.db")
        self.saved = (lv.LEG_MOVEMENTS_DIR, lv.LEG_DB, lab_paths.LEG_GUI_PREDICTIONS, lab_paths.LEG_MODEL_QUEUE)
        lv.LEG_MOVEMENTS_DIR, lv.LEG_DB, lab_paths.LEG_GUI_PREDICTIONS, lab_paths.LEG_MODEL_QUEUE = self.dir, self.db, None, None
        lv._PREDICTIONS.update(stamp=None, df=None, error=None)
        lv._CACHE.clear()
        lv._TRACES.clear()
        app = Flask(__name__)
        app.secret_key = "test"
        lv.register_leg_validation(app)
        self.client = app.test_client()

    def tearDown(self):
        lv.LEG_MOVEMENTS_DIR, lv.LEG_DB, lab_paths.LEG_GUI_PREDICTIONS, lab_paths.LEG_MODEL_QUEUE = self.saved
        lv._PREDICTIONS.update(stamp=None, df=None, error=None)
        lv._TRACES.clear()
        self.tmp.cleanup()

    def get(self, path, **params):
        r = self.client.get(path, query_string=params)
        self.assertEqual(r.status_code, 200, r.data[:300])
        return r.get_json()

    def review(self, fly, event, **review):
        ev = lv.fly_events(fly).set_index("event").loc[event]
        r = self.client.post("/api/legs/annotate", json={"fly": fly, "event": int(event), "start": float(ev["start"]),
                                                         "end": float(ev["end"]), "leg": ev["leg"], **review})
        self.assertEqual(r.status_code, 200, r.get_json())
        return r.get_json()

    # ── detector v1 / v2 ──
    def test_detector_version_and_filter(self):
        rows = self.get("/api/legs/events", fly=A)
        self.assertEqual([r["detector_version"] for r in rows], ["v1"] * N1 + ["v2"] * N2)
        self.assertNotIn("detector", rows[0])
        v2 = self.get("/api/legs/events", fly=A, detector="v2")
        self.assertEqual({r["event"] for r in v2}, set(range(N1, N1 + N2)))
        sample = self.get("/api/legs/events", sample=100, seed=3, detector="v1")
        self.assertEqual(len(sample), 2 * N1)
        self.assertTrue(all(r["detector_version"] == "v1" for r in sample))
        # the same seed and filter: the same queue
        self.assertEqual([r["event"] for r in sample], [r["event"] for r in self.get("/api/legs/events", sample=100, seed=3,
                                                                                      detector="v1")])
        r = self.client.get("/api/legs/events", query_string={"fly": A, "detector": "v3"})
        self.assertEqual(r.status_code, 400)
        flies = {f["fly"]: f for f in self.get("/api/legs/flies")["flies"]}
        self.assertEqual(flies[A]["by_detector"], {"v1": N1, "v2": N2})
        self.assertEqual(flies[A]["events"], N1 + N2)

    def test_older_tables_without_detector(self):
        path = os.path.join(self.dir, "events", f"{A}.csv")
        pd.read_csv(path).drop(columns="detector").to_csv(path, index=False)
        rows = self.get("/api/legs/events", fly=A)
        # not said by the table: the predictions file's
        self.assertEqual([r["detector_version"] for r in rows], ["v1"] * N1 + ["v2"] * N2)
        self.assertEqual(len(self.get("/api/legs/events", fly=A, detector="v1")), N1 + N2)   # unknown counts as v1

    def test_keypoints_detector_version(self):
        events = self.get("/api/legs/keypoints", fly=A)["events"]
        self.assertEqual(len(events), N1 + N2)
        self.assertTrue(all(e["detector"] is True for e in events))      # in the detector's table (not only in the file)
        self.assertEqual([e["detector_version"] for e in events], ["v1"] * N1 + ["v2"] * N2)

    # ── empty touch columns of v2 events: no call, never "no" ──
    def test_empty_touch_columns_are_no_call(self):
        events = self.get("/api/legs/keypoints", fly=A)["events"]
        for e in events:
            p = e["prediction"]
            if e["detector_version"] == "v2":
                self.assertIsNone(p["p_touch"])
                self.assertIsNone(p["touch_call"])
                self.assertIsNone(p["p_partner_touch"])
                self.assertIsNone(p["partner_touch_call"])
                self.assertEqual(p["detector"], "v2")
            else:
                self.assertEqual(p["touch_call"], 1 if p["rejection_call"] == 1 else None)
                self.assertEqual(p["partner_touch_call"], 0)
        # a review saying the leg does not touch is not compared with the missing call (no disagreement, no agreement)
        answer = self.review(A, N1 + 1, verdict="middle", which_leg="left", touches="no")
        self.assertIsNone(answer["compare"]["touch"])
        self.assertNotIn("touch", answer["compare"]["disagree"])
        self.assertEqual(self.get("/api/legs/events", which="disagreements", sample=10), [])
        # v2 events are difficult only by p_middle, never by a missing p_touch
        difficult = self.get("/api/legs/events", fly=A, which="difficult")
        self.assertEqual({r["event"] for r in difficult}, {e for e in range(N1 + N2) if e % 3 == 0})

    # ── batch lookup ──
    def test_predictions_of_matches_one_by_one(self):
        ev = lv.fly_events(B)
        preds, _ = lv.predictions()
        batch = lv.predictions_of([B] * len(ev), ev["start"], ev["end"])
        single = [lv._prediction_of(preds, B, s, e) for s, e in zip(ev["start"], ev["end"])]
        self.assertEqual(batch, single)
        self.assertEqual(lv.predictions_of([B], [1.0], [2.0]), [None])
        self.assertTrue(all(b is not None for b in batch))

    def test_unreviewed_rows_have_no_compare(self):
        self.review(A, 0, verdict="middle", which_leg="left", touches="yes")
        rows = {r["event"]: r for r in self.get("/api/legs/events", fly=A)}
        self.assertIsNotNone(rows[0]["compare"])
        self.assertIsNone(rows[1]["compare"])
        self.assertIsNotNone(rows[1]["prediction"])
        self.assertEqual(rows[1]["amplitude"], 0.1235)     # rounded: smaller answers
        # the reviewed first, then the others
        sample = self.get("/api/legs/events", sample=5, seed=1)
        self.assertEqual((sample[0]["fly"], sample[0]["event"]), (A, 0))
        self.assertEqual(len(sample), 6)

    # ── caches made again when a file changes ──
    def test_caches_follow_the_files(self):
        self.assertEqual(len(lv._all_events()), 2 * (N1 + N2))
        first = lv.difficult_events()
        self.assertIs(lv.difficult_events(), first)        # kept
        path = os.path.join(self.dir, "events", f"{B}.csv")
        ev = pd.read_csv(path)
        ev.iloc[:5].to_csv(path, index=False)
        st = os.stat(path)
        os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10 ** 9))
        self.assertEqual(len(lv._all_events()), N1 + N2 + 5)
        self.assertIsNot(lv.difficult_events(), first)
        self.assertEqual(lv.fly_counts()[B][0], 5)
        self.assertEqual({f["fly"]: f["events"] for f in self.get("/api/legs/flies")["flies"]}[B], 5)

    def test_trace_cache_is_bounded(self):
        flies = [f"FlyHostel9_3X_2030-01-01_17-00-00__{k:02d}" for k in range(1, lv.TRACE_CACHE_FLIES + 3)]
        for fly in flies:
            events_table(0).to_csv(os.path.join(self.dir, "events", f"{fly}.csv"), index=False)
            t = pd.DataFrame({"event": np.repeat([0, 1], 5), "t": np.tile(np.arange(5) / 30, 2), "speed": 0.1})
            for leg in lv.LEGS:
                t[leg] = 0.05
                t[f"stroke_{leg}"] = 0
            t.to_feather(os.path.join(self.dir, "traces", f"{fly}.feather"))
        for fly in flies:
            trace = self.get("/api/legs/trace", fly=fly, event=1)
            self.assertEqual(len(trace["t"]), 5)
        self.assertEqual(len(lv._TRACES), lv.TRACE_CACHE_FLIES)
        self.assertEqual([os.path.basename(p)[:-8] for p in lv._TRACES], flies[-lv.TRACE_CACHE_FLIES:])

    def test_gzip_when_asked(self):
        rows = [{"fly": A, "x": i, "v": 0.5} for i in range(5000)]
        app = Flask(__name__)
        with app.test_request_context(headers={"Accept-Encoding": "gzip, deflate"}):
            r = lv.json_answer(rows)
            self.assertEqual(r.headers["Content-Encoding"], "gzip")
            self.assertEqual(json.loads(gzip.decompress(r.get_data())), rows)
        with app.test_request_context():
            r = lv.json_answer(rows)
            self.assertNotIn("Content-Encoding", r.headers)
            self.assertEqual(json.loads(r.get_data()), rows)
        with app.test_request_context(headers={"Accept-Encoding": "gzip"}):
            self.assertNotIn("Content-Encoding", lv.json_answer(rows[:3]).headers)   # small: as is
            self.assertEqual(json.loads(lv.json_answer([np.float64(1.5), np.int64(2), pd.NA]).get_data()), [1.5, 2, None])


@unittest.skipUnless(REAL, "no real leg-movement files (or LEG_REAL=0)")
class RealLegData(unittest.TestCase):
    """The real files, read only; reviews from a scratch copy of nothing (a new empty database)"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.saved = (lv.LEG_DB,)
        lv.LEG_DB = os.path.join(self.tmp.name, "leg_annotations.db")
        app = Flask(__name__)
        app.secret_key = "test"
        lv.register_leg_validation(app)
        self.client = app.test_client()

    def tearDown(self):
        (lv.LEG_DB,) = self.saved
        self.tmp.cleanup()

    def test_difficult_is_the_queue_file(self):
        queue = os.path.join(lv.LEG_MOVEMENTS_DIR, "model", "difficult_queue.csv")
        df = lv.difficult_events()
        if os.path.exists(queue):
            q = pd.read_csv(queue, usecols=["fly", "event"])
            mine = set(zip(df["fly"], df["event"]))
            self.assertTrue(set(zip(q["fly"], q["event"])) <= mine)
            self.assertLessEqual(len(mine) - len(q), 0.01 * len(q))
        everything = lv._all_events()
        if everything["detector"].notna().all():
            self.assertTrue(set(everything["detector"]) <= set(lv.DETECTORS))
        t = time.time()
        r = self.client.get("/api/legs/events", query_string={"sample": 10 ** 6, "seed": 1, "which": "difficult"},
                            headers={"Accept-Encoding": "gzip"})
        took = time.time() - t
        self.assertEqual(r.status_code, 200)
        rows = json.loads(gzip.decompress(r.get_data()) if r.headers.get("Content-Encoding") == "gzip" else r.get_data())
        self.assertEqual(len(rows), len(df))
        print(f"\n  difficult: {len(rows)} rows in {took:.1f} s, {len(r.get_data()) / 1e6:.1f} MB sent", flush=True)
        self.assertLess(took, 30)


if __name__ == "__main__":
    unittest.main()
