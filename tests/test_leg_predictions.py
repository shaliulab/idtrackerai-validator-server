"""The Leg movements tab's classifier predictions (model/gui_predictions.csv): comparison with the reviews, the selections
disagreements and difficult, a missing / rewritten / half-written file. On tests/data/leg_movements (real detector events of two
flies, predictions made up to hit every rule) copied to a temporary folder, with a temporary leg_annotations.db:
python -m unittest tests.test_leg_predictions"""
import os
import shutil
import sqlite3
import tempfile
import time
import unittest

from flask import Flask

from idtrackerai_validator_server import lab_paths
from idtrackerai_validator_server import leg_validation as lv

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "leg_movements")
A = "FlyHostel4_12X_2026-11-20_17-00-00__04"
B = "FlyHostel4_12X_2026-11-20_17-00-00__05"
PRED = {"p_middle": 0.9, "rejection_call": 1, "p_touch": 0.8, "touch_call": 1, "side_call": "left",
        "middle_threshold": 0.5, "touch_threshold": 0.35, "oof": 1}

# reviews saved in setUp: event of fly A -> (verdict, which_leg, touches)
REVIEWS = {
    0: ("middle", "left", "yes"),        # all agree
    1: ("pose_error", None, None),       # rejection disagrees (p 0.9: margin 0.8)
    2: ("middle", "left", "yes"),        # rejection disagrees (p 0.2: margin 0.6); no touch call; side agrees
    3: ("middle", "right", "no"),        # touch disagrees (p_touch 0.4: margin 0.077)
    4: ("middle", "left", "graze"),      # touch (p_touch 0.3: 0.143) and side (both vs left: rejection margin 0.4) disagree
    8: ("unsure", None, None),           # not compared
    9: ("middle", "left", "no_partner"), # touch not compared; in-sample prediction (oof 0)
}


class LegPredictionsTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = os.path.join(self.tmp.name, "leg_movements")
        shutil.copytree(DATA, self.dir)
        self.db = os.path.join(self.tmp.name, "leg_annotations.db")
        self.saved = (lv.LEG_MOVEMENTS_DIR, lv.LEG_DB, lab_paths.LEG_GUI_PREDICTIONS)
        lv.LEG_MOVEMENTS_DIR, lv.LEG_DB, lab_paths.LEG_GUI_PREDICTIONS = self.dir, self.db, None
        lv._PREDICTIONS.update(stamp=None, df=None, error=None)
        lv._CACHE.clear()
        app = Flask(__name__)
        app.secret_key = "test"
        lv.register_leg_validation(app)
        self.client = app.test_client()
        events = lv.fly_events(A).set_index("event")
        for event, (verdict, which_leg, touches) in REVIEWS.items():
            r = self.post(A, events, event, verdict=verdict, which_leg=which_leg, touches=touches)
            self.assertEqual(r.status_code, 200, r.get_json())
            time.sleep(0.002)     # distinct reviewed_at: the review order of the sample selections

    def tearDown(self):
        lv.LEG_MOVEMENTS_DIR, lv.LEG_DB, lab_paths.LEG_GUI_PREDICTIONS = self.saved
        lv._PREDICTIONS.update(stamp=None, df=None, error=None)
        self.tmp.cleanup()

    def post(self, fly, events, event, **review):
        row = events.loc[event]
        return self.client.post("/api/legs/annotate", json={"fly": fly, "event": int(event), "start": float(row["start"]),
                                                            "end": float(row["end"]), "leg": row["leg"], **review})

    def events(self, **params):
        r = self.client.get("/api/legs/events", query_string=params)
        self.assertEqual(r.status_code, 200, r.get_json())
        return r.get_json()

    # ── comparison rules ──
    def test_compare_rules(self):
        c = lv.compare_predictions
        self.assertEqual(c(PRED, {"verdict": "middle"})["rejection"], True)
        self.assertEqual(c(PRED, {"verdict": "groom"})["rejection"], False)
        self.assertEqual(c({**PRED, "rejection_call": 0}, {"verdict": "walk"})["rejection"], True)
        self.assertIsNone(c(PRED, {"verdict": "unsure"})["rejection"])
        self.assertIsNone(c(PRED, {"verdict": None, "which_leg": "left"})["rejection"])
        # touch: only for a middle verdict; yes / graze = touch, no = not, no_partner / empty: not compared
        self.assertTrue(c(PRED, {"verdict": "middle", "touches": "yes"})["touch"])
        self.assertTrue(c(PRED, {"verdict": "middle", "touches": "graze"})["touch"])
        self.assertFalse(c(PRED, {"verdict": "middle", "touches": "no"})["touch"])
        self.assertIsNone(c(PRED, {"verdict": "middle", "touches": "no_partner"})["touch"])
        self.assertIsNone(c(PRED, {"verdict": "middle", "touches": None})["touch"])
        self.assertIsNone(c(PRED, {"verdict": "groom", "touches": "no"})["touch"])
        self.assertIsNone(c({**PRED, "touch_call": None}, {"verdict": "middle", "touches": "no"})["touch"])
        # side
        self.assertTrue(c(PRED, {"which_leg": "left"})["side"])
        self.assertFalse(c(PRED, {"which_leg": "both"})["side"])
        self.assertIsNone(c(PRED, {"which_leg": None})["side"])
        # nothing to compare without a review
        self.assertEqual(c(PRED, None)["disagree"], [])
        # confidence: the margin over the room on that side of the threshold (0.9 vs 0.5 -> 0.8; p_touch 0.1 vs 0.35 -> 0.714)
        d = c({**PRED, "touch_call": 0, "p_touch": 0.1}, {"verdict": "middle", "touches": "yes", "which_leg": "right"})
        self.assertEqual(d["disagree"], ["touch", "side"])
        self.assertAlmostEqual(d["margins"]["touch"], 0.25 / 0.35, places=3)
        self.assertAlmostEqual(d["confidence"], 0.8, places=3)

    def test_in_sample(self):
        review = {"verdict": "middle", "reviewed_at": "2026-11-01T10:00:00"}
        self.assertTrue(lv.compare_predictions({**PRED, "oof": 0}, review, "2026-11-30T20:00:00")["in_sample"])
        self.assertFalse(lv.compare_predictions({**PRED, "oof": 1}, review, "2026-11-30T20:00:00")["in_sample"])
        self.assertFalse(lv.compare_predictions({**PRED, "oof": 0}, review, "2026-10-30T20:00:00")["in_sample"])
        self.assertFalse(lv.compare_predictions({**PRED, "oof": 0}, {"which_leg": "left", "reviewed_at": "2026-11-01"},
                                                "2026-11-30")["in_sample"])

    def test_difficult_rule(self):
        self.assertTrue(lv.is_difficult({**PRED, "p_middle": 0.35}))
        self.assertTrue(lv.is_difficult({**PRED, "p_middle": 0.65}))
        self.assertFalse(lv.is_difficult({**PRED, "p_middle": 0.66, "p_touch": 0.9}))
        self.assertTrue(lv.is_difficult({**PRED, "p_middle": 0.9, "p_touch": 0.2}))    # |0.2 - 0.35| = 0.15
        self.assertFalse(lv.is_difficult({**PRED, "p_middle": 0.9, "p_touch": 0.6}))
        # thresholds come from the file
        self.assertTrue(lv.is_difficult({**PRED, "p_middle": 0.8, "middle_threshold": 0.7, "p_touch": 0.9}))

    # ── what the events carry ──
    def test_events_carry_predictions_and_marks(self):
        rows = {r["event"]: r for r in self.events(fly=A)}
        self.assertEqual(rows[0]["compare"]["disagree"], [])
        self.assertEqual(rows[1]["compare"]["disagree"], ["rejection"])
        self.assertEqual(rows[4]["compare"]["disagree"], ["touch", "side"])
        self.assertEqual(rows[9]["prediction"]["oof"], 0)
        self.assertFalse(rows[9]["compare"]["in_sample"])       # reviewed after the predictions file was written
        self.assertFalse(rows[0]["compare"]["in_sample"])       # oof 1
        self.assertIsNone(rows[9]["compare"]["touch"])
        self.assertEqual(rows[8]["compare"]["disagree"], [])
        self.assertIsNone(rows[10]["prediction"])                # no row in the file
        self.assertEqual(rows[5]["prediction"]["rejection_call"], 0)
        self.assertIsNone(rows[5]["prediction"]["touch_call"])  # not a rejection: no touch call
        self.assertEqual(rows[0]["prediction"]["model_version"], "test-rf-2026-12-01")
        info = self.client.get("/api/legs/predictions").get_json()
        self.assertTrue(info["available"])
        self.assertEqual((info["middle_threshold"], info["touch_threshold"]), (0.5, 0.35))
        self.assertEqual(info["model_versions"], ["test-rf-2026-12-01"])

    def test_save_updates_marks_and_reviewed_at(self):
        events = lv.fly_events(A).set_index("event")
        before = {r["event"]: r for r in self.events(fly=A)}[1]["reviewed_at"]
        time.sleep(0.01)
        r = self.post(A, events, 1, verdict="middle", which_leg="right", touches="no").get_json()
        self.assertEqual(r["compare"]["disagree"], [])
        row = {r["event"]: r for r in self.events(fly=A)}[1]
        self.assertGreater(row["reviewed_at"], before)
        r = self.post(A, events, 1).get_json()                   # empty review: deleted, nothing to compare
        self.assertTrue(r["deleted"])
        self.assertEqual(r["compare"]["disagree"], [])
        with sqlite3.connect(self.db) as c:
            tables = [t for (t,) in c.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        self.assertEqual(tables, ["leg_annotations"])

    # ── selections ──
    def test_disagreements(self):
        order = [(r["fly"], r["event"]) for r in self.events(sample=5, which="disagreements")]
        self.assertEqual(order, [(A, 1), (A, 2), (A, 4), (A, 3)])          # all of them (not sampled), most confident first
        self.assertEqual([r["event"] for r in self.events(sample=5, which="disagreements", disagree="rejection")], [1, 2])
        self.assertEqual([r["event"] for r in self.events(sample=5, which="disagreements", disagree="touch")], [4, 3])
        self.assertEqual([r["event"] for r in self.events(sample=5, which="disagreements", disagree="side")], [4])
        self.assertEqual([r["event"] for r in self.events(fly=B, which="disagreements")], [])
        self.assertEqual(self.client.get("/api/legs/events?sample=5&which=disagreements&disagree=x").status_code, 400)

    def test_difficult(self):
        difficult = {(A, 3), (A, 4), (A, 5), (A, 6), (A, 11), (B, 0), (B, 2)}
        rows = self.events(sample=50, seed=7, which="difficult")
        self.assertEqual({(r["fly"], r["event"]) for r in rows}, difficult)
        # the reviewed ones first, in review order, then the others in the seed's order
        self.assertEqual([(r["fly"], r["event"]) for r in rows[:2]], [(A, 3), (A, 4)])
        self.assertTrue(all(r["verdict"] is None for r in rows[2:]))
        again = self.events(sample=50, seed=7, which="difficult")
        self.assertEqual([(r["fly"], r["event"]) for r in again], [(r["fly"], r["event"]) for r in rows])
        self.assertEqual(len(self.events(sample=2, seed=7, which="difficult")), 4)     # 2 reviewed + 2 to review
        orders = {tuple((r["fly"], r["event"]) for r in self.events(sample=50, seed=s, which="difficult")[2:]) for s in range(6)}
        self.assertGreater(len(orders), 1)
        self.assertEqual({r["event"] for r in self.events(fly=B, which="difficult")}, {0, 2})

    # ── the file ──
    def test_missing_file(self):
        os.remove(os.path.join(self.dir, "model", "gui_predictions.csv"))
        rows = self.events(fly=A)
        self.assertEqual(len(rows), 12)
        self.assertTrue(all(r["prediction"] is None and r["compare"] is None for r in rows))
        info = self.client.get("/api/legs/predictions").get_json()
        self.assertFalse(info["available"])
        self.assertIsNone(info["error"])
        for which in ("disagreements", "difficult"):
            self.assertEqual(self.client.get(f"/api/legs/events?sample=5&which={which}").status_code, 404)
        events = lv.fly_events(A).set_index("event")
        r = self.post(A, events, 7, verdict="middle").get_json()
        self.assertIsNone(r["compare"])
        self.assertEqual(len(self.events(sample=50, which="all")), 15)          # the other selections as before

    def test_cache(self):
        path = os.path.join(self.dir, "model", "gui_predictions.csv")
        reads = []
        original = lv._read_predictions
        lv._read_predictions = lambda p: reads.append(p) or original(p)
        lv._PREDICTIONS.update(stamp=None, df=None, error=None)
        try:
            lv.predictions(); lv.predictions()
            self.assertEqual(len(reads), 1)                     # read once while the file is unchanged
            text = open(path).read()
            with open(path, "w") as f:                           # rewritten: event 1 is no longer a rejection
                f.write(text.replace("47045.256,47046.065,0.9,1,0.1,0,right", "47045.256,47046.065,0.1,0,,,right"))
            st = os.stat(path)
            os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
            row = {r["event"]: r for r in self.events(fly=A)}[1]
            self.assertEqual(len(reads), 2)
            self.assertEqual(row["prediction"]["rejection_call"], 0)
            self.assertEqual(row["compare"]["disagree"], [])
            with open(path, "w") as f:                           # half written: the last good copy stays, with the error
                f.write("fly,eve")
            df, error = lv.predictions()
            self.assertIsNotNone(df)
            self.assertIn("cannot read", error)
            self.assertIn("cannot read", self.client.get("/api/legs/predictions").get_json()["error"])
        finally:
            lv._read_predictions = original


if __name__ == "__main__":
    unittest.main()
