"""The Ethograms tab's leg events (/api/legs/keypoints, leg_validation.fly_keypoints): every event of a fly with its prediction,
the partner-touch columns (optional), the pose contact of contact_timing.csv (optional, may be half written) and the review. On
tests/data/leg_movements copied to a temporary folder, with a temporary leg_annotations.db:
python -m unittest tests.test_leg_keypoints"""
import os
import shutil
import tempfile
import unittest

import pandas as pd
from flask import Flask

from idtrackerai_validator_server import lab_paths
from idtrackerai_validator_server import leg_validation as lv

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "leg_movements")
A = "FlyHostel4_12X_2026-11-20_17-00-00__04"
B = "FlyHostel4_12X_2026-11-20_17-00-00__05"
CONTACTS = ("fly,event,leg_contact_before,partner_contact_before,leg_contact_during,partner_contact_during,leg_contact_after,"
            "partner_contact_after\n"
            f"{A},0,14,25,6,8,1,0\n"
            f"{A},1,0,0,2,0,0,3\n")


class LegKeypointsTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = os.path.join(self.tmp.name, "leg_movements")
        shutil.copytree(DATA, self.dir)
        self.db = os.path.join(self.tmp.name, "leg_annotations.db")
        self.pred = os.path.join(self.dir, "model", "gui_predictions.csv")
        self.contact = os.path.join(self.dir, "model", "contact_timing.csv")
        self.saved = (lv.LEG_MOVEMENTS_DIR, lv.LEG_DB, lab_paths.LEG_GUI_PREDICTIONS, lab_paths.LEG_CONTACT_TIMING)
        lv.LEG_MOVEMENTS_DIR, lv.LEG_DB, lab_paths.LEG_GUI_PREDICTIONS, lab_paths.LEG_CONTACT_TIMING = self.dir, self.db, None, None
        lv._PREDICTIONS.update(stamp=None, df=None, error=None)
        lv._CONTACTS.update(stamp=None, df=None, error=None)
        lv._CACHE.clear()
        app = Flask(__name__)
        app.secret_key = "test"
        lv.register_leg_validation(app)
        self.client = app.test_client()

    def tearDown(self):
        lv.LEG_MOVEMENTS_DIR, lv.LEG_DB, lab_paths.LEG_GUI_PREDICTIONS, lab_paths.LEG_CONTACT_TIMING = self.saved
        lv._PREDICTIONS.update(stamp=None, df=None, error=None)
        lv._CONTACTS.update(stamp=None, df=None, error=None)
        self.tmp.cleanup()

    def get(self, fly=A):
        r = self.client.get(f"/api/legs/keypoints?fly={fly}")
        self.assertEqual(r.status_code, 200, r.get_json())
        return r.get_json()

    def by_event(self, d):
        return {e["event"]: e for e in d["events"]}

    def write_predictions(self, change):
        df = pd.read_csv(self.pred)
        df = change(df)
        df.to_csv(self.pred, index=False)
        os.utime(self.pred, ns=(os.stat(self.pred).st_mtime_ns + 10**9,) * 2)

    def test_events_in_time_order_with_predictions(self):
        d = self.get()
        starts = [e["start"] for e in d["events"]]
        self.assertEqual(starts, sorted(starts))
        detector = pd.read_csv(os.path.join(self.dir, "events", f"{A}.csv"))
        self.assertEqual(len(d["events"]), len(detector))       # every prediction of A is a detector event
        e0 = self.by_event(d)[0]
        self.assertTrue(e0["scored"])
        self.assertEqual(e0["prediction"]["rejection_call"], 1)
        self.assertEqual(e0["prediction"]["touch_call"], 1)
        self.assertEqual(e0["prediction"]["side_call"], "left")
        self.assertEqual(e0["leg"], "mL")
        # no partner columns in this file: none, never an error
        self.assertIsNone(e0["prediction"]["p_partner_touch"])
        self.assertIsNone(e0["prediction"]["partner_touch_call"])
        self.assertEqual(e0["prediction"]["partner_touch_threshold"], lv.PARTNER_TOUCH_THRESHOLD)
        # no contact_timing.csv
        self.assertFalse(d["contacts"]["available"])
        self.assertIsNone(d["contacts"]["error"])
        self.assertIsNone(e0["contact"])
        self.assertIsNone(e0["review"])
        # a rejection without touch score has no touch call; a non rejection's touch call is dropped
        e2 = self.by_event(d)[2]
        self.assertEqual(e2["prediction"]["rejection_call"], 0)
        self.assertIsNone(e2["prediction"]["touch_call"])

    def test_unscored_events_and_unknown_fly(self):
        d = self.get(B)
        scored = [e for e in d["events"] if e["scored"]]
        self.assertTrue(all(e["prediction"] is None for e in d["events"] if not e["scored"]))
        self.assertGreaterEqual(len(d["events"]), len(scored))
        self.assertEqual(self.get("FlyHostel4_12X_2026-11-20_17-00-00__09")["events"], [])
        self.assertEqual(self.client.get("/api/legs/keypoints?fly=../etc").status_code, 400)

    def test_partner_touch_columns(self):
        def add(df):
            df["p_partner_touch"] = 0.1
            df.loc[df["event"] == 0, "p_partner_touch"] = 0.93
            df["partner_touch_call"] = (df["p_partner_touch"] >= 0.4).astype(float)
            df.loc[df["event"] == 1, ["p_partner_touch", "partner_touch_call"]] = None    # no touch features: no call
            return df
        self.write_predictions(add)
        ev = self.by_event(self.get())
        self.assertEqual(ev[0]["prediction"]["partner_touch_call"], 1)
        self.assertAlmostEqual(ev[0]["prediction"]["p_partner_touch"], 0.93)
        self.assertIsNone(ev[1]["prediction"]["partner_touch_call"])
        self.assertIsNone(ev[1]["prediction"]["p_partner_touch"])
        self.assertEqual(ev[2]["prediction"]["partner_touch_call"], 0)

    def test_partner_call_derived_without_its_column(self):
        def add(df):
            df["p_partner_touch"] = 0.39
            df.loc[df["event"] == 0, "p_partner_touch"] = 0.41
            return df
        self.write_predictions(add)
        ev = self.by_event(self.get())
        self.assertEqual(ev[0]["prediction"]["partner_touch_call"], 1)
        self.assertEqual(ev[1]["prediction"]["partner_touch_call"], 0)

    def test_contact_timing(self):
        with open(self.contact, "w") as f:
            f.write(CONTACTS)
        d = self.get()
        self.assertTrue(d["contacts"]["available"])
        ev = self.by_event(d)
        c0, c1 = ev[0]["contact"], ev[1]["contact"]
        self.assertEqual(c0["leg"]["before"], {"frames": 14, "yes": True})
        self.assertEqual(c0["leg"]["after"], {"frames": 1, "yes": False})      # 1 frame: below CONTACT_MIN_FRAMES
        self.assertEqual(c1["leg"]["during"], {"frames": 2, "yes": True})      # 2 frames: yes
        self.assertEqual(c1["partner"]["after"], {"frames": 3, "yes": True})
        self.assertIsNone(ev[2]["contact"])                                     # not in the file (yet)

    def test_contact_timing_missing_columns_and_half_written(self):
        with open(self.contact, "w") as f:
            f.write(f"fly,event,leg_contact_during\n{A},0,5\n")
        c0 = self.by_event(self.get())[0]["contact"]
        self.assertEqual(c0["leg"]["during"]["yes"], True)
        self.assertIsNone(c0["leg"]["before"])
        self.assertIsNone(c0["partner"]["during"])
        # being rewritten: not readable -> the last good copy and the error
        with open(self.contact, "w") as f:
            f.write("garbage\n\x00\x01")
        d = self.get()
        self.assertIsNotNone(d["contacts"]["error"])
        self.assertEqual(self.by_event(d)[0]["contact"]["leg"]["during"]["frames"], 5)

    def test_contact_timing_path_from_lab_paths(self):
        other = os.path.join(self.tmp.name, "elsewhere.csv")
        with open(other, "w") as f:
            f.write(CONTACTS)
        lab_paths.LEG_CONTACT_TIMING = other
        d = self.get()
        self.assertEqual(d["contacts"]["path"], other)
        self.assertTrue(self.by_event(d)[0]["contact"]["partner"]["before"]["yes"])

    def test_review_joined(self):
        e = self.by_event(self.get())[3]
        r = self.client.post("/api/legs/annotate", json={"fly": A, "event": 3, "start": e["start"], "end": e["end"], "leg": e["leg"],
                                                         "verdict": "middle", "touches": "graze", "touched_by_partner": "yes"})
        self.assertEqual(r.status_code, 200)
        review = self.by_event(self.get())[3]["review"]
        self.assertEqual((review["verdict"], review["touches"], review["touched_by_partner"]), ("middle", "graze", "yes"))
        self.assertIsNone(self.by_event(self.get())[4]["review"])

    def test_no_predictions_file(self):
        os.remove(self.pred)
        d = self.get()
        self.assertFalse(d["predictions"]["available"])
        self.assertTrue(d["events"])
        self.assertFalse(any(e["scored"] for e in d["events"]))


if __name__ == "__main__":
    unittest.main()
