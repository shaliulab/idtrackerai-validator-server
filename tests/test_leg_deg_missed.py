"""The Leg movements tab's queue "deepethogram bouts missed by the detector" (selection deg_missed, model/deg_missed_queue.csv):
rows read in file order, empty p_middle, why / clip parsed, synthetic event ids never matched to detector events (movements,
predictions, traces), verdicts saved and read back keyed on fly + start + end, also for a fly without detector output.
On tests/data/leg_movements copied to a temporary folder, with a temporary leg_annotations.db; the last test reads the real queue
($LEG_MOVEMENTS_DIR, read only; skipped when it is not there):
python -m unittest tests.test_leg_deg_missed"""
import os
import shutil
import sqlite3
import tempfile
import unittest

import pandas as pd
from flask import Flask

from idtrackerai_validator_server import lab_paths
from idtrackerai_validator_server import leg_validation as lv

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "leg_movements")
A = "FlyHostel4_12X_2026-11-20_17-00-00__04"          # has detector events (tests/data)
C = "FlyHostel1_2X_2025-02-11_14-00-00__02"           # only in the deepethogram queue
QUEUE = f"""fly,event,start,end,leg,p_middle,model,frame_start,frame_end
{C},900000,77980.637,77981.57,both,,deepethogram bout missed: too few strokes (FlyHostel1_2X_2025-02-11_14-00-00_rejections_10155885_10161993_001_02),10156402,10156542
{A},900001,47100.5,47101.25,both,,deepethogram bout missed: excursion too small (FlyHostel4_12X_2026-11-20_17-00-00_rejections_1_2_001_04),,
{A},900002,47030.0,47030.5,both,,deepethogram bout missed: body moving,1500,1523
not_a_fly,900003,1.0,2.0,both,,deepethogram bout missed: other (x),1,2
{A},900004,,47031.0,both,,deepethogram bout missed: no pose (y),3,4
"""
# the first version of the file, without frame_start / frame_end
OLD_QUEUE = "\n".join(",".join(line.split(",")[:7]) if i == 0 else line.rsplit(",", 2)[0]
                      for i, line in enumerate(QUEUE.splitlines())) + "\n"
REAL = os.path.join(lab_paths.LEG_MOVEMENTS_DIR, "model", "deg_missed_queue.csv")


class LegDegMissedTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = os.path.join(self.tmp.name, "leg_movements")
        shutil.copytree(DATA, self.dir)
        with open(os.path.join(self.dir, "model", "deg_missed_queue.csv"), "w") as f:
            f.write(QUEUE)
        # movements.csv with a detector event numbered as a synthetic id: it must not reach the deepethogram bout
        pd.DataFrame({"fly": [A, A], "event": [900001, 0], "p_middle": [0.99, 0.8], "movement": [True, True],
                      "near": [False, True], "partner": [None, "x"]}).to_csv(
            os.path.join(self.dir, "model", "movements.csv"), index=False)
        # a prediction at the very times of a deepethogram bout: not looked up for it
        preds = pd.read_csv(os.path.join(self.dir, "model", "gui_predictions.csv"))
        extra = preds.iloc[[0]].assign(event=900001, start=47100.5, end=47101.25)
        pd.concat([preds, extra]).to_csv(os.path.join(self.dir, "model", "gui_predictions.csv"), index=False)
        self.db = os.path.join(self.tmp.name, "leg_annotations.db")
        self.saved = (lv.LEG_MOVEMENTS_DIR, lv.LEG_DB, lab_paths.LEG_GUI_PREDICTIONS, lab_paths.LEG_DEG_MISSED_QUEUE)
        lv.LEG_MOVEMENTS_DIR, lv.LEG_DB, lab_paths.LEG_GUI_PREDICTIONS, lab_paths.LEG_DEG_MISSED_QUEUE = self.dir, self.db, None, None
        lv._PREDICTIONS.update(stamp=None, df=None, error=None)
        lv._CACHE.clear()
        app = Flask(__name__)
        app.secret_key = "test"
        lv.register_leg_validation(app)
        self.client = app.test_client()

    def tearDown(self):
        lv.LEG_MOVEMENTS_DIR, lv.LEG_DB, lab_paths.LEG_GUI_PREDICTIONS, lab_paths.LEG_DEG_MISSED_QUEUE = self.saved
        lv._PREDICTIONS.update(stamp=None, df=None, error=None)
        lv._CACHE.clear()
        self.tmp.cleanup()

    def events(self, **params):
        r = self.client.get("/api/legs/events", query_string=params)
        self.assertEqual(r.status_code, 200, r.get_json())
        return r.get_json()

    def save(self, row, **review):
        r = self.client.post("/api/legs/annotate", json={"fly": row["fly"], "event": row["event"], "start": row["start"],
                                                         "end": row["end"], "leg": row["leg"], **review})
        self.assertEqual(r.status_code, 200, r.get_json())
        return r.get_json()

    def test_path_in_lab_paths(self):
        self.assertEqual(lv.deg_missed_path(), os.path.join(self.dir, "model", "deg_missed_queue.csv"))
        lab_paths.LEG_DEG_MISSED_QUEUE = "/elsewhere/q.csv"
        self.assertEqual(lv.deg_missed_path(), "/elsewhere/q.csv")
        lab_paths.LEG_DEG_MISSED_QUEUE = None

    def test_read(self):
        q = lv.deg_missed_queue()
        # bad fly and missing start dropped, file order kept
        self.assertEqual(q["event"].tolist(), [900000, 900001, 900002])
        self.assertTrue(q["p_middle"].isna().all())
        self.assertEqual(q["leg"].tolist(), ["both"] * 3)
        self.assertEqual(q.loc[0, "deg_reason"], "too few strokes")
        self.assertEqual(q.loc[0, "deg_clip"], "FlyHostel1_2X_2025-02-11_14-00-00_rejections_10155885_10161993_001_02")
        self.assertEqual(q.loc[2, "deg_reason"], "body moving")
        self.assertIsNone(q.loc[2, "deg_clip"])
        self.assertEqual((q.loc[0, "deg_first"], q.loc[0, "deg_last"]), (10155885, 10161993))
        self.assertTrue(pd.isna(q.loc[2, "deg_first"]))
        self.assertEqual((q.loc[0, "frame_start"], q.loc[0, "frame_end"]), (10156402, 10156542))
        self.assertTrue(pd.isna(q.loc[1, "frame_start"]))
        self.assertEqual(q.loc[2, "frame_start"], 1500)

    def test_read_without_frames(self):
        with open(os.path.join(self.dir, "model", "deg_missed_queue.csv"), "w") as f:
            f.write(OLD_QUEUE)
        rows = self.events(which="deg_missed", sample=1)
        self.assertEqual([r["event"] for r in rows], [900000, 900001, 900002])
        self.assertTrue(all(r["frame_start"] is None and r["frame_end"] is None for r in rows))

    def test_events_whole_queue(self):
        rows = self.events(sample=1, seed=3, which="deg_missed")       # not sampled: the whole file, in its order
        self.assertEqual([r["event"] for r in rows], [900000, 900001, 900002])
        for r in rows:
            self.assertTrue(r["deg_missed"])
            self.assertIsNone(r["p_middle"])               # empty, never NaN in the JSON
            self.assertIsNone(r["prediction"])             # not looked up, even with a prediction at the same times
            self.assertIsNone(r["movement"])               # movements.csv's event 900001 is not this bout
            self.assertIsNone(r["near"])
            self.assertIsNone(r["verdict"])
        self.assertEqual(rows[1]["deg_reason"], "excursion too small")
        self.assertEqual((rows[0]["deg_first"], rows[0]["deg_last"]), (10155885, 10161993))   # ints in the JSON
        self.assertIsNone(rows[2]["deg_first"])
        self.assertEqual([(r["frame_start"], r["frame_end"]) for r in rows],
                         [(10156402, 10156542), (None, None), (1500, 1523)])   # ints or null in the JSON
        # the detector event 0 of A still gets its movement and prediction
        detector = [r for r in self.events(fly=A, which="all") if r["event"] == 0][0]
        self.assertFalse(detector["deg_missed"])
        self.assertTrue(detector["movement"])
        self.assertIsNotNone(detector["prediction"])

    def test_events_of_one_fly(self):
        self.assertEqual([r["event"] for r in self.events(fly=C, which="deg_missed")], [900000])
        self.assertEqual([r["event"] for r in self.events(fly=A, which="deg_missed")], [900002, 900001])   # time order
        # C has no detector output: its other selections still say so
        self.assertEqual(self.client.get("/api/legs/events", query_string={"fly": C, "which": "all"}).status_code, 404)

    def test_verdict_saved_and_read_back(self):
        rows = self.events(sample=10, which="deg_missed")
        self.save(rows[0], verdict="middle", which_leg="left", touches="no", notes="a real kick")   # fly without events csv
        self.save(rows[1], verdict="groom")
        again = self.events(sample=10, which="deg_missed")
        self.assertEqual((again[0]["verdict"], again[0]["which_leg"], again[0]["touches"], again[0]["notes"]),
                         ("middle", "left", "no", "a real kick"))
        self.assertEqual(again[1]["verdict"], "groom")
        self.assertIsNone(again[2]["verdict"])
        # keyed on fly + start + end: the detector's events of A keep no verdict
        self.assertTrue(all(r["verdict"] is None for r in self.events(fly=A, which="all")))
        with sqlite3.connect(self.db) as c:
            got = c.execute("SELECT fly, start, end, event, leg, verdict FROM leg_annotations ORDER BY event").fetchall()
        self.assertEqual(got, [(C, 77980.637, 77981.57, 900000, "both", "middle"),
                               (A, 47100.5, 47101.25, 900001, "both", "groom")])
        # the export lists them (no detector columns)
        csv = self.client.get("/api/legs/export").get_data(as_text=True)
        self.assertIn("900000", csv)
        # clearing deletes
        self.save(rows[1], verdict=None)
        self.assertIsNone(self.events(sample=10, which="deg_missed")[1]["verdict"])

    def test_no_trace(self):
        r = self.client.get("/api/legs/trace", query_string={"fly": A, "event": 900001})
        self.assertEqual(r.status_code, 404)
        self.assertIn("deepethogram", r.get_json()["error"])

    def test_missing_file(self):
        os.remove(os.path.join(self.dir, "model", "deg_missed_queue.csv"))
        r = self.client.get("/api/legs/events", query_string={"sample": 10, "which": "deg_missed"})
        self.assertEqual(r.status_code, 404)
        self.assertIn("deg_missed_queue.csv", r.get_json()["error"])
        # a fly only in the (gone) queue cannot be reviewed
        r = self.client.post("/api/legs/annotate", json={"fly": C, "event": 900000, "start": 1, "end": 2, "verdict": "middle"})
        self.assertEqual(r.status_code, 404)

    @unittest.skipUnless(os.path.exists(REAL), "no real deg_missed_queue.csv")
    def test_real_queue(self):
        """The real queue (read only): 361 bouts of 69 flies, synthetic ids, none at the times of a detector event of its fly"""
        lv.LEG_MOVEMENTS_DIR = os.path.dirname(os.path.dirname(REAL))
        lv._CACHE.clear()
        q = lv.deg_missed_queue()
        raw = pd.read_csv(REAL)
        self.assertEqual(len(q), len(raw))
        self.assertTrue((q["event"] >= lv.DEG_EVENT_MIN).all())
        self.assertTrue(q["deg_reason"].notna().all())
        self.assertTrue(q["deg_clip"].notna().all())
        self.assertTrue(q["deg_first"].notna().all())
        self.assertTrue((q["deg_first"] <= q["deg_last"]).all())
        if "frame_start" in raw.columns:      # the bout's frames are inside its deepethogram clip
            self.assertTrue(q["frame_start"].notna().all())
            self.assertTrue(((q["frame_start"] >= q["deg_first"]) & (q["frame_end"] <= q["deg_last"])).all())
        clashes = []
        for fly, rows in q.groupby("fly"):
            if not os.path.exists(lv._events_path(fly)):
                continue
            ev = lv.fly_events(fly)
            self.assertTrue((ev["event"] < lv.DEG_EVENT_MIN).all(), fly)
            keys = {lv._key(s, e) for s, e in zip(ev["start"], ev["end"])}
            clashes += [(fly, s, e) for s, e in zip(rows["start"], rows["end"]) if lv._key(s, e) in keys]
        self.assertEqual(clashes, [])


if __name__ == "__main__":
    unittest.main()
