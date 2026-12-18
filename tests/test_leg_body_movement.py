"""The Leg movements tab's "body" label (leg_annotations.body_movement: still / jolt / moves_away, NULL = not said): the migration of
databases made before it (old rows kept, NULL) and the round trip through /api/legs/annotate, /events, /keypoints and /export. On
tests/data/leg_movements copied to a temporary folder, with temporary leg_annotations.db files (never the real one):
python -m unittest tests.test_leg_body_movement"""
import csv
import io
import os
import shutil
import sqlite3
import tempfile
import unittest

from flask import Flask

from idtrackerai_validator_server import lab_paths
from idtrackerai_validator_server import leg_validation as lv

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "leg_movements")
A = "FlyHostel4_12X_2026-11-20_17-00-00__04"

# leg_annotations as made by the server before body_movement (v1.39.0: touches with graze, touched_by_partner)
SCHEMA_V139 = """
CREATE TABLE leg_annotations (
    fly TEXT NOT NULL, start REAL NOT NULL, end REAL NOT NULL, event INTEGER, leg TEXT,
    verdict TEXT CHECK (verdict IS NULL OR verdict IN ('middle','groom','walk','posture','pose_error','other','unsure')),
    which_leg TEXT CHECK (which_leg IS NULL OR which_leg IN ('left','right','both')),
    notes TEXT, reviewer TEXT, reviewed_at TEXT NOT NULL,
    touches TEXT CHECK (touches IS NULL OR touches IN ('yes','graze','no','no_partner')),
    touched_by_partner TEXT CHECK (touched_by_partner IS NULL OR touched_by_partner IN ('yes','no')),
    PRIMARY KEY (fly, start, end))
"""
# older still: touches without graze, no touched_by_partner (rebuilt for graze, then both columns added)
SCHEMA_OLD = """
CREATE TABLE leg_annotations (
    fly TEXT NOT NULL, start REAL NOT NULL, end REAL NOT NULL, event INTEGER, leg TEXT,
    verdict TEXT CHECK (verdict IS NULL OR verdict IN ('middle','groom','walk','posture','pose_error','other','unsure')),
    which_leg TEXT CHECK (which_leg IS NULL OR which_leg IN ('left','right','both')),
    notes TEXT, reviewer TEXT, reviewed_at TEXT NOT NULL,
    touches TEXT CHECK (touches IS NULL OR touches IN ('yes','no','no_partner')),
    PRIMARY KEY (fly, start, end))
"""


class LegBodyMovementTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = os.path.join(self.tmp.name, "leg_movements")
        shutil.copytree(DATA, self.dir)
        self.db = os.path.join(self.tmp.name, "leg_annotations.db")
        self.saved = (lv.LEG_MOVEMENTS_DIR, lv.LEG_DB, lab_paths.LEG_GUI_PREDICTIONS)
        lv.LEG_MOVEMENTS_DIR, lv.LEG_DB, lab_paths.LEG_GUI_PREDICTIONS = self.dir, self.db, None
        lv._PREDICTIONS.update(stamp=None, df=None, error=None)
        lv._CACHE.clear()
        self.events = lv.fly_events(A).set_index("event")

    def tearDown(self):
        lv.LEG_MOVEMENTS_DIR, lv.LEG_DB, lab_paths.LEG_GUI_PREDICTIONS = self.saved
        lv._PREDICTIONS.update(stamp=None, df=None, error=None)
        self.tmp.cleanup()

    def start_app(self):
        app = Flask(__name__)
        app.secret_key = "test"
        lv.register_leg_validation(app)      # runs _init_db: the migration
        self.client = app.test_client()

    def columns(self):
        with sqlite3.connect(self.db) as c:
            return {r[1]: r[2] for r in c.execute("PRAGMA table_info(leg_annotations)")}

    def old_db(self, schema, rows):
        with sqlite3.connect(self.db) as c:
            c.execute(schema)
            for event, verdict, touches in rows:
                row = self.events.loc[event]
                start, end = lv._key(row["start"], row["end"])
                c.execute("INSERT INTO leg_annotations (fly, start, end, event, leg, verdict, touches, notes, reviewer, reviewed_at)"
                          " VALUES (?,?,?,?,?,?,?,?,?,?)",
                          (A, start, end, int(event), row["leg"], verdict, touches, f"old {event}", "someone", "2026-12-01T10:00:00"))

    def post(self, event, **review):
        row = self.events.loc[event]
        return self.client.post("/api/legs/annotate", json={"fly": A, "event": int(event), "start": float(row["start"]),
                                                            "end": float(row["end"]), "leg": row["leg"], **review})

    def by_event(self):
        r = self.client.get("/api/legs/events", query_string={"fly": A})
        self.assertEqual(r.status_code, 200, r.get_json())
        return {e["event"]: e for e in r.get_json()}

    def export(self):
        r = self.client.get("/api/legs/export")
        self.assertEqual(r.status_code, 200)
        return {int(float(row["event"])): row for row in csv.DictReader(io.StringIO(r.get_data(as_text=True)))}

    # ── migration ──
    def test_new_database_has_the_column(self):
        self.start_app()
        self.assertEqual(self.columns().get("body_movement"), "TEXT")

    def test_migration_of_a_v139_database(self):
        self.old_db(SCHEMA_V139, [(0, "middle", "yes"), (1, "walk", None)])
        self.assertNotIn("body_movement", self.columns())
        self.start_app()
        self.assertEqual(self.columns().get("body_movement"), "TEXT")
        with sqlite3.connect(self.db) as c:
            rows = c.execute("SELECT event, verdict, touches, notes, body_movement FROM leg_annotations ORDER BY event").fetchall()
        self.assertEqual(rows, [(0, "middle", "yes", "old 0", None), (1, "walk", None, "old 1", None)])
        ev = self.by_event()
        self.assertIsNone(ev[0]["body_movement"])
        self.assertEqual(ev[0]["verdict"], "middle")
        self.start_app()       # a second start changes nothing
        self.assertEqual(list(self.columns()).count("body_movement"), 1)

    def test_migration_of_an_older_database(self):
        self.old_db(SCHEMA_OLD, [(2, "middle", "no")])
        self.start_app()
        cols = self.columns()
        self.assertIn("touched_by_partner", cols)
        self.assertIn("body_movement", cols)
        self.assertEqual(self.post(2, verdict="middle", touches="graze", body_movement="jolt").status_code, 200)
        e = self.by_event()[2]
        self.assertEqual((e["touches"], e["body_movement"], e["notes"]), ("graze", "jolt", ""))

    def test_check_constraint(self):
        self.start_app()
        row = self.events.loc[0]
        with sqlite3.connect(self.db) as c, self.assertRaises(sqlite3.IntegrityError):
            c.execute("INSERT INTO leg_annotations (fly, start, end, body_movement, reviewed_at) VALUES (?,?,?,?,?)",
                      (A, float(row["start"]), float(row["end"]), "moves away", "x"))

    # ── round trip ──
    def test_round_trip(self):
        self.old_db(SCHEMA_V139, [(5, "middle", None)])
        self.start_app()
        for event, value in ((0, "still"), (1, "jolt"), (2, "moves_away")):
            r = self.post(event, verdict="middle", touches="no", body_movement=value)
            self.assertEqual(r.status_code, 200, r.get_json())
        ev = self.by_event()
        self.assertEqual([ev[i]["body_movement"] for i in (0, 1, 2, 3, 5)], ["still", "jolt", "moves_away", None, None])
        # keypoints (Ethograms tab's leg events): the review carries it
        r = self.client.get("/api/legs/keypoints", query_string={"fly": A})
        reviews = {e["event"]: e["review"] for e in r.get_json()["events"]}
        self.assertEqual(reviews[1]["body_movement"], "jolt")
        self.assertIsNone(reviews[5]["body_movement"])
        # export
        rows = self.export()
        self.assertEqual(rows[2]["body_movement"], "moves_away")
        self.assertEqual(rows[5]["body_movement"], "")
        # changed, then cleared alone: the row stays
        self.assertEqual(self.post(0, verdict="middle", touches="no", body_movement="jolt").status_code, 200)
        self.assertEqual(self.by_event()[0]["body_movement"], "jolt")
        self.assertEqual(self.post(0, verdict="middle", touches="no", body_movement=None).status_code, 200)
        e = self.by_event()[0]
        self.assertEqual((e["verdict"], e["body_movement"]), ("middle", None))

    def test_body_alone_keeps_a_review_and_clearing_all_deletes(self):
        self.start_app()
        self.assertEqual(self.post(3, body_movement="still").status_code, 200)
        e = self.by_event()[3]
        self.assertEqual((e["verdict"], e["body_movement"]), (None, "still"))
        self.assertTrue(e["reviewed_at"])
        r = self.post(3, body_movement=None)
        self.assertTrue(r.get_json().get("deleted"))
        self.assertIsNone(self.by_event()[3]["reviewed_at"])

    def test_invalid_value(self):
        self.start_app()
        r = self.post(0, verdict="middle", body_movement="moves away")
        self.assertEqual(r.status_code, 400)
        self.assertIn("body_movement", r.get_json()["error"])
        self.assertIsNone(self.by_event()[0]["verdict"])

    def test_export_empty(self):
        self.start_app()
        r = self.client.get("/api/legs/export")
        self.assertIn("body_movement", r.get_data(as_text=True).splitlines()[0].split(","))


if __name__ == "__main__":
    unittest.main()
