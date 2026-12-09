"""The Flight tab's routes (/api/flight/*, flight_validation.py): flies and types found in the folder, the selections queue / random /
fly (reviewed first, type filter, same seed = same queue), traces, saving / clearing / refusing reviews, export, files appearing
later. On tests/data/flight (9 real candidates of each of two flies of FlyHostel4_12X_2026-11-20, three of each type, their traces
shuffled, and a queue.csv with a row of a fly without files) copied to a temporary folder, with a temporary flight_annotations.db:
python -m unittest tests.test_flight_validation"""
import csv
import io
import os
import shutil
import tempfile
import time
import unittest

import pandas as pd
from flask import Flask

from idtrackerai_validator_server import flight_validation as fv

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "flight")
A = "FlyHostel4_12X_2026-11-20_17-00-00__01"
B = "FlyHostel4_12X_2026-11-20_17-00-00__02"
C = "FlyHostel4_12X_2026-11-20_17-00-00__03"


class FlightValidationTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = os.path.join(self.tmp.name, "flight")
        shutil.copytree(DATA, self.dir)
        self.db = os.path.join(self.tmp.name, "flight_annotations.db")
        self.saved = (fv.FLIGHT_DIR, fv.FLIGHT_DB)
        fv.FLIGHT_DIR, fv.FLIGHT_DB = self.dir, self.db
        fv._CACHE.clear()
        fv._TRACES.clear()
        app = Flask(__name__)
        app.secret_key = "test"
        fv.register_flight_validation(app)
        self.client = app.test_client()
        self.candidates = {f: pd.read_csv(os.path.join(DATA, "candidates", f"{f}.csv")) for f in (A, B)}
        self.queue = pd.read_csv(os.path.join(DATA, "queue.csv"))

    def tearDown(self):
        fv.FLIGHT_DIR, fv.FLIGHT_DB = self.saved
        fv._CACHE.clear()
        fv._TRACES.clear()
        self.tmp.cleanup()

    def get(self, url, status=200, **params):
        r = self.client.get(url, query_string=params)
        self.assertEqual(r.status_code, status, r.get_data(as_text=True)[:300])
        return r.get_json()

    def review(self, fly, event, status=200, **fields):
        row = self.candidates[fly].set_index("event").loc[event]
        r = self.client.post("/api/flight/annotate", json={"fly": fly, "event": int(event), "start": float(row["start"]),
                                                           "end": float(row["end"]), "type": row["type"], **fields})
        self.assertEqual(r.status_code, status, r.get_json())
        return r.get_json()

    def test_flies(self):
        d = self.get("/api/flight/flies")
        self.assertEqual([f["fly"] for f in d["flies"]], [A, B])
        self.assertEqual(d["flies"][0]["candidates"], 9)
        self.assertTrue(d["flies"][0]["has_traces"])
        self.assertTrue(d["has_queue"])
        self.assertEqual({t["type"]: t["n"] for t in d["types"]},
                         {"displacement burst": 6, "flight/jump (wings open)": 6, "wing opening, no displacement": 6})
        self.assertEqual(list(d["verdicts"]), ["flight", "jump", "aborted_flight", "wing_display", "walk", "pose_error", "other",
                                               "unsure", "groom", "tumbling"])

    def test_groom(self):
        self.review(A, 0, verdict="groom")
        self.assertEqual(fv._annotations()[(A, *fv._key(*self.candidates[A].set_index("event").loc[0, ["start", "end"]]))]
                         ["verdict"], "groom")

    def test_tumbling(self):
        self.review(A, 1, verdict="tumbling", notes="rolls over")
        row = fv._annotations()[(A, *fv._key(*self.candidates[A].set_index("event").loc[1, ["start", "end"]]))]
        self.assertEqual((row["verdict"], row["notes"]), ("tumbling", "rolls over"))
        self.review(A, 2, status=400, verdict="tumbled")

    def test_migration_keeps_reviews(self):
        """A flight_annotations.db of v1.17.0 (CHECK without groom) is rebuilt on open with every row unchanged"""
        self._migrate(("flight", "jump", "aborted_flight", "wing_display", "walk", "pose_error", "other", "unsure"), "groom")

    def test_migration_from_v1_18(self):
        """A flight_annotations.db of v1.18.0–v1.23 (CHECK with groom, without tumbling) is rebuilt on open with every row unchanged,
        the reviews of 'other' noted 'tumbling' included (left as they are)"""
        self._migrate(("flight", "jump", "aborted_flight", "wing_display", "walk", "pose_error", "other", "unsure", "groom"),
                      "tumbling", extra=[(B, 100.5 + i, 101.0 + i, 50 + i, "displacement burst", "other", "no", "no_partner",
                                          "tumbling", "owner", f"2026-12-08T1{i}:00:00") for i in range(7)], quoted=True)

    def _migrate(self, verdicts, new, extra=(), quoted=False):
        """quoted: the table as sqlite keeps it after a first rebuild (RENAME): CREATE TABLE "flight_annotations" """
        import sqlite3
        old = os.path.join(self.tmp.name, "old.db")
        with sqlite3.connect(old) as c:
            c.execute(f"""
            CREATE TABLE {'"flight_annotations"' if quoted else 'IF NOT EXISTS flight_annotations'} (
                fly             TEXT    NOT NULL,
                start           REAL    NOT NULL,
                end             REAL    NOT NULL,
                event           INTEGER,
                type            TEXT,
                verdict         TEXT    CHECK (verdict IS NULL OR verdict IN ({','.join(repr(v) for v in verdicts)})),
                displaced       TEXT    CHECK (displaced IS NULL OR displaced IN ('yes','no')),
                partner_contact TEXT    CHECK (partner_contact IS NULL OR partner_contact IN ('yes','no','no_partner')),
                notes           TEXT,
                reviewer        TEXT,
                reviewed_at     TEXT    NOT NULL,
                PRIMARY KEY (fly, start, end)
            )""")
            rows = [(A, i + 0.5, i + 1.25, i, "displacement burst", v, ("yes", "no", None)[i % 3],
                     ("yes", "no", "no_partner", None)[i % 4], f"note {i}" if i % 2 else None, "someone", f"2026-12-08T0{i}:00:00")
                    for i, v in enumerate(verdicts + (None,))] + list(extra)
            c.executemany("INSERT INTO flight_annotations VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows)
            with self.assertRaises(sqlite3.IntegrityError):
                c.execute("INSERT INTO flight_annotations (fly, start, end, verdict, reviewed_at) VALUES ('x', 1, 2, ?, 't')", (new,))
        fv.FLIGHT_DB = old
        fv._init_db()
        fv._init_db()     # the second open changes nothing
        with sqlite3.connect(old) as c:
            self.assertEqual(sorted(c.execute("SELECT * FROM flight_annotations").fetchall()), sorted(rows))
            self.assertEqual([r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")], ["flight_annotations"])
            for i, v in enumerate(fv.VERDICTS):
                c.execute("INSERT INTO flight_annotations (fly, start, end, verdict, reviewed_at) VALUES ('x', ?, 2, ?, 't')", (i, v))
            with self.assertRaises(sqlite3.IntegrityError):
                c.execute("INSERT INTO flight_annotations (fly, start, end, verdict, reviewed_at) VALUES ('y', 1, 2, 'bogus', 't')")

    def test_queue_order_and_reviewed_first(self):
        expected = [(f, e) for f, e in zip(self.queue["fly"], self.queue["event"]) if f in (A, B)]   # fly 09 has no files here
        rows = self.get("/api/flight/events")
        self.assertEqual([(r["fly"], r["event"]) for r in rows], expected)
        self.assertTrue(all(r["verdict"] is None for r in rows))
        # candidate columns come from the candidate file, not from queue.csv
        self.assertIn("peak_speed_bl_s", rows[0])
        # reviewed ones first, in the order they were reviewed
        self.review(*expected[5], verdict="jump")
        time.sleep(0.002)
        self.review(*expected[2], verdict="flight")
        rows = self.get("/api/flight/events", selection="queue")
        got = [(r["fly"], r["event"]) for r in rows]
        self.assertEqual(got[:2], [expected[5], expected[2]])
        self.assertEqual(got[2:], [k for k in expected if k not in (expected[5], expected[2])])
        self.assertEqual(rows[0]["verdict"], "jump")
        # type filter
        rows = self.get("/api/flight/events", selection="queue", type="displacement burst")
        self.assertTrue(rows and all(r["type"] == "displacement burst" for r in rows))

    def test_random(self):
        first = self.get("/api/flight/events", selection="random", sample=5, seed=3)
        self.assertEqual(len(first), 5)
        self.assertEqual(first, self.get("/api/flight/events", selection="random", sample=5, seed=3))     # same seed, same queue
        other = self.get("/api/flight/events", selection="random", sample=18, seed=4)
        self.assertEqual(len(other), 18)
        self.assertNotEqual([(r["fly"], r["event"]) for r in other[:5]], [(r["fly"], r["event"]) for r in first])
        # a reviewed candidate comes first, and the next unreviewed ones keep their order
        self.review(first[3]["fly"], first[3]["event"], verdict="walk")
        again = self.get("/api/flight/events", selection="random", sample=5, seed=3)
        self.assertEqual((again[0]["fly"], again[0]["event"]), (first[3]["fly"], first[3]["event"]))
        self.assertEqual([(r["fly"], r["event"]) for r in again[1:5]],
                         [(r["fly"], r["event"]) for r in first if r is not first[3]])
        self.assertEqual(len(again), 6)
        wings = self.get("/api/flight/events", selection="random", sample=50, seed=1, type="wing opening, no displacement")
        self.assertEqual(len(wings), 6)
        self.get("/api/flight/events", 400, selection="random")

    def test_one_fly(self):
        rows = self.get("/api/flight/events", selection="fly", fly=B)
        self.assertEqual(len(rows), 9)
        self.assertEqual([r["start"] for r in rows], sorted(r["start"] for r in rows))
        self.get("/api/flight/events", 404, selection="fly", fly=C)
        self.get("/api/flight/events", 400, selection="fly", fly="../etc")
        self.get("/api/flight/events", 400, selection="nope")

    def test_trace(self):
        event = int(self.candidates[A]["event"].iloc[4])
        t = self.get("/api/flight/trace", fly=A, event=event)
        self.assertEqual(set(t), {"t", "speed_bl_s", "wing_sep_bl", "wing_lat_bl", "lW_score", "rW_score"})
        self.assertEqual(t["t"], sorted(t["t"]))                      # sorted although the file is shuffled
        start = float(self.candidates[A].set_index("event").loc[event, "start"])
        self.assertLess(t["t"][0], start)
        self.assertGreater(t["t"][-1], start)
        n = len(t["t"])
        self.assertTrue(all(len(t[c]) == n for c in t))
        self.get("/api/flight/trace", 404, fly=A, event=999999)
        self.get("/api/flight/trace", 400, fly=A)

    def test_save_update_clear(self):
        event = int(self.candidates[A]["event"].iloc[0])
        answer = self.review(A, event, verdict="aborted_flight", displaced="no", partner_contact="no_partner", notes=" wings up ")
        self.assertTrue(answer["reviewed_at"])
        row = [r for r in self.get("/api/flight/events", selection="fly", fly=A) if r["event"] == event][0]
        self.assertEqual((row["verdict"], row["displaced"], row["partner_contact"], row["notes"]),
                         ("aborted_flight", "no", "no_partner", "wings up"))
        self.assertTrue(row["reviewer"])
        self.review(A, event, verdict="flight", displaced="yes", partner_contact="yes")      # update, same key
        self.assertEqual(len(fv._annotations()), 1)
        self.assertEqual(list(fv._annotations().values())[0]["verdict"], "flight")
        self.review(A, event, verdict=None, displaced=None, partner_contact=None, notes="")   # all empty: deleted
        self.assertEqual(fv._annotations(), {})
        self.assertEqual(self.get("/api/flight/flies")["flies"][0]["reviewed"], 0)
        # refused values
        self.review(A, event, 400, verdict="middle")
        self.review(A, event, 400, displaced="maybe")
        self.review(A, event, 400, partner_contact="graze")
        r = self.client.post("/api/flight/annotate", json={"fly": C, "start": 1, "end": 2, "verdict": "flight"})
        self.assertEqual(r.status_code, 404)
        r = self.client.post("/api/flight/annotate", json={"fly": A, "verdict": "flight"})
        self.assertEqual(r.status_code, 400)

    def test_export(self):
        e0, e1 = (int(e) for e in self.candidates[B]["event"].iloc[:2])
        self.review(B, e0, verdict="flight", displaced="yes", partner_contact="no")
        self.review(B, e1, verdict="pose_error", notes="glitch")
        r = self.client.get("/api/flight/export")
        self.assertEqual(r.status_code, 200)
        self.assertIn("attachment", r.headers["Content-Disposition"])
        rows = list(csv.DictReader(io.StringIO(r.get_data(as_text=True))))
        self.assertEqual(len(rows), 2)
        by_event = {int(r["event"]): r for r in rows}
        self.assertEqual(by_event[e0]["verdict"], "flight")
        self.assertEqual(by_event[e1]["notes"], "glitch")
        self.assertTrue(by_event[e0]["peak_speed_bl_s"])        # the candidate's columns joined
        self.assertIn("wing_score", rows[0])
        # nothing reviewed: header only
        fv_empty = self.client.get("/api/flight/export")
        self.assertEqual(fv_empty.status_code, 200)

    def test_new_files_appear(self):
        shutil.copy(os.path.join(self.dir, "candidates", f"{A}.csv"), os.path.join(self.dir, "candidates", f"{C}.csv"))
        self.assertEqual([f["fly"] for f in self.get("/api/flight/flies")["flies"]], [A, B, C])
        self.assertFalse(self.get("/api/flight/flies")["flies"][2]["has_traces"])
        self.get("/api/flight/trace", 404, fly=C, event=int(self.candidates[A]["event"].iloc[0]))
        os.remove(os.path.join(self.dir, "queue.csv"))
        self.get("/api/flight/events", 404, selection="queue")
        self.assertFalse(self.get("/api/flight/flies")["has_queue"])


if __name__ == "__main__":
    unittest.main()
