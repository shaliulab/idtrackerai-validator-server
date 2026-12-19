"""The search for lasting identity swaps (lasting_swaps.py) on the validated tables:

- synthetic tables: a lasting swap is found (flies, frame, to the end of the table), a swap undone within 2 s (flicker) and one
  undone after 30 s are not suspects, clean tables give nothing; the database is never written (bytes and folder unchanged);
- the routes and the job (child process): result kept, review set lasting_<flat> made with rows now / exchanged back,
  verdicts kept when it runs again, refusals; Write validated tables starts it (fake save-human-annotations);
- real data, read only, skipped when missing: three of the 18 lasting swaps of the swap scan of 2026-12 in the copies made
  before their correction (FlyHostel3_3X_2026-07-14 #12, FlyHostel1_3X_2026-07-14 #15 and #17, FlyHostel1_3X_2026-08-12 #4
  and #18) and a clean experiment (FlyHostel3_3X_2026-08-07).

python -m unittest tests.test_lasting_swaps   (LASTING_REAL=0 skips the real data, ~1 min on the HDD)"""
import csv
import hashlib
import json
import os
import sqlite3
import stat
import tempfile
import time
import unittest
from unittest import mock

import numpy as np
from flask import Flask

from idtrackerai_validator_server import box_annotations as ba, lab_paths, lasting_swaps as ls, review_sets as rs
from idtrackerai_validator_server.jobs import _jobs

FPS, SIZE, CHUNKS = 10.0, 500, 4                      # 2000 frames, 200 s
HOMES = {1: (200.0, 200.0), 2: (600.0, 200.0), 3: (400.0, 700.0)}
EXPERIMENT = "FlyHostel9/3X/2026-01-01_12-00-00"
FLAT = "FlyHostel9_3X_2026-01-01_12-00-00"


def make_db(path, swaps=()):
    """3 flies sitting apart with a little jitter; swaps: [(start, end or None, a, b)]: identities a and b on each other's
    fly from start to end (None: to the end)"""
    rng = np.random.default_rng(1)
    con = sqlite3.connect(path)
    with con:
        con.execute("CREATE TABLE METADATA (field TEXT, value TEXT)")
        con.executemany("INSERT INTO METADATA VALUES (?, ?)", [("framerate", str(FPS)), ("chunksize", str(SIZE)),
                                                               ("pixels_per_cm", "333"), ("date_time", "1767268800")])
        con.execute("CREATE TABLE STORE_INDEX (frame_number INTEGER, frame_time REAL)")
        con.execute("CREATE TABLE ROI_0_VAL (frame_number INTEGER, in_frame_index INTEGER, x REAL, y REAL, area INTEGER, fragment INTEGER)")
        con.execute("CREATE TABLE IDENTITY_VAL (frame_number INTEGER, in_frame_index INTEGER, local_identity INTEGER, identity INTEGER)")
        roi, ident = [], []
        for fn in range(SIZE * CHUNKS):
            names = {f: f for f in HOMES}
            for start, end, a, b in swaps:
                if fn >= start and (end is None or fn < end):
                    names[a], names[b] = names[b], names[a]
            for k, (fly, (x, y)) in enumerate(HOMES.items()):
                roi.append((fn, k, x + rng.normal(0, 1.5), y + rng.normal(0, 1.5), 400, fly))
                ident.append((fn, k, names[fly], names[fly]))
        con.executemany("INSERT INTO STORE_INDEX VALUES (?, ?)", [(fn, fn * 1000 / FPS) for fn in range(SIZE * CHUNKS)])
        con.executemany("INSERT INTO ROI_0_VAL VALUES (?, ?, ?, ?, ?, ?)", roi)
        con.executemany("INSERT INTO IDENTITY_VAL VALUES (?, ?, ?, ?)", ident)
        con.execute("CREATE INDEX r ON ROI_0_VAL (frame_number)")
        con.execute("CREATE INDEX i ON IDENTITY_VAL (frame_number)")
    con.close()
    os.chmod(path, stat.S_IRUSR | stat.S_IRGRP)       # read only, as an extra guard: a write would fail loudly
    return path


def digest(path):
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def listing(folder):
    return sorted((n, os.path.getsize(os.path.join(folder, n)), os.stat(os.path.join(folder, n)).st_mtime_ns) for n in os.listdir(folder))


def wait(job_id, timeout=120):
    t = time.time()
    while _jobs[job_id].status == "running":
        if time.time() - t > timeout:
            raise TimeoutError(job_id)
        time.sleep(0.2)
    return _jobs[job_id]


class Synthetic(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        __import__('idtrackerai_validator_server.box_annotations', fromlist=['x']).wait_swaps()
        for n in os.listdir(self.tmp.name):
            os.chmod(os.path.join(self.tmp.name, n), stat.S_IRWXU)
        self.tmp.cleanup()

    def search(self, swaps, name="t.db"):
        db = make_db(os.path.join(self.tmp.name, name), swaps)
        before, files = digest(db), listing(self.tmp.name)
        result = ls.search(db, 3)
        self.assertEqual(digest(db), before)
        self.assertEqual(listing(self.tmp.name), files, "nothing is made next to the database")
        return result

    def test_lasting_swap_found(self):
        r = self.search([(700, None, 1, 2)])
        self.assertEqual(r["n_suspects"], 1)
        s = r["suspects"][0]
        self.assertEqual((s["frame"], s["flies"], s["ends"], s["group"]), (700, [1, 2], "end of table", "likely"))
        self.assertAlmostEqual(s["lasts_s"], (SIZE * CHUNKS - 1 - 700) / FPS, places=0)
        self.assertEqual(s["back"], {"1": 2, "2": 1})
        self.assertEqual(r["counts"]["frames"], SIZE * CHUNKS)

    def test_three_flies_rotate(self):
        r = self.search([(900, None, 1, 2), (900, None, 2, 3)])
        self.assertEqual([s["flies"] for s in r["suspects"]], [[1, 2, 3]])

    def test_flicker_and_short_swap_are_not_suspects(self):
        r = self.search([(700, 705, 1, 2), (1200, 1500, 2, 3)])
        self.assertEqual(r["suspects"], [])
        self.assertGreaterEqual(r["brief"], 2)

    def test_clean(self):
        r = self.search([])
        self.assertEqual((r["suspects"], r["doubles"]), ([], []))

    def test_rows_now_and_exchanged_back(self):
        db = make_db(os.path.join(self.tmp.name, "r.db"), [(700, None, 1, 2)])
        rows = os.path.join(self.tmp.name, "rows")
        r = ls.search(db, 3, rows_dir=rows)
        sid = r["suspects"][0]["id"]
        with open(os.path.join(rows, sid + "_before.csv")) as h1, open(os.path.join(rows, sid + "_after.csv")) as h2:
            now, back = list(csv.DictReader(h1)), list(csv.DictReader(h2))
        self.assertEqual(int(now[0]["frame_number"]), 700 - int(ls.ROWS_BEFORE_S * FPS))
        # after the jump the left side has fly 1 (at x 200) named 2; exchanged back it is 1 again
        at = {(int(r_["frame_number"]), int(r_["identity"])): float(r_["x"]) for r_ in now}
        at2 = {(int(r_["frame_number"]), int(r_["identity"])): float(r_["x"]) for r_ in back}
        self.assertLess(abs(at[(750, 2)] - 200), 10)
        self.assertLess(abs(at2[(750, 1)] - 200), 10)
        self.assertLess(abs(at2[(650, 1)] - 200), 10)

    def test_wal_database_being_written_is_refused(self):
        db = os.path.join(self.tmp.name, "w.db")
        con = sqlite3.connect(db)
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("CREATE TABLE x (a)")
        con.execute("INSERT INTO x VALUES (1)")
        try:
            with self.assertRaises(RuntimeError):
                ls.connect_ro(db)
        finally:
            con.close()


class Routes(unittest.TestCase):
    """POST / GET /api/annotate/lasting_swaps with the child process, the review set, and the hook of Write validated tables"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = self.tmp.name
        self.basedir = os.path.join(root, "videos", EXPERIMENT)
        os.makedirs(os.path.join(self.basedir, "flyhostel", "validation"))
        self.db = os.path.join(self.basedir, FLAT + ".db")
        make_db(self.db, [(700, None, 1, 3)])
        self.state = {"experiment": EXPERIMENT, "basedir": self.basedir, "dbfile": self.db, "chunksize": SIZE, "n_animals": 3}
        self.patches = [mock.patch.object(ls, "CACHE_DIR", os.path.join(root, "cache")),
                        mock.patch.object(lab_paths, "REVIEW_SETS", os.path.join(root, "sets")),
                        mock.patch.object(lab_paths, "REVIEW_CLIP_CACHE", os.path.join(root, "clips")),
                        mock.patch.dict(os.environ, {"FLYHOSTEL_VIDEOS": os.path.join(root, "videos")})]
        for p in self.patches:
            p.start()
        ls._running.clear()
        self.app = Flask(__name__)
        self.app.secret_key = "test"
        ls.register_lasting_swaps(self.app, get_state=lambda: self.state)
        rs.register_review_sets(self.app)
        self.client = self.app.test_client()

    def tearDown(self):
        __import__('idtrackerai_validator_server.box_annotations', fromlist=['x']).wait_swaps()
        for p in self.patches:
            p.stop()
        os.chmod(self.db, stat.S_IRWXU)
        self.tmp.cleanup()

    def test_search_job_result_and_review_set(self):
        files, before = listing(self.basedir), digest(self.db)
        r = self.client.get("/api/annotate/lasting_swaps").get_json()
        self.assertTrue(r["validated"])
        self.assertIsNone(r["result"])
        r = self.client.post("/api/annotate/lasting_swaps", json={"experiment": FLAT})
        self.assertEqual(r.status_code, 202)
        job = wait(r.get_json()["job"]["id"])
        self.assertEqual(job.status, "done", job.error)
        self.assertEqual(job.result["n_suspects"], 1)
        r = self.client.get("/api/annotate/lasting_swaps").get_json()
        res = r["result"]
        self.assertIsNone(r["outdated"])
        self.assertEqual([(s["frame"], s["flies"]) for s in res["suspects"]], [(700, [1, 3])])
        self.assertIsNotNone(res["suspects"][0]["clock"])
        self.assertEqual(res["set"], "lasting_" + FLAT)
        s = self.client.get(f"/api/review_sets/{res['set']}").get_json()
        self.assertEqual([x["id"] for x in s["items"]], [res["suspects"][0]["id"]])
        self.assertEqual(s["items"][0]["render"]["kind"], "suspect")
        # a verdict, then the search again: the verdict stays
        item = s["items"][0]["id"]
        self.client.post(f"/api/review_sets/{res['set']}/verdict", json={"item": item, "verdict": "not_ok", "note": "a swap"})
        job = wait(self.client.post("/api/annotate/lasting_swaps", json={}).get_json()["job"]["id"])
        self.assertEqual(job.status, "done", job.error)
        s = self.client.get(f"/api/review_sets/{res['set']}").get_json()
        self.assertEqual(s["items"][0]["verdict"]["verdict"], "not_ok")
        # read only: the experiment folder and the database as they were
        self.assertEqual(listing(self.basedir), files)
        self.assertEqual(digest(self.db), before)

    def test_refusals(self):
        self.assertEqual(self.client.post("/api/annotate/lasting_swaps", json={"experiment": "FlyHostel9_3X_2026-01-02_12-00-00"}).status_code, 409)
        self.state = {**self.state, "n_animals": 1}
        self.assertEqual(self.client.post("/api/annotate/lasting_swaps", json={}).status_code, 400)

    def test_outdated_when_the_database_changes(self):
        job = wait(self.client.post("/api/annotate/lasting_swaps", json={}).get_json()["job"]["id"])
        self.assertEqual(job.status, "done", job.error)
        os.utime(self.db, (time.time() + 10, time.time() + 10))
        self.assertEqual(self.client.get("/api/annotate/lasting_swaps").get_json()["outdated"], "the database was written since")

    def test_write_validated_tables_starts_the_search(self):
        env = os.path.join(self.tmp.name, "env")
        os.makedirs(os.path.join(env, "bin"))
        fake = os.path.join(env, "bin", "save-human-annotations")
        with open(fake, "w") as handle:
            handle.write("#!/bin/sh\necho written\n")
        os.chmod(fake, 0o755)
        open(os.path.join(self.basedir, "flyhostel", "validation", "IDENTITY_VAL.feather"), "w").close()
        app = Flask("hook")
        app.secret_key = "test"
        with mock.patch.object(ba, "VALIDATION_ENV", env):
            ba.register_box_annotations(app, get_state=lambda: self.state)
            r = app.test_client().post("/api/annotate/integrate", json={"mode": "save"})
            self.assertEqual(r.status_code, 202, r.get_json())
            save = wait(r.get_json()["id"])
        self.assertEqual(save.status, "done", save.error)
        search = save.result["lasting_swaps_job"]
        self.assertEqual(search["title"], f"Search for lasting swaps in {FLAT}")
        self.assertEqual(wait(search["id"]).status, "done")
        self.assertEqual(ls.kept(FLAT)["why"], "after Write validated tables")


# ---- real data: the copies of the databases before the corrections of item 63, and a clean experiment (read only) ----
UNDO = "/media/vibflysleep/FLYHOSTEL4_HDD/swaps18_undo_2026-12-06"
REAL = [  # database, flies, the lasting swaps of the scan of 2026-12 (frame, identities)
    (f"{UNDO}/FlyHostel3/3X/2026-07-14_15-00-00/FlyHostel3_3X_2026-07-14_15-00-00.db", 3, [(2154635, [1, 3])]),
    (f"{UNDO}/FlyHostel1/3X/2026-07-14_15-00-00/FlyHostel1_3X_2026-07-14_15-00-00.db", 3, [(2650800, [1, 2]), (3082993, [2, 3])]),
    (f"{UNDO}/FlyHostel1/3X/2026-08-12_14-00-00/FlyHostel1_3X_2026-08-12_14-00-00.db", 3, [(352500, [1, 2, 3]), (3468600, [2, 3])]),
    ("/flyhostel_data/videos/FlyHostel3/3X/2026-08-07_13-00-00/FlyHostel3_3X_2026-08-07_13-00-00.db", 3, []),
]


@unittest.skipIf(os.environ.get("LASTING_REAL") == "0", "LASTING_REAL=0")
class KnownSwaps(unittest.TestCase):

    def check(self, k):
        db, n, expected = REAL[k]
        if not os.path.exists(db):
            self.skipTest(f"{db} is not here")
        st = os.stat(db)
        r = ls.search(db, n)
        st2 = os.stat(db)
        self.assertEqual((st.st_mtime_ns, st.st_size), (st2.st_mtime_ns, st2.st_size))
        found = [(s["frame"], s["flies"]) for s in r["suspects"]]
        self.assertEqual(sorted(found), sorted(expected))
        for s in r["suspects"]:
            self.assertEqual(s["ends"], "end of table")
            self.assertEqual(s["group"], "likely")
        return r

    def test_fh3_3x_2026_07_14_swap_12(self):
        self.check(0)

    def test_fh1_3x_2026_07_14_swaps_15_17(self):
        self.check(1)

    def test_fh1_3x_2026_08_12_swaps_4_18(self):
        self.check(2)

    def test_clean_fh3_3x_2026_08_07(self):
        self.check(3)


if __name__ == "__main__":
    unittest.main()
