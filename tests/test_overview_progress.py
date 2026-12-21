"""The Metadata overview tab's toolbar works while GET /api/overview is still reading the databases.

A scan is held inside `_read_experiment` (as on a busy machine); meanwhile GET /api/overview/progress,
POST /api/overview/reindex (its job runs to the end), POST /api/metadata/download_sheets (a fake
download_metadata_sheets; job done) and GET /api/metadata/predownloaded answer at once. Then the scan is
let go and the progress says so.

    python -m unittest tests.test_overview_progress
"""
import os
import sqlite3
import stat
import tempfile
import threading
import time
import unittest
from unittest import mock

from flask import Flask

from idtrackerai_validator_server import overview, deg_labels
from idtrackerai_validator_server.jobs import _jobs

try:
    from idtrackerai_validator_server import metadata_sync
except ImportError:         # no flyhostel: the route is left out of the app too
    metadata_sync = None

EXPERIMENTS = ["FlyHostel1/2X/2026-11-01_17-00-00", "FlyHostel2/6X/2026-11-02_17-00-00",
               "FlyHostel3/1X/2026-11-03_17-00-00/arenas/1"]
FAST_S = 2.0        # what "at once" means here; the scan is held for much longer


def make_db(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE METADATA (field TEXT, value TEXT)")
        conn.executemany("INSERT INTO METADATA VALUES (?, ?)", [
            ("chunks", "50,60"), ("chunksize", "45000"), ("framerate", "150"),
            ("ethoscope_metadata", ",identity,genotype,sex\n0,1,CS,F\n"),
        ])


def wait_for(predicate, timeout=20):
    deadline = time.time() + timeout
    while time.time() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.05)
    return None


class OverviewToolbarDuringScan(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = os.path.join(self.tmp.name, "videos")
        lines = []
        for experiment in EXPERIMENTS:
            name = (experiment.split("/")[2] if "/arenas/" not in experiment
                    else experiment.split("/")[2] + "_arena1").replace("-", "_") + ".db"
            make_db(os.path.join(self.root, experiment, name))
            lines.append(f"./{experiment}/{name}")
        with open(os.path.join(self.root, "index.txt"), "w") as handle:
            handle.write("\n".join(lines[:1]) + "\n")      # stale: reindex finds the 3
        self.meta = os.path.join(self.tmp.name, "metadata")
        os.makedirs(self.meta)
        os.makedirs(os.path.join(self.tmp.name, "deg"))
        config = os.path.join(self.tmp.name, "googleapi.yaml")
        with open(config, "w") as handle:
            handle.write("SHEETS: []\n")
        self.release = threading.Event()
        self.entered = threading.Event()
        original = overview._read_experiment

        def held(root, relpath):
            self.entered.set()
            self.release.wait(60)
            return original(root, relpath)

        patches = [
            mock.patch.dict(os.environ, {"FLYHOSTEL_VIDEOS": self.root}),
            mock.patch.object(overview, "_read_experiment", held),
            mock.patch.object(overview, "GOOGLEAPI_CONFIG", config),
            mock.patch.object(overview, "METADATA_DIR", self.meta),
            mock.patch.object(deg_labels, "DEG_ROOT", os.path.join(self.tmp.name, "deg")),
        ]
        if metadata_sync is not None:
            fake = os.path.join(self.tmp.name, "download_metadata_sheets")
            with open(fake, "w") as handle:
                handle.write("#!/bin/sh\necho 'Saved sheet A.csv'\necho 'Saved sheet B.csv'\n")
            os.chmod(fake, os.stat(fake).st_mode | stat.S_IXUSR)
            patches += [mock.patch.object(metadata_sync, "SHEETS_DOWNLOADER", fake),
                        mock.patch.object(metadata_sync, "METADATA_DIR", self.meta)]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        overview._cache.clear()
        self.app = Flask(__name__)
        overview.register_overview(self.app)
        if metadata_sync is not None:
            metadata_sync.register_metadata_sync(self.app)
        self.results = {}

    def tearDown(self):
        self.release.set()
        for thread in getattr(self, "threads", []):
            thread.join(30)
        self.tmp.cleanup()

    def get_overview(self, key):
        def run():
            self.results[key] = self.app.test_client().get("/api/overview")
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        self.threads = getattr(self, "threads", []) + [thread]
        return thread

    def timed(self, method, url, **kwargs):
        start = time.time()
        answer = getattr(self.app.test_client(), method)(url, **kwargs)
        took = time.time() - start
        self.assertLess(took, FAST_S, f"{method.upper()} {url} waited {took:.1f} s for the scan")
        return answer

    def job_done(self, job):
        return wait_for(lambda: _jobs[job["id"]].status != "running" and _jobs[job["id"]])

    def test_toolbar_answers_while_the_table_loads(self):
        self.get_overview("first")
        self.assertTrue(self.entered.wait(10), "the scan never started")

        progress = self.timed("get", "/api/overview/progress").get_json()
        self.assertTrue(progress["running"])
        self.assertEqual(progress["phase"], "databases")
        self.assertEqual((progress["done"], progress["total"]), (0, 1))
        self.assertGreater(progress["now"], progress["started"])
        self.assertTrue(progress["cpus"] >= 1)
        if hasattr(os, "getloadavg"):
            self.assertEqual(len(progress["load"]), 3)

        # Rebuild index: the job runs to the end while the scan is held
        answer = self.timed("post", "/api/overview/reindex")
        self.assertEqual(answer.status_code, 200, answer.get_data(as_text=True))
        job = self.job_done(answer.get_json())
        self.assertEqual(job.status, "done", job.error)
        with open(os.path.join(self.root, "index.txt")) as handle:
            self.assertEqual(len([line for line in handle if line.strip()]), 3)
        self.assertFalse(self.release.is_set())

        if metadata_sync is not None:
            answer = self.timed("post", "/api/metadata/download_sheets")
            self.assertEqual(answer.status_code, 200, answer.get_data(as_text=True))
            job = self.job_done(answer.get_json())
            self.assertEqual(job.status, "done", job.error)
            self.assertEqual(job.result["files"], ["sheet A.csv", "sheet B.csv"])
            self.assertEqual(self.timed("get", "/api/metadata/predownloaded").status_code, 200)

        # a second load (the tab's reload after the reindex) waits its turn and is counted
        self.get_overview("second")
        self.assertTrue(wait_for(lambda: overview.progress()["waiting"] == 1, 10), overview.progress())
        self.assertNotIn("first", self.results)       # still held
        self.release.set()
        for thread in self.threads:
            thread.join(30)
        first, second = self.results["first"].get_json(), self.results["second"].get_json()
        self.assertEqual(len(first["experiments"]), 1)     # read index.txt before the reindex
        self.assertEqual(len(second["experiments"]), 3)
        progress = overview.progress()
        self.assertFalse(progress["running"])
        self.assertEqual((progress["done"], progress["total"], progress["waiting"]), (3, 3, 0))
        self.assertIsNotNone(progress["ended"])

    def test_phases(self):
        seen = []
        original = overview._set_progress

        def spy(**fields):
            if "phase" in fields:
                seen.append(fields["phase"])
            original(**fields)

        self.release.set()
        with mock.patch.object(overview, "_set_progress", spy):
            data = overview.scan(self.root)
        self.assertEqual(seen, ["databases", "sheets", "deg", "nights", None])
        self.assertEqual(len(data["experiments"]), 1)


if __name__ == "__main__":
    unittest.main()
