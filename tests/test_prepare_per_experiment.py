"""Prepare scenes is per experiment: two experiments prepare at once, each in its own validation folder; a second run
of the same experiment is refused (409, also two presses at once); /api/annotate/scenes gives each its own running job
(`preparing`) and the others' (`preparing_elsewhere`); beyond PREPARE_MAX_RUNNING runs wait for a slot. Fake
make-identogram / auto-annotate-qc in a temporary env: python -m unittest tests.test_prepare_per_experiment"""
import os
import stat
import tempfile
import threading
import time
import unittest

from flask import Flask, request

from idtrackerai_validator_server import box_annotations as ba
from idtrackerai_validator_server.jobs import _jobs
from tests.test_continuity_v2 import make_db

A = "FlyHostel9/2X/2026-01-01_12-00-00"
B = "FlyHostel9/3X/2026-01-02_12-00-00"
C = "FlyHostel9/4X/2026-01-03_12-00-00"
# both fakes note their working directory and arguments in the folder they were given, then wait until the test
# creates <folder>/release (make-identogram) so the runs overlap
FAKE_IDENTOGRAM = """#!/bin/sh
if [ "$1" = "--help" ]; then echo "usage: --no-videos"; exit 0; fi
folder=""
while [ $# -gt 0 ]; do [ "$1" = "--folder" ] && folder="$2"; shift; done
echo "$(pwd)" > "$folder/identogram.cwd"
echo "running" > "$folder/identogram.started"
i=0
while [ ! -e "$folder/release" ] && [ $i -lt 600 ]; do sleep 0.05; i=$((i+1)); done
echo "Loading:  50%|##   | 1/2"
echo "tracking of $folder" > "$folder/x_tracking_data.feather"
"""
FAKE_QC = """#!/bin/sh
folder=""; experiment=""
while [ $# -gt 0 ]; do [ "$1" = "--folder" ] && folder="$2"; [ "$1" = "--experiment" ] && experiment="$2"; shift; done
printf 'scene_start,length,pass,maintains_id\\n10,5,False,False\\n40,3,False,False\\n' > "$folder/scene_qc.csv"
echo "$experiment" > "$folder/qc.experiment"
"""


def flat(e):
    return e.replace("/", "_")


def wait(job_id, timeout=30):
    t = time.time()
    while _jobs[str(job_id)].status == "running":
        if time.time() - t > timeout:
            raise TimeoutError(job_id)
        time.sleep(0.05)
    return _jobs[str(job_id)]


def wait_for(predicate, timeout=10):
    t = time.time()
    while not predicate():
        if time.time() - t > timeout:
            raise TimeoutError
        time.sleep(0.02)


class PreparePerExperimentTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        env = os.path.join(self.tmp.name, "env")
        os.makedirs(os.path.join(env, "bin"))
        for name, text in (("make-identogram", FAKE_IDENTOGRAM), ("auto-annotate-qc", FAKE_QC)):
            path = os.path.join(env, "bin", name)
            with open(path, "w") as handle:
                handle.write(text)
            os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)
        self._env = ba.VALIDATION_ENV
        ba.VALIDATION_ENV = env
        self.states = {}
        for experiment in (A, B, C):
            basedir = os.path.join(self.tmp.name, experiment)
            os.makedirs(os.path.join(basedir, "flyhostel", "validation"))
            db = os.path.join(basedir, flat(experiment) + ".db")
            make_db(db, {fn: [(100 + fn, 100, 1, 1), (500, 500, 2, 2)] for fn in range(60)})
            self.states[experiment] = {"experiment": experiment, "basedir": basedir, "dbfile": db, "chunksize": 1000,
                                       "n_animals": 2, "contours": lambda fn: [], "size": lambda: (2100, 2100)}
        ba._preparing.clear()
        app = Flask(__name__)
        app.secret_key = "test"
        # each "tab" (header X-Test-View) has its own loaded experiment, as views.py does per X-Validator-View
        ba.register_box_annotations(app, get_state=lambda: self.states[request.headers["X-Test-View"]])
        self.client = app.test_client()

    def tearDown(self):
        ba.wait_swaps()
        for experiment in self.states:
            open(os.path.join(self.folder(experiment), "release"), "w").close()
        for job_id in list(ba._preparing.values()):
            try:
                wait(job_id)
            except Exception:
                pass
        ba.VALIDATION_ENV = self._env
        ba._preparing.clear()
        self.tmp.cleanup()

    def folder(self, experiment):
        return ba._validation_folder(self.states[experiment]["basedir"])

    def post(self, view, body=None):
        return self.client.post("/api/annotate/prepare", json=body or {}, headers={"X-Test-View": view})

    def start(self, view, **body):
        r = self.post(view, body)
        self.assertEqual(r.status_code, 202, r.get_json())
        return r.get_json()

    def info(self, view):
        r = self.client.get("/api/annotate/scenes", headers={"X-Test-View": view})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True)[:500])
        d = r.get_json()
        return d["preparing"], d["preparing_elsewhere"]

    def release(self, experiment):
        open(os.path.join(self.folder(experiment), "release"), "w").close()

    def test_two_experiments_at_once(self):
        job_a = self.start(A, experiment=flat(A))
        wait_for(lambda: os.path.exists(os.path.join(self.folder(A), "identogram.started")))
        # B, loaded in another tab, is free while A runs: its own job starts and runs alongside
        own, elsewhere = self.info(B)
        self.assertIsNone(own)
        self.assertEqual([e["experiment"] for e in elsewhere], [flat(A)])
        self.assertEqual(elsewhere[0]["job"]["id"], job_a["id"])
        job_b = self.start(B, experiment=flat(B))
        wait_for(lambda: os.path.exists(os.path.join(self.folder(B), "identogram.started")))
        self.assertEqual(_jobs[job_a["id"]].status, "running")
        own, elsewhere = self.info(A)
        self.assertEqual(own["id"], job_a["id"])
        self.assertEqual([e["experiment"] for e in elsewhere], [flat(B)])
        # the same experiment again: 409 with its running job
        r = self.post(A, {"force": True})
        self.assertEqual(r.status_code, 409)
        self.assertEqual(r.get_json()["job"]["id"], job_a["id"])
        # B ends first, A keeps running; each wrote only in its own folder, with its own folder as cwd
        self.release(B)
        self.assertEqual(wait(job_b["id"]).status, "done", _jobs[job_b["id"]].result)
        self.assertEqual(_jobs[job_a["id"]].status, "running")
        self.assertFalse(os.path.exists(os.path.join(self.folder(A), "scene_qc.csv")))
        self.release(A)
        self.assertEqual(wait(job_a["id"]).status, "done", _jobs[job_a["id"]].result)
        for experiment, job in ((A, job_a), (B, job_b)):
            folder = self.folder(experiment)
            with open(os.path.join(folder, "identogram.cwd")) as handle:
                self.assertEqual(os.path.realpath(handle.read().strip()), os.path.realpath(folder))
            with open(os.path.join(folder, "qc.experiment")) as handle:
                self.assertEqual(handle.read().strip(), flat(experiment))
            with open(os.path.join(folder, "x_tracking_data.feather")) as handle:
                self.assertEqual(handle.read().strip(), f"tracking of {folder}")
            self.assertEqual(_jobs[job["id"]].result["scenes"], 2)
            self.assertIn("--no-videos", _jobs[job["id"]].result["steps"][0]["command"])
            self.assertIn(f"--folder {folder}", _jobs[job["id"]].result["steps"][1]["command"])
            own, elsewhere = self.info(experiment)
            self.assertIsNone(own)
            self.assertEqual(elsewhere, [])
        # done: the same experiment can prepare again
        self.release(A)
        self.assertEqual(wait(self.start(A, force=True)["id"]).status, "done")

    def test_named_experiment_must_be_loaded(self):
        r = self.post(B, {"experiment": flat(A)})
        self.assertEqual(r.status_code, 409)
        self.assertEqual(r.get_json()["loaded"], flat(B))
        self.assertEqual(ba._preparing, {})

    def test_two_presses_at_once_one_job(self):
        answers = []

        def press():
            answers.append(self.client.post("/api/annotate/prepare", json={}, headers={"X-Test-View": A}))
        threads = [threading.Thread(target=press) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        codes = sorted(r.status_code for r in answers)
        self.assertEqual(codes, [202, 409, 409, 409])
        ids = {r.get_json()["id"] if r.status_code == 202 else r.get_json()["job"]["id"] for r in answers}
        self.assertEqual(len(ids), 1)

    def test_beyond_the_cap_waits(self):
        slots, ba._prepare_slots = ba._prepare_slots, threading.BoundedSemaphore(1)
        running = ba.PREPARE_MAX_RUNNING
        ba.PREPARE_MAX_RUNNING = 1
        try:
            job_a = self.start(A)
            wait_for(lambda: os.path.exists(os.path.join(self.folder(A), "identogram.started")))
            job_c = self.start(C)
            # C's job is there (its button grayed, B's free) but waits: make-identogram not started
            wait_for(lambda: (_jobs[job_c["id"]].items[0].get("stage") or "").startswith("waiting"))
            time.sleep(0.3)
            self.assertFalse(os.path.exists(os.path.join(self.folder(C), "identogram.started")))
            own, elsewhere = self.info(C)
            self.assertEqual(own["id"], job_c["id"])
            self.assertEqual(sorted(e["experiment"] for e in self.info(B)[1]), [flat(A), flat(C)])
            self.release(C)
            self.release(A)
            self.assertEqual(wait(job_a["id"]).status, "done")
            self.assertEqual(wait(job_c["id"]).status, "done")
            self.assertTrue(os.path.exists(os.path.join(self.folder(C), "scene_qc.csv")))
        finally:
            ba._prepare_slots = slots
            ba.PREPARE_MAX_RUNNING = running


if __name__ == "__main__":
    unittest.main()
