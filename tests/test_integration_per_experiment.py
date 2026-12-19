"""Integrate / Write validated tables are per experiment: two experiments integrate at once, each tab sees and stops
only its own, a second run of the same experiment is refused (409). Fake integrate executable in a temporary env:
python -m unittest tests.test_integration_per_experiment"""
import os
import stat
import tempfile
import time
import unittest

from flask import Flask

from idtrackerai_validator_server import box_annotations as ba
from idtrackerai_validator_server.jobs import _jobs
from tests.test_continuity_v2 import make_db

A = "FlyHostel9/2X/2026-01-01_12-00-00"
B = "FlyHostel9/3X/2026-01-02_12-00-00"
FAKE = """#!/bin/sh
echo "@@STAGE fake integration $*"
trap 'exit 143' TERM
i=0
while [ $i -lt 600 ]; do sleep 0.1; i=$((i+1)); done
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


class IntegrationPerExperimentTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        env = os.path.join(self.tmp.name, "env")
        os.makedirs(os.path.join(env, "bin"))
        for name in ("integrate-human-annotations", "save-human-annotations"):
            path = os.path.join(env, "bin", name)
            with open(path, "w") as handle:
                handle.write(FAKE)
            os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)
        self._env = ba.VALIDATION_ENV
        ba.VALIDATION_ENV = env
        self.states = {}
        for experiment in (A, B):
            basedir = os.path.join(self.tmp.name, experiment)
            os.makedirs(os.path.join(basedir, "flyhostel", "validation"))
            db = os.path.join(basedir, flat(experiment) + ".db")
            make_db(db, {fn: [(100 + fn, 100, 1, 1), (500, 500, 2, 2)] for fn in range(20)})
            self.states[experiment] = {"experiment": experiment, "basedir": basedir, "dbfile": db, "chunksize": 1000,
                                       "n_animals": 2, "contours": lambda fn: [], "size": lambda: (2100, 2100)}
        self.loaded = {"view": A}
        ba._integrating.clear()
        ba._integration_procs.clear()
        app = Flask(__name__)
        app.secret_key = "test"
        app.config["SESSION_COOKIE_SECURE"] = False
        # each "tab" (header X-Test-View) has its own loaded experiment, as views.py does per X-Validator-View
        from flask import request
        ba.register_box_annotations(app, get_state=lambda: self.states[request.headers.get("X-Test-View") or self.loaded["view"]])
        self.client = app.test_client()

    def tearDown(self):
        __import__('idtrackerai_validator_server.box_annotations', fromlist=['x']).wait_swaps()
        for process in list(ba._integration_procs.values()):
            try:
                process.kill()
            except Exception:
                pass
        for job_id in list(ba._integrating.values()):
            try:
                wait(job_id)
            except Exception:
                pass
        ba.VALIDATION_ENV = self._env
        ba._integrating.clear()
        ba._integration_procs.clear()
        self.tmp.cleanup()

    def post(self, path, view, body=None):
        return self.client.post(path, json=body or {}, headers={"X-Test-View": view})

    def start(self, view, **body):
        r = self.post("/api/annotate/integrate", view, dict({"range": "annotated"}, **body))
        self.assertEqual(r.status_code, 202, r.get_json())
        job = r.get_json()
        t = time.time()     # the process is up
        while view not in ba._integration_procs and time.time() - t < 10:
            time.sleep(0.02)
        return job

    def integration_info(self, view):
        """the integration part of /api/annotate/scenes (integration_panel's fields are not needed here)"""
        r = self.client.get("/api/annotate/scenes", headers={"X-Test-View": view})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True)[:500])
        d = r.get_json()
        return d["integrating"], d["integrating_elsewhere"]

    def test_two_experiments_at_once(self):
        job_a = self.start(A)
        # B, loaded in another tab, is free: its own integration starts
        own, elsewhere = self.integration_info(B)
        self.assertIsNone(own)
        self.assertEqual([e["experiment"] for e in elsewhere], [flat(A)])
        self.assertEqual(elsewhere[0]["job"]["id"], job_a["id"])
        job_b = self.start(B)
        own, elsewhere = self.integration_info(A)
        self.assertEqual(own["id"], job_a["id"])
        self.assertEqual([e["experiment"] for e in elsewhere], [flat(B)])
        # a second run of the same experiment: 409, with its running job
        r = self.post("/api/annotate/integrate", A, {"range": "annotated"})
        self.assertEqual(r.status_code, 409)
        self.assertEqual(r.get_json()["job"]["id"], job_a["id"])
        r = self.post("/api/annotate/integrate", B, {"mode": "save", "allow_drop": True})
        self.assertEqual(r.status_code, 409)
        # stopping A's leaves B running
        r = self.post("/api/annotate/integrate/stop", A, {"experiment": flat(A)})
        self.assertEqual(r.status_code, 200, r.get_json())
        self.assertEqual(r.get_json()["stopped"], job_a["id"])
        done = wait(job_a["id"])
        self.assertEqual(done.status, "failed")
        self.assertTrue(done.result["stopped"])
        self.assertEqual(_jobs[str(job_b["id"])].status, "running")
        self.assertIsNone(ba._integration_procs[B].poll())
        own, elsewhere = self.integration_info(B)
        self.assertEqual(own["id"], job_b["id"])
        self.assertEqual(elsewhere, [])
        # A is free again, B not
        self.assertEqual(self.post("/api/annotate/integrate/stop", A, {"experiment": flat(A)}).status_code, 409)
        self.start(A)
        r = self.post("/api/annotate/integrate/stop", B, {"experiment": flat(B)})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(wait(job_b["id"]).status, "failed")

    def test_named_experiment_must_be_loaded(self):
        job_a = self.start(A)
        # a tab whose view loaded B since cannot stop (or start) A's through B
        r = self.post("/api/annotate/integrate/stop", B, {"experiment": flat(A)})
        self.assertEqual(r.status_code, 409)
        self.assertEqual(r.get_json()["loaded"], flat(B))
        self.assertEqual(_jobs[str(job_a["id"])].status, "running")
        r = self.post("/api/annotate/integrate", B, {"experiment": flat(A), "range": "annotated"})
        self.assertEqual(r.status_code, 409)
        self.assertNotIn(B, ba._integrating)
        # B's tab asking to stop B, which runs nothing: 409, A untouched
        r = self.post("/api/annotate/integrate/stop", B, {"experiment": flat(B)})
        self.assertEqual(r.status_code, 409)
        self.assertEqual(_jobs[str(job_a["id"])].status, "running")
        # the slash form names the same experiment
        r = self.post("/api/annotate/integrate/stop", A, {"experiment": A})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(wait(job_a["id"]).status, "failed")

    def test_finished_integration_not_listed(self):
        job_a = self.start(A)
        self.post("/api/annotate/integrate/stop", A, {"experiment": flat(A)})
        wait(job_a["id"])
        self.assertEqual(ba.integrations_elsewhere(B), [])
        own, _ = self.integration_info(A)
        self.assertIsNone(own)


if __name__ == "__main__":
    unittest.main()
