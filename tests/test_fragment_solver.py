"""The fragment solver job and the Decisions queue (fragment_solver.py, box_annotations.solve_chunks / decisions_queue):
one undoable solver batch, never against idtrackerai, never over a box a person saved, the margin on the boxes; asks
answered as decisions. python -m unittest tests.test_fragment_solver"""
import os
import tempfile
import time
import unittest

from flask import Flask

from idtrackerai_validator_server import box_annotations as ba, continuity, fragment_labels as fl, fragment_solver as fs, lab_paths
from tests.test_continuity_v2 import make_db
from tests.test_fragment_labels import box_at, wait_swaps

EXPERIMENT = "FlyHostel9/3X/2026-01-02_12-00-00"
FLAT = "FlyHostel9_3X_2026-01-02_12-00-00"

# fly 1 walks along y = 100 (fragment 1, lid 1) and is lost at frame 40-41; it comes back at 42 as fragment 6 without
# local identity (idtrackerai has no say: the solver's job). Fly 2 sits at (500, 500) (fragment 2, lid 2). Fly 3 sits at
# (900, 900) (fragment 5, lid 3), is lost at 60-61 and comes back as fragment 7 with idtrackerai's local identity 2,
# while fragment 2 still holds 2: idtrackerai disagrees with the motion, so the solver asks.
FRAMES = {}
for fn in range(100):
    rows = []
    if fn < 40:
        rows.append((100 + fn, 100, 1, 1))
    elif fn >= 42:
        rows.append((100 + fn, 100, 0, 6))
    rows.append((500, 500, 2, 2))
    if fn < 60:
        rows.append((900, 900, 3, 5))
    elif fn >= 62:
        rows.append((900 + (fn - 62), 900, 2, 7))
    FRAMES[fn] = rows


class FragmentSolverTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.basedir = os.path.join(self.tmp.name, EXPERIMENT)
        os.makedirs(os.path.join(self.basedir, "flyhostel", "validation"))
        self.db = os.path.join(self.basedir, FLAT + ".db")
        make_db(self.db, FRAMES)
        self.cache_dir = lab_paths.CONTINUITY_CACHE_DIR
        lab_paths.CONTINUITY_CACHE_DIR = os.path.join(self.tmp.name, "cache")
        self.state = {"experiment": EXPERIMENT, "basedir": self.basedir, "dbfile": self.db, "chunksize": 1000,
                      "n_animals": 3, "contours": lambda fn: [], "size": lambda: (2100, 2100)}
        continuity._runs.clear()
        continuity._anchors.clear()
        ba._scene_cache.clear()
        self.solver_chunks = ba.solver_chunks
        ba.solver_chunks = lambda state, start_zt=None, end_zt=None: [0]
        app = Flask(__name__)
        app.secret_key = "test"
        ba.register_box_annotations(app, get_state=lambda: self.state)
        self.client = app.test_client()
        with self.client.session_transaction() as sess:
            sess["user"] = "tester"

    def tearDown(self):
        __import__('idtrackerai_validator_server.box_annotations', fromlist=['x']).wait_swaps()
        wait_swaps()
        ba.solver_chunks = self.solver_chunks
        lab_paths.CONTINUITY_CACHE_DIR = self.cache_dir
        self.tmp.cleanup()

    def solve(self):
        r = self.client.post("/api/annotate/solve", json={"experiment": FLAT})
        self.assertEqual(r.status_code, 202, r.get_json())
        job_id = r.get_json()["job"]["id"]
        t = time.time()
        while True:
            job = ba._jobs[str(job_id)]
            if job.status in ("done", "failed"):
                break
            self.assertLess(time.time() - t, 20)
            time.sleep(0.05)
        self.assertEqual(job.status, "done")
        return job.result

    def effective(self, kinds=None):
        con = ba._connect(self.basedir)
        try:
            return {f: v for (_, f), v in fl.effective(con, 0, kinds).items()}
        finally:
            con.close()

    def frame(self, fn):
        return self.client.get(f"/api/annotate/frame/{fn}?continuity=2").get_json()

    def test_decisions_of_the_chunk(self):
        decisions = {d["fragment"]: d for d in fs.solve_chunk(self.db, 0, 1000)}
        self.assertEqual(decisions[6]["kind"], "auto")
        self.assertEqual(decisions[6]["label"], 1)
        self.assertEqual(decisions[7]["kind"], "ask")           # idtrackerai says 2, the motion fly 3
        self.assertEqual(decisions[7]["proposed"], 3)       # the motion fly
        self.assertIn("x", decisions[7]["candidates"][0])

    def test_one_undoable_batch_with_the_margin(self):
        result = self.solve()
        self.assertEqual(result["labels"], 1)
        self.assertEqual(result["asks"], 1)
        labels = self.effective()
        self.assertEqual(set(labels), {6})                     # never 7: idtrackerai disagrees
        self.assertEqual(labels[6]["label"], "1")
        self.assertEqual(labels[6]["kind"], "solver")
        self.assertGreater(labels[6]["margin"], 60)
        box = [b for b in self.frame(50)["boxes"] if b.get("auto")]
        self.assertEqual(len(box), 1)
        self.assertEqual((box[0]["label"], box[0]["auto"]["kind"]), ("1", "solver"))
        self.assertIsNotNone(box[0]["auto"]["margin"])
        # nothing new the second time
        self.assertIsNone(self.solve()["batch"])
        r = self.client.post(f"/api/annotate/fragment_batches/{result['batch']}/undo", json={"experiment": FLAT})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.effective(), {})

    def test_never_over_a_saved_box(self):
        r = self.client.post("/api/annotate/frames", json={"experiment": FLAT, "frames": [
            {"frame_number": 50, "boxes": [box_at(150, 100, "2"), box_at(500, 500, "1"), box_at(900, 900, "3")]}]})
        self.assertEqual(r.status_code, 200, r.get_json())
        wait_swaps()
        self.solve()
        self.assertNotIn(6, {f for f, v in self.effective(("solver",)).items()})

    def test_decisions_queue(self):
        self.solve()
        asks = self.client.get("/api/annotate/decisions").get_json()["asks"]
        self.assertEqual([(a["chunk"], a["fragment"]) for a in asks], [(0, 7)])
        r = self.client.post("/api/annotate/decisions", json={"experiment": FLAT, "chunk": 0, "fragment": 7, "label": "9"})
        self.assertEqual(r.status_code, 400)
        r = self.client.post("/api/annotate/decisions", json={"experiment": FLAT, "chunk": 0, "fragment": 7, "label": "3"})
        self.assertEqual(r.status_code, 200, r.get_json())
        self.assertEqual(self.effective()[7]["kind"], "decision")
        self.assertEqual(self.client.get("/api/annotate/decisions").get_json()["asks"], [])
        box = [b for b in self.frame(70)["boxes"] if (b.get("auto") or {}).get("kind") == "decision"]
        self.assertEqual(box[0]["label"], "3")

    def test_skip_and_back(self):
        self.solve()
        self.client.post("/api/annotate/decisions", json={"experiment": FLAT, "chunk": 0, "fragment": 7, "skip": True})
        d = self.client.get("/api/annotate/decisions").get_json()
        self.assertEqual((d["asks"], d["skipped"]), ([], 1))
        self.client.post("/api/annotate/decisions", json={"experiment": FLAT, "chunk": 0, "fragment": 7, "skip": False})
        self.assertEqual(len(self.client.get("/api/annotate/decisions").get_json()["asks"]), 1)

    def test_off(self):
        ba.FRAGMENT_SOLVER = False
        try:
            self.assertEqual(self.client.post("/api/annotate/solve", json={"experiment": FLAT}).status_code, 400)
            self.assertFalse(self.client.get("/api/annotate/solve").get_json()["available"])
        finally:
            ba.FRAGMENT_SOLVER = True


if __name__ == "__main__":
    unittest.main()
