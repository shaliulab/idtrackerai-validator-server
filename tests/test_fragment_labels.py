"""Fragment labels given without a box (fragment_labels.py): the sidecar tables, the swap completion after a save /
relabel, the proposals showing them below a person's labels, undo. python -m unittest tests.test_fragment_labels"""
import os
import sqlite3
import tempfile
import time
import unittest

from flask import Flask

from idtrackerai_validator_server import box_annotations as ba, continuity, fragment_labels as fl
from tests.test_continuity_v2 import make_db

EXPERIMENT = "FlyHostel9/3X/2026-01-01_12-00-00"
FLAT = "FlyHostel9_3X_2026-01-01_12-00-00"

# fly 1 at (100 + fn, 100), fly 2 at (500, 500), fly 3 at (900, 900). idtrackerai exchanges flies 1 and 2 at frame 50:
# fragment 3 (fly 1) gets local identity 2, fragment 4 (fly 2) gets 1
FRAMES = {fn: [(100 + fn, 100, 1, 1), (500, 500, 2, 2), (900, 900, 3, 5)] for fn in range(50)}
FRAMES.update({fn: [(100 + fn, 100, 2, 3), (500, 500, 1, 4), (900, 900, 3, 5)] for fn in range(50, 100)})


def box_at(x, y, label):
    return {"x0": x - 30, "y0": y - 30, "x1": x + 30, "y1": y + 30, "label": label}


def wait_swaps(timeout=10):
    t = time.time()
    while ba._swap_pending:
        if time.time() - t > timeout:
            raise TimeoutError
        time.sleep(0.02)


class FragmentLabelsTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.basedir = os.path.join(self.tmp.name, EXPERIMENT)
        os.makedirs(os.path.join(self.basedir, "flyhostel", "validation"))
        self.db = os.path.join(self.basedir, FLAT + ".db")
        make_db(self.db, FRAMES)
        self.state = {"experiment": EXPERIMENT, "basedir": self.basedir, "dbfile": self.db, "chunksize": 1000,
                      "n_animals": 3, "contours": lambda fn: [], "size": lambda: (2100, 2100)}
        continuity._runs.clear()
        continuity._anchors.clear()
        ba._scene_cache.clear()
        app = Flask(__name__)
        app.secret_key = "test"
        ba.register_box_annotations(app, get_state=lambda: self.state)
        self.client = app.test_client()
        with self.client.session_transaction() as sess:
            sess["user"] = "tester"

    def tearDown(self):
        __import__('idtrackerai_validator_server.box_annotations', fromlist=['x']).wait_swaps()
        wait_swaps()
        self.tmp.cleanup()

    def save(self, fn, boxes):
        r = self.client.post("/api/annotate/frames", json={"experiment": FLAT, "frames": [{"frame_number": fn, "boxes": boxes}]})
        self.assertEqual(r.status_code, 200, r.get_json())
        wait_swaps()

    def effective(self):
        with sqlite3.connect(ba.sidecar_path(self.basedir)) as con:
            return {f: v["label"] for (_, f), v in fl.effective(con).items()}

    def test_swap_completion_after_a_save(self):
        # a person names fragment 3 fly 1 (idtrackerai: 2): fragment 4, idtrackerai's 1 then, gets 2
        self.save(60, [box_at(160, 100, "1"), box_at(900, 900, "3")])
        self.assertEqual(self.effective(), {4: "2"})
        frame = self.client.get("/api/annotate/frame/70?proposal=tracking").get_json()
        labels = {(round((b["x0"] + b["x1"]) / 2), round((b["y0"] + b["y1"]) / 2)): b for b in frame["boxes"]}
        fly2 = labels[(500, 500)]
        self.assertEqual(fly2["label"], "2")
        self.assertEqual(fly2["auto"]["kind"], "swap")
        self.assertEqual(labels[(170, 100)]["label"], "1")      # inherited from the saved frame
        rows = {r["fragment"]: r for r in frame["machine"]}
        self.assertEqual(rows[4]["label"], "2")
        self.assertEqual(rows[4]["label_auto"]["kind"], "swap")
        self.assertNotIn("label_auto", rows[3])
        # the saved frame keeps what the person saved
        saved = self.client.get("/api/annotate/frame/60").get_json()
        self.assertTrue(saved["saved"])
        self.assertFalse(any("auto" in b for b in saved["boxes"]))

        # undo: the label stops counting
        batches = self.client.get("/api/annotate/fragment_batches").get_json()["batches"]
        self.assertEqual([(b["kind"], b["n"], b["chunks"]) for b in batches], [("swap", 1, [0])])
        r = self.client.post(f"/api/annotate/fragment_batches/{batches[0]['id']}/undo", json={"experiment": FLAT})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.effective(), {})
        self.assertEqual(self.client.post(f"/api/annotate/fragment_batches/{batches[0]['id']}/undo", json={}).status_code, 409)
        self.assertEqual(self.client.post("/api/annotate/fragment_batches/999/undo", json={}).status_code, 404)
        frame = self.client.get("/api/annotate/frame/70?proposal=tracking").get_json()
        self.assertFalse(any("auto" in b for b in frame["boxes"]))

    def test_withdrawn_when_the_reason_goes(self):
        self.save(60, [box_at(160, 100, "1"), box_at(900, 900, "3")])
        self.assertEqual(self.effective(), {4: "2"})
        # the person changes their mind: fragment 3 is 2 after all
        self.save(60, [box_at(160, 100, "2"), box_at(900, 900, "3")])
        self.assertEqual(self.effective(), {})
        with sqlite3.connect(ba.sidecar_path(self.basedir)) as con:
            self.assertEqual(con.execute("SELECT COUNT(*) FROM fragment_batches WHERE kind = 'swap'").fetchone()[0], 2)

    def test_person_box_wins(self):
        self.save(60, [box_at(160, 100, "1"), box_at(900, 900, "3")])
        # a box saved on fragment 4: no completion there any more, the person's label is used
        self.save(80, [box_at(180, 100, "1"), box_at(500, 500, "2"), box_at(900, 900, "3")])
        self.assertEqual(self.effective(), {})

    def batches(self):
        return {b["id"]: b for b in self.client.get("/api/annotate/fragment_batches").get_json()["batches"]}

    def test_status_in_force_then_resolved_when_withdrawn(self):
        self.save(60, [box_at(160, 100, "1"), box_at(900, 900, "3")])
        (first,) = self.batches().values()
        self.assertEqual((first["status"], first["in_force"], first["why"]), ("in_force", 1, []))
        # the scenes answer carries the same
        info = self.client.get("/api/annotate/scenes").get_json()
        self.assertEqual([(b["id"], b["status"]) for b in info["fragment_batches"]], [(first["id"], "in_force")])
        # withdrawn: the completion and the batch withdrawing it both read as resolved
        self.save(60, [box_at(160, 100, "2"), box_at(900, 900, "3")])
        batches = self.batches()
        self.assertEqual(len(batches), 2)
        withdrawal = max(batches)
        self.assertEqual(batches[first["id"]]["status"], "resolved")
        self.assertEqual(batches[first["id"]]["in_force"], 0)
        self.assertEqual(batches[first["id"]]["why"], [f"fragment 4: withdrawn by batch {withdrawal} (the exchange it completed is gone)"])
        self.assertEqual(batches[withdrawal]["status"], "resolved")
        self.assertEqual(batches[withdrawal]["why"], ["fragment 4: label withdrawn (the exchange it completed is gone)"])
        # undo still works on a resolved batch: undoing the withdrawal brings the completion back in force
        r = self.client.post(f"/api/annotate/fragment_batches/{withdrawal}/undo", json={"experiment": FLAT})
        self.assertEqual(r.status_code, 200)
        batches = self.batches()
        self.assertEqual(batches[withdrawal]["status"], "undone")
        self.assertEqual(batches[first["id"]]["status"], "in_force")
        self.assertEqual(self.effective(), {4: "2"})

    def test_status_overridden_by_saved_boxes(self):
        self.save(60, [box_at(160, 100, "1"), box_at(900, 900, "3")])
        self.save(80, [box_at(180, 100, "1"), box_at(500, 500, "2"), box_at(900, 900, "3")])
        batches = self.batches()
        self.assertEqual({b["status"] for b in batches.values()}, {"resolved"})
        for b in batches.values():
            self.assertEqual(len(b["why"]), 1)
            self.assertTrue(b["why"][0].startswith("fragment 4: overridden by saved boxes"), b["why"])

    def test_batch_status_overridden_while_still_effective(self):
        # a label nobody withdrew, but a saved box on the fragment: resolved; replaced by a higher kind: resolved
        con = ba._connect(self.basedir, create=True)
        with con:
            d = {"chunk": 0, "fragment": 4, "first_frame": 50, "last_frame": 99}
            solver, _ = fl.write_batch(con, "solver", "s", [{**d, "label": "2"}, {**d, "fragment": 5, "label": "3"}], now=1.0)
            status = fl.batch_status(con, [solver])
            self.assertEqual((status[solver]["status"], status[solver]["in_force"]), ("in_force", 2))
            status = fl.batch_status(con, [solver], person=lambda chunk: {4})
            self.assertEqual((status[solver]["status"], status[solver]["in_force"]), ("in_force", 1))
            self.assertEqual(status[solver]["why"], ["fragment 4: overridden by saved boxes"])
            decision, _ = fl.write_batch(con, "decision", "p", [{**d, "fragment": 5, "label": "1"}], now=2.0)
            status = fl.batch_status(con, [solver, decision], person=lambda chunk: {4})
            self.assertEqual(status[solver]["status"], "resolved")
            self.assertIn(f"fragment 5: replaced by batch {decision} (decision, label 1)", status[solver]["why"])
            self.assertEqual(status[decision]["status"], "in_force")
            fl.undo_batch(con, decision, now=3.0)
            self.assertEqual(fl.batch_status(con, [decision])[decision]["status"], "undone")
        con.close()

    def test_no_completion_when_ambiguous_or_busy(self):
        frags = {3: {"first": 50, "last": 99, "lid": 2}, 4: {"first": 50, "last": 99, "lid": 1},
                 6: {"first": 60, "last": 70, "lid": 1}, 7: {"first": 55, "last": 65, "lid": 2}}
        # two fragments with idtrackerai's 1 then: no completion
        self.assertEqual(fl.plan_swaps(frags, {3: "1"}, set(), {}), {})
        # 2 is someone else's then (fragment 7 keeps it)
        del frags[6]
        self.assertEqual(fl.plan_swaps(frags, {3: "1"}, set(), {}), {})
        del frags[7]
        self.assertEqual(fl.plan_swaps(frags, {3: "1"}, set(), {}), {4: ("2", 3, "1")})
        # a fragment split by a tag is left to people
        self.assertEqual(fl.plan_swaps(frags, {3: "1"}, {4}, {}), {})
        # a fragment of 3 frames or fewer (mostly a second detection of a fly another row holds) gets none
        frags[4] = {"first": 50, "last": 52, "lid": 1, "n": 3}
        self.assertEqual(fl.plan_swaps(frags, {3: "1"}, set(), {}), {})

    def test_relabel_route_reports_the_completion(self):
        self.save(60, [box_at(160, 100, "2"), box_at(900, 900, "3")])
        self.save(62, [box_at(162, 100, "2"), box_at(900, 900, "3")])
        r = self.client.post("/api/annotate/relabel_fragments",
                             json={"experiment": FLAT, "frame_number": 61, "mapping": {"3": "1"}}).get_json()
        self.assertEqual(sorted(r["changed"]), [60, 62])
        self.assertEqual(r["swaps"], 1)
        self.assertEqual(self.effective(), {4: "2"})

    def test_write_batch_priorities(self):
        con = ba._connect(self.basedir, create=True)
        with con:
            d = {"chunk": 0, "fragment": 4, "first_frame": 50, "last_frame": 99}
            self.assertEqual(fl.write_batch(con, "decision", "a", [{**d, "label": "3"}], now=1.0)[1], 1)
            # a lower kind does not overwrite a decision
            self.assertEqual(fl.write_batch(con, "solver", "b", [{**d, "label": "2"}], now=2.0), (None, 0))
            # the same label again: nothing
            self.assertEqual(fl.write_batch(con, "decision", "a", [{**d, "label": "3"}], now=3.0), (None, 0))
            self.assertEqual(fl.effective(con)[(0, 4)]["label"], "3")
        con.close()


REAL = "/flyhostel_data/videos/FlyHostel1/3X/2026-11-22_17-00-00"


@unittest.skipIf(os.environ.get("FRAGMENT_REAL") == "0" or not os.path.exists(os.path.join(REAL, "flyhostel", "validation", "validator_annotations.db")),
                 "FlyHostel1_3X_2026-11-22_17-00-00 not here (FRAGMENT_REAL=0 skips it)")
class RealBatchStatusTest(unittest.TestCase):
    """item 242: the four swap batches of FlyHostel1_3X_2026-11-22_17-00-00 (chunks 121, 138), each completion withdrawn
    by the next batch once the person saved boxes on the fragment, read as resolved. On a copy of the sidecar; the
    database read only"""

    def test_resolved(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "flyhostel", "validation"))
            src = sqlite3.connect(f"file:{os.path.join(REAL, 'flyhostel', 'validation', 'validator_annotations.db')}?mode=ro", uri=True)
            dst = sqlite3.connect(ba.sidecar_path(tmp))
            src.backup(dst)
            src.close()
            dst.close()
            dbfile = os.path.join(REAL, "FlyHostel1_3X_2026-11-22_17-00-00.db")
            ro = sqlite3.connect(f"file:{dbfile}?mode=ro", uri=True)
            chunksize = int(float(ro.execute("SELECT value FROM METADATA WHERE field = 'chunksize'").fetchone()[0]))
            ro.close()
            batches = ba.fragment_batches_info({"basedir": tmp, "dbfile": dbfile, "chunksize": chunksize}, limit=50)
        swaps = [b for b in batches if b["kind"] == "swap" and b["chunks"] in ([121], [138]) and b["id"] <= 4]
        if len(swaps) != 4:
            self.skipTest("the sidecar changed since 2026-12-22")
        for b in swaps:
            self.assertEqual((b["status"], b["in_force"]), ("resolved", 0), b)
            self.assertTrue(all("overridden by saved boxes" in w for w in b["why"]), b["why"])


if __name__ == "__main__":
    unittest.main()
