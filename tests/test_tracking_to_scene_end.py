"""The Annotate tab's "idtrackerai → end" (Shift+T): idtrackerai's boxes of the frames after the current one, to the end
of the scene, read with GET /api/annotate/tracking_boxes and saved with POST /api/annotate/frames as one batch
(tracking_batch) that POST /api/annotate/tracking_boxes/<batch>/undo takes back. Synthetic experiment in a temporary
folder: python -m unittest tests.test_tracking_to_scene_end"""
import json
import os
import shutil
import sqlite3
import subprocess
import tempfile
import unittest

from flask import Flask

from idtrackerai_validator_server import box_annotations as ba
from tests.test_continuity_v2 import make_db

EXPERIMENT = "FlyHostel9/2X/2026-01-01_12-00-00"
FLAT = "FlyHostel9_2X_2026-01-01_12-00-00"


def box(x, y, label, half=30):
    return {"x0": x - half, "y0": y - half, "x1": x + half, "y1": y + half, "label": label}


def labels(boxes):
    """{centre x: label}"""
    return {round((b["x0"] + b["x1"]) / 2): b["label"] for b in boxes}


class TrackingToSceneEndTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.basedir = os.path.join(self.tmp.name, EXPERIMENT)
        os.makedirs(os.path.join(self.basedir, "flyhostel", "validation"))
        self.db = os.path.join(self.basedir, FLAT + ".db")
        # two flies, idtrackerai's local identities 1 (fragment 3, x 130) and 2 (fragment 4, x 500) in frames 40-79
        make_db(self.db, {fn: [(130, 100, 1, 3), (500, 500, 2, 4)] for fn in range(40, 80)})
        self.state = {"experiment": EXPERIMENT, "basedir": self.basedir, "dbfile": self.db, "chunksize": 1000,
                      "n_animals": 2, "contours": lambda fn: [], "size": lambda: (2100, 2100)}
        ba._chunk_labels.clear()
        app = Flask(__name__)
        app.secret_key = "test"
        ba.register_box_annotations(app, get_state=lambda: self.state)
        self.client = app.test_client()
        with self.client.session_transaction() as sess:
            sess["user"] = "tester"

    def tearDown(self):
        __import__('idtrackerai_validator_server.box_annotations', fromlist=['x']).wait_swaps()
        self.tmp.cleanup()

    def sidecar(self):
        return sqlite3.connect(ba.sidecar_path(self.basedir))

    def saved(self):
        con = self.sidecar()
        try:
            return {fn: (a, u) for fn, a, u in con.execute("SELECT frame_number, author, updated FROM frames")}
        finally:
            con.close()

    def boxes_of(self, fn):
        con = self.sidecar()
        try:
            return ba.read_boxes(con, "WHERE b.frame_number = ?", (fn,)).get(fn)
        finally:
            con.close()

    def fetch(self, first, last, after):
        """What the client does: ask until `next` is null"""
        out, nxt = {}, first
        while nxt is not None:
            r = self.client.get(f"/api/annotate/tracking_boxes?first={nxt}&last={last}&after={after}&experiment={FLAT}")
            self.assertEqual(r.status_code, 200, r.get_json())
            d = r.get_json()
            self.assertEqual(d["errors"], {})
            out.update({int(k): v for k, v in d["frames"].items()})
            nxt = d["next"]
        return out

    def test_same_boxes_as_the_button(self):
        # the person corrected frame 42: the fly at x 130 is "2" (idtrackerai: 1)
        self.client.post("/api/annotate/frame/42", json={"boxes": [box(130, 100, "2"), box(500, 500, "1")]})
        got = self.fetch(43, 50, 42)
        self.assertEqual(sorted(got), list(range(43, 51)))
        for fn in (43, 47, 50):
            button = self.client.get(f"/api/annotate/frame/{fn}?proposal=tracking").get_json()
            self.assertEqual(button["source"], "tracking")
            plain = [{k: b[k] for k in ba.BOX_COLUMNS if k in b} for b in button["boxes"]]
            self.assertEqual(got[fn], ba.check_boxes(plain, 2))
            self.assertEqual(labels(got[fn]), {130: "2", 500: "1"})     # the label given in frame 42 carried

    def test_replaced_frames_give_no_labels(self):
        self.client.post("/api/annotate/frame/42", json={"boxes": [box(130, 100, "2"), box(500, 500, "1")]})
        # frame 45 saved with idtrackerai's names: it is replaced, so frame 46 still takes frame 42's labels
        self.client.post("/api/annotate/frame/45", json={"boxes": [box(130, 100, "1"), box(500, 500, "2")]})
        self.assertEqual(labels(self.client.get("/api/annotate/frame/46?proposal=tracking").get_json()["boxes"]),
                         {130: "1", 500: "2"})       # the button: nearest saved frame before, 45
        got = self.fetch(43, 50, 42)
        self.assertEqual(labels(got[46]), {130: "2", 500: "1"})
        self.assertEqual(labels(got[45]), {130: "2", 500: "1"})

    def test_budget_and_refusals(self):
        out, errors, nxt = ba.tracking_boxes(self.state, 40, 79, 39, budget_s=0)
        self.assertEqual((sorted(out), errors, nxt), ([40], {}, 41))     # one frame at least, then where to go on
        bad = ["first=50&last=43&after=42", "first=43&last=50&after=43", "first=x&last=50", "last=50",
               f"first=0&last={ba.MAX_SCENE_LENGTH}"]
        for q in bad:
            self.assertEqual(self.client.get(f"/api/annotate/tracking_boxes?{q}").status_code, 400, q)
        self.assertEqual(self.client.get("/api/annotate/tracking_boxes?first=43&last=50&experiment=other").status_code, 409)

    def apply(self, first, last, after, size=None):
        """Save the boxes as the client does: requests of `size` frames, the first starting the batch"""
        got = self.fetch(first, last, after)
        frames = sorted(got)
        size = size or len(frames)
        batch = None
        for k in range(0, len(frames), size):
            part = frames[k:k + size]
            tb = {"after": after, "first": first, "last": last} if batch is None else {"id": batch}
            r = self.client.post("/api/annotate/frames", json={
                "experiment": FLAT, "tracking_batch": tb,
                "frames": [{"frame_number": fn, "boxes": got[fn]} for fn in part]})
            self.assertEqual(r.status_code, 200, r.get_json())
            d = r.get_json()
            self.assertEqual(d["errors"], {})
            self.assertEqual(len(d["saved"]), len(part))
            batch = d["batch"]
        return batch, got

    def test_apply_and_undo(self):
        self.client.post("/api/annotate/frame/41", json={"boxes": [box(130, 100, "2"), box(500, 500, "1")]})
        here = [box(130, 100, "2"), box(500, 500, "1", half=40)]
        self.client.post("/api/annotate/frame/42", json={"boxes": here})           # the current frame
        human = [box(131, 101, "1"), box(499, 499, "2")]
        self.client.post("/api/annotate/frame/45", json={"boxes": human})          # a person's frame, replaced
        before = self.saved()
        batch, got = self.apply(43, 50, 42, size=3)          # three requests, one batch
        after = self.saved()
        # the current frame and those before it untouched; 43-50 saved with idtrackerai's boxes
        self.assertEqual({fn: after[fn] for fn in (41, 42)}, {fn: before[fn] for fn in (41, 42)})
        self.assertEqual(self.boxes_of(42), ba.check_boxes(here, 2))
        self.assertEqual(sorted(after), [41, 42] + list(range(43, 51)))
        for fn in range(43, 51):
            self.assertEqual(self.boxes_of(fn), got[fn])
            self.assertEqual(after[fn][0], "tester")
        self.assertIsNone(self.boxes_of(51))
        con = self.sidecar()
        logs = [a for (a,) in con.execute("SELECT author FROM log WHERE frame_number = 47")]
        self.assertEqual(logs, [f"tester (idtrackerai boxes after frame 42, batch {batch})"])
        con.close()
        info = self.client.get("/api/annotate/scenes").get_json()["tracking_batches"][0]
        self.assertEqual((info["id"], info["after"], info["first"], info["last"], info["frames"], info["kept"], info["undone"]),
                         (batch, 42, 43, 50, 8, 8, None))
        # frame 48 corrected after it: kept by the undo
        self.client.post("/api/annotate/frame/48", json={"boxes": human})
        r = self.client.post(f"/api/annotate/tracking_boxes/{batch}/undo", json={"experiment": FLAT})
        self.assertEqual(r.status_code, 200, r.get_json())
        d = r.get_json()
        self.assertEqual((d["restored"], d["unsaved"], d["kept"]), (1, 6, 1))
        undone = self.saved()
        self.assertEqual(sorted(undone), [41, 42, 45, 48])
        self.assertEqual(undone[45], before[45])                 # author and time as they were
        self.assertEqual(self.boxes_of(45), ba.check_boxes(human, 2))
        self.assertEqual(self.boxes_of(48), ba.check_boxes(human, 2))
        con = self.sidecar()
        last = con.execute("SELECT author, boxes FROM log WHERE frame_number = 45 ORDER BY rowid DESC LIMIT 1").fetchone()
        self.assertEqual(last[0], f"tester (undo idtrackerai boxes, batch {batch})")
        self.assertEqual(json.loads(last[1]), ba.check_boxes(human, 2))
        con.close()
        self.assertEqual(self.client.post(f"/api/annotate/tracking_boxes/{batch}/undo", json={"experiment": FLAT}).status_code, 409)
        self.assertEqual(self.client.post("/api/annotate/tracking_boxes/999/undo", json={"experiment": FLAT}).status_code, 404)
        self.assertEqual(self.client.post(f"/api/annotate/tracking_boxes/{batch}/undo", json={"experiment": "x"}).status_code, 409)

    def test_batch_refusals(self):
        boxes = [box(130, 100, "1"), box(500, 500, "2")]

        def post(fn, tb):
            return self.client.post("/api/annotate/frames", json={"experiment": FLAT, "tracking_batch": tb,
                                                                  "frames": [{"frame_number": fn, "boxes": boxes}]})
        self.assertEqual(post(42, {"after": 42, "first": 43, "last": 50}).status_code, 400)     # not after it
        self.assertEqual(post(42, {"after": 42, "first": 42, "last": 50}).status_code, 400)
        self.assertEqual(post(44, {"id": 7}).status_code, 400)                                  # no such batch
        self.assertEqual(post(44, "x").status_code, 400)
        self.assertEqual(self.saved(), {})                                                     # nothing written
        r = post(44, {"after": 42, "first": 43, "last": 50})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(post(60, {"id": r.get_json()["batch"]}).status_code, 400)              # outside its range
        self.assertEqual(sorted(self.saved()), [44])


CLIENT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "idtrackerai-validator-client")
NODE = os.environ.get("NODE") or shutil.which("node") or os.path.expanduser("~/opt/node-v18.16.0-linux-x64/bin/node")


@unittest.skipUnless(os.path.exists(os.path.join(CLIENT, "src", "trackingToEnd.test.js")) and os.path.exists(NODE),
                     "needs the client checkout and node >= 18")
class TrackingToEndClientTest(unittest.TestCase):
    def test_node(self):
        """the client's frames and confirmation (src/trackingToEnd.js)"""
        run = subprocess.run([NODE, "--test", "src/trackingToEnd.test.js"], cwd=CLIENT, capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stdout[-3000:] + run.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()
