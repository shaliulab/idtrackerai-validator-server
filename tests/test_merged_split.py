"""Continuity v2 prototypes of docs/annotate_proposals_2026-12.md, on synthetic data: merged blobs split in two
(RunV2(split=True), box_annotations.split_boxes, ?split=1) and the frames to look at ("uncertain",
/api/annotate/uncertain): python -m unittest tests.test_merged_split"""
import os
import sqlite3
import tempfile
import unittest

import cv2
import numpy as np
from flask import Flask

from idtrackerai_validator_server import box_annotations as ba, continuity
from tests.test_continuity_v2 import make_db

NOTCHES = [(1000.0, 50.0)]
EXPERIMENT = "FlyHostel9/3X/2026-01-01_12-00-00"
FLAT = "FlyHostel9_3X_2026-01-01_12-00-00"
SCENE_QC = ("index,all_valid_ids,min_distance,max_velocity,gap_n_frames,gap_distance,maintains_id,between_chunks,"
            "broken,length,n_failed_fragments,pass,scene_start\n"
            "0,False,0,0,0,0,True,0,0,20,0,False,30\n")


def start(*positions):
    return {lab: (x, y, True) for lab, (x, y) in enumerate(positions, 1)}


def rows(*flies):
    """(x, y, lid, fragment, area) per detection"""
    return [(float(x), float(y), lid, frag, float(area)) for x, y, lid, frag, area in flies]


class SplitRunTest(unittest.TestCase):

    def run_merge(self, split):
        # flies 1 and 2 side by side (60 px apart), fly 3 far; then 1 and 2 make one blob of twice the area
        run = continuity.RunV2("x.db", 0, "saved", start((100, 100), (160, 100), (600, 600)), NOTCHES, 3,
                               {1: 1, 2: 2, 3: 3}, split=split)
        run.step(1, rows((100, 100, 1, 1, 2000), (160, 100, 2, 2, 2000), (600, 600, 3, 3, 2000)))
        res = run.step(2, rows((130, 100, 0, 4, 4100), (600, 600, 3, 3, 2000)))
        return run, res

    def test_default_keeps_the_lost_fly_as_ghost(self):
        _, res = self.run_merge(False)
        self.assertEqual(res["splits"], [])
        self.assertEqual([g[0] for g in res["ghosts"]], [2])

    def test_merged_blob_split_in_two(self):
        run, res = self.run_merge(True)
        self.assertEqual(res["ghosts"], [])
        self.assertEqual(len(res["splits"]), 1)
        i, ((lab_a, xa, _), (lab_b, xb, _)) = res["splits"][0]
        self.assertEqual(i, 0)
        self.assertEqual(res["rows"][0][0], lab_a)
        self.assertEqual({lab_a, lab_b}, {1, 2})
        # the lost fly's half is on its side (fly 2 was right of the blob's centroid)
        half = continuity.RunV2.MERGE_HALF_K * np.sqrt(2000)
        self.assertAlmostEqual(xb, 130 + half if lab_b == 2 else 130 - half)
        self.assertAlmostEqual(xa, 130 - half if lab_b == 2 else 130 + half)
        self.assertIn("split in two", res["rows"][0][1])
        self.assertEqual(res["rows"][0][2], "medium")
        # the lost fly follows its half: when they part, each takes its own side
        res = run.step(3, rows((90, 100, 0, 5, 2000), (170, 100, 0, 6, 2000), (600, 600, 3, 3, 2000)))
        self.assertEqual([lab for lab, _, _ in res["rows"]], [1, 2, 3])

    def test_no_split_of_a_normal_blob(self):
        run = continuity.RunV2("x.db", 0, "saved", start((100, 100), (160, 100), (600, 600)), NOTCHES, 3, split=True)
        run.step(1, rows((100, 100, 1, 1, 2000), (160, 100, 2, 2, 2000), (600, 600, 3, 3, 2000)))
        res = run.step(2, rows((100, 100, 1, 1, 2100), (600, 600, 3, 3, 2000)))
        self.assertEqual(res["splits"], [])
        self.assertEqual([g[0] for g in res["ghosts"]], [2])

    def test_uncertain(self):
        run = continuity.RunV2("x.db", 0, "saved", start((100, 100), (400, 100), (600, 600)), NOTCHES, 3,
                               {1: 1, 2: 2, 3: 3})
        quiet = rows((101, 100, 1, 1, 2000), (400, 100, 2, 2, 2000), (600, 600, 3, 3, 2000))
        self.assertEqual(run.step(1, quiet)["uncertain"], [])
        self.assertEqual(run.step(2, quiet)["uncertain"], [])
        # fly 2 lost: one detection less
        why = run.step(3, rows((101, 100, 1, 1, 2000), (600, 600, 3, 3, 2000)))["uncertain"]
        self.assertIn("fly 2 lost", why)
        self.assertTrue(any("detections instead of" in w for w in why))
        # back, with a new fragment of idtrackerai's: reappeared (not a fragment change: it was not detected)
        why = run.step(4, rows((101, 100, 1, 1, 2000), (400, 100, 2, 9, 2000), (600, 600, 3, 3, 2000)))["uncertain"]
        self.assertFalse(any("fragment" in w for w in why))
        self.assertEqual(run.step(5, rows((101, 100, 1, 1, 2000), (400, 100, 2, 9, 2000), (600, 600, 3, 3, 2000)))["uncertain"], [])
        # fly 1's fragment changes
        why = run.step(6, rows((101, 100, 1, 7, 2000), (400, 100, 2, 9, 2000), (600, 600, 3, 3, 2000)))["uncertain"]
        self.assertEqual(why, ["fly 1: new idtrackerai fragment"])

    def test_uncertain_crossing(self):
        run = continuity.RunV2("x.db", 0, "saved", start((100, 100), (130, 100), (600, 600)), NOTCHES, 3,
                               {1: 1, 2: 2, 3: 3})
        why = run.step(1, rows((112, 100, 0, 1, 2000), (135, 100, 2, 2, 2000), (600, 600, 3, 3, 2000)))["uncertain"]
        self.assertTrue(any("crossing" in w for w in why))


class SplitBoxesTest(unittest.TestCase):

    def test_blob_cut_across_its_major_axis(self):
        # two 60 x 30 px flies end to end, one blob from x = 100 to 220
        mask = np.zeros((400, 400), np.uint8)
        cv2.rectangle(mask, (100, 100), (219, 129), 255, -1)
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2]
        contours = [c.reshape(-1, 2).tolist() for c in contours]
        halves = [(1, 140.0, 115.0), (2, 190.0, 115.0)]
        boxes = {lab: box for lab, *box in ba.split_boxes(160, 115, contours, halves, 60, 40, 400, 400)}
        self.assertEqual(set(boxes), {1, 2})
        self.assertAlmostEqual((boxes[1][0] + boxes[1][2]) / 2, 130, delta=1)
        self.assertAlmostEqual((boxes[2][0] + boxes[2][2]) / 2, 190, delta=1)
        self.assertGreaterEqual(boxes[1][3] - boxes[1][1], ba.MIN_BOX)

    def test_without_blob(self):
        boxes = ba.split_boxes(160, 115, [], [(1, 140.0, 115.0), (2, 190.0, 115.0)], 60, 40, 400, 400)
        self.assertEqual([(lab, (x0 + x1) / 2) for lab, x0, _, x1, _ in boxes], [(1, 140.0), (2, 190.0)])


class RoutesTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.basedir = os.path.join(self.tmp.name, EXPERIMENT)
        os.makedirs(os.path.join(self.basedir, "flyhostel", "validation"))
        self.db = os.path.join(self.basedir, FLAT + ".db")
        far = [(600, 600, 3, 3, 2000), (300, 600, 4, 7, 2000)]
        frames = {fn: [(100, 100, 1, 1, 2000), (160, 100, 2, 2, 2000)] + far for fn in range(30)}
        frames.update({fn: [(130, 100, 0, 4, 4100)] + far for fn in range(30, 40)})   # 1 + 2 merged
        frames.update({fn: [(100, 100, 1, 5, 2000), (160, 100, 2, 6, 2000)] + far for fn in range(40, 60)})
        make_db(self.db, {})
        con = sqlite3.connect(self.db)
        for fn, flies in frames.items():
            for i, (x, y, lid, frag, area) in enumerate(flies):
                con.execute("INSERT INTO ROI_0 (frame_number, in_frame_index, x, y, fragment, area) VALUES (?,?,?,?,?,?)",
                            (fn, i, x, y, frag, area))
                con.execute("INSERT INTO IDENTITY (frame_number, in_frame_index, local_identity, identity) VALUES (?,?,?,?)",
                            (fn, i, lid, lid))
        con.commit()
        con.close()
        with open(os.path.join(self.basedir, "flyhostel", "validation", "scene_qc.csv"), "w") as handle:
            handle.write(SCENE_QC)
        mask = np.zeros((800, 800), np.uint8)
        cv2.rectangle(mask, (70, 85), (189, 114), 255, -1)
        blob = [c.reshape(-1, 2).tolist() for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2]]
        self.state = {"experiment": EXPERIMENT, "basedir": self.basedir, "dbfile": self.db, "chunksize": 1000,
                      "n_animals": 4, "contours": lambda fn: blob if 30 <= fn < 40 else [], "size": lambda: (800, 800)}
        for cache in (continuity._runs, continuity._notches, continuity._anchors, ba._scene_cache):
            cache.clear()
        app = Flask(__name__)
        app.secret_key = "test"
        ba.register_box_annotations(app, get_state=lambda: self.state)
        self.client = app.test_client()

    def tearDown(self):
        self.tmp.cleanup()

    def test_frame_split_opt_in(self):
        plain = self.client.get("/api/annotate/frame/35?continuity=2").get_json()
        self.assertEqual(plain["source"], "continuity2")
        self.assertIn("kept where it was last seen", " ".join(b.get("note", "") for b in plain["boxes"]))
        split = self.client.get("/api/annotate/frame/35?continuity=2&split=1").get_json()
        labels = sorted(b["label"] for b in split["boxes"])
        self.assertEqual(labels, ["1", "2", "3", "4"])
        merged = [b for b in split["boxes"] if b["label"] in ("1", "2")]
        centres = sorted((b["x0"] + b["x1"]) / 2 for b in merged)
        self.assertAlmostEqual(centres[0], 100, delta=3)
        self.assertAlmostEqual(centres[1], 160, delta=3)
        self.assertNotIn("kept where", " ".join(b.get("note", "") for b in split["boxes"]))
        # version 1 ignores it, and says nothing about uncertainty
        v1 = self.client.get("/api/annotate/frame/35?continuity=1&split=1").get_json()
        self.assertIsNone(v1["uncertain"])

    def test_uncertain_frames(self):
        out = self.client.get("/api/annotate/uncertain/30").get_json()
        self.assertEqual(out["stretch"][0], 30)
        # the merged flies part at frame 40 (one detection more); frames 31-39 can be taken as proposed
        self.assertEqual(out["next"], 40)
        self.assertEqual([fn for fn, _ in out["frames"]], [40])
        out = self.client.get("/api/annotate/uncertain/30?split=0").get_json()
        self.assertEqual(out["next"], 40)
        self.assertEqual(self.client.get("/api/annotate/uncertain/10").status_code, 404)


if __name__ == "__main__":
    unittest.main()
