"""Continuity v2 with merged blobs split in two (docs/annotate_proposals_2026-12.md), on synthetic data: the tracker
(RunV2(split=True)), its boxes and their fragment link, the choice in every route that makes proposals (frames, easy
scenes, Accept easy, pre-download) and the scorer of such runs; and the frames to look at ("uncertain",
/api/annotate/uncertain: the jump to the next one saves nothing): python -m unittest tests.test_merged_split"""
import gzip
import json
import os
import sqlite3
import tempfile
import time
import unittest

import cv2
import numpy as np
from flask import Flask

from idtrackerai_validator_server import annotate_pack, annotation_merge, box_annotations as ba, continuity, scene_scorer
from idtrackerai_validator_server.jobs import _jobs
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


class FragmentLinkTest(unittest.TestCase):
    """A box saying which fragment it is (the detection's half of a split blob)"""
    ROWS = [{"x": 130.0, "y": 100.0, "fragment": 4}, {"x": 600.0, "y": 600.0, "fragment": 3}]

    def boxes(self, **link):
        # the halves of the blob at x = 130: fly 1 left (its box ends before the centroid), fly 2 right (holds it)
        return [{"x0": 70, "y0": 75, "x1": 128, "y1": 125, "label": "1", **link},
                {"x0": 126, "y0": 75, "x1": 190, "y1": 125, "label": "2"},
                {"x0": 570, "y0": 570, "x1": 630, "y1": 630, "label": "3"}]

    def test_geometry_alone_gives_it_to_the_wrong_half(self):
        self.assertEqual(ba.box_fragments(self.boxes(), self.ROWS), [None, 4, 3])

    def test_both_boxes_on_the_centroid_without_link(self):
        boxes = self.boxes()
        boxes[0]["x1"] = 140
        self.assertEqual(ba.box_fragments(boxes, self.ROWS), [None, None, 3])      # a crossing: to neither
        boxes[0]["fragment"] = 4
        self.assertEqual(ba.box_fragments(boxes, self.ROWS), [4, None, 3])

    def test_linked(self):
        self.assertEqual(ba.box_fragments(self.boxes(fragment=4), self.ROWS), [4, None, 3])

    def test_link_that_does_not_hold(self):
        self.assertEqual(ba.box_fragments(self.boxes(fragment=9), self.ROWS), [None, 4, 3])    # no such fragment here
        boxes = self.boxes(fragment=3)     # fragment 3 is across the arena
        self.assertEqual(ba.box_fragments(boxes, self.ROWS), [None, 4, 3])
        boxes = self.boxes(fragment=4)
        boxes[0]["label"] = "CROSSING"     # a tag takes no fragment
        self.assertEqual(ba.box_fragments(boxes, self.ROWS), [None, 4, 3])

    def test_tracker_starts_from_the_link(self):
        r = rows((130, 100, 0, 4, 4100), (600, 600, 3, 3, 2000))
        at = continuity._box_positions(self.boxes(fragment=4), r)
        self.assertEqual(at[1], (130.0, 100.0, True))
        self.assertEqual(at[2], (158.0, 100.0, False))
        self.assertEqual(continuity._box_fragments(self.boxes(fragment=4), r), {1: 4, 3: 3})
        self.assertEqual(continuity._box_fragments(self.boxes(), r), {2: 4, 3: 3})

    def test_check_boxes(self):
        self.assertEqual(ba.check_boxes(self.boxes(fragment="4"), 3)[0]["fragment"], 4)
        self.assertNotIn("fragment", ba.check_boxes(self.boxes(fragment=None), 3)[0])
        with self.assertRaises(ValueError):
            ba.check_boxes(self.boxes(fragment="x"), 3)


class ScorerTest(unittest.TestCase):

    def result(self, a=1, b=2):
        return {"rows": [(a, f"merged with fly {b}: split in two", "medium")], "ghosts": [],
                "splits": [(0, [(a, 100.0, 100.0), (b, 160.0, 100.0)])]}

    def kinds(self, *boxes, **kw):
        boxes = [{"x0": x - 30, "y0": 70, "x1": x + 30, "y1": 130, "label": str(lab)} for lab, x in boxes]
        return [k for k, _ in scene_scorer.frame_errors(boxes, rows((130, 100, 0, 4, 4100)), self.result(**kw))]

    def test_errors_of_a_split_blob(self):
        self.assertEqual(self.kinds((1, 100), (2, 160)), [])
        self.assertEqual(self.kinds((1, 160), (2, 100)), ["wrong_split"])               # the other way round
        self.assertEqual(self.kinds((1, 130)), ["wrong_split"])                         # one fly there
        self.assertEqual(self.kinds((1, 100), (3, 160)), ["wrong_split", "missing_fly"])
        self.assertEqual(self.kinds((1, 100), (2, 700)), ["wrong_split"])               # fly 2 is elsewhere
        self.assertIn("wrong_split", scene_scorer.ID_ERRORS)

    def test_models_not_mixed(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = scene_scorer.MODEL_PATH, scene_scorer.MODEL_SPLIT_PATH
            self.assertNotEqual(*paths)
            scene_scorer.MODEL_PATH, scene_scorer.MODEL_SPLIT_PATH = (os.path.join(tmp, n) for n in ("a.pkl", "b.pkl"))
            try:
                scene_scorer.save_model({"threshold": 0.5})      # as trained before the split existed
                self.assertIsNotNone(scene_scorer.load_model())
                self.assertIsNone(scene_scorer.load_model(split=True))
                scene_scorer.save_model({"threshold": 0.5}, scene_scorer.MODEL_SPLIT_PATH)     # the wrong file there
                self.assertIsNone(scene_scorer.load_model(split=True))
                scene_scorer.save_model({"threshold": 0.5, "split": True}, scene_scorer.MODEL_SPLIT_PATH)
                os.utime(scene_scorer.MODEL_SPLIT_PATH, (1, 1))       # the two files written within a clock tick
                self.assertIsNone(scene_scorer.load_model(split=True))      # of runs without the swap check
                scene_scorer.save_model({"threshold": 0.5, "split": True, "split_version": continuity.SPLIT_VERSION},
                                        scene_scorer.MODEL_SPLIT_PATH)
                os.utime(scene_scorer.MODEL_SPLIT_PATH, (2, 2))
                self.assertTrue(scene_scorer.load_model(split=True)["split"])
                with self.assertRaises(RuntimeError):
                    scene_scorer.score_scenes("x.db", [], 1000, 2, None, None, model={"split": True})
            finally:
                scene_scorer.MODEL_PATH, scene_scorer.MODEL_SPLIT_PATH = paths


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
        for cache in (continuity._runs, continuity._notches, continuity._anchors, ba._scene_cache, ba._easy_cache, ba._chunk_labels):
            cache.clear()
        self._dirs = ba.EASY_CACHE_DIR, scene_scorer.MODEL_PATH, scene_scorer.MODEL_SPLIT_PATH, annotate_pack.lab_paths.ANNOTATE_PACK_CACHE
        ba.EASY_CACHE_DIR = os.path.join(self.tmp.name, "easy")
        scene_scorer.MODEL_PATH = os.path.join(self.tmp.name, "model.pkl")
        scene_scorer.MODEL_SPLIT_PATH = os.path.join(self.tmp.name, "model_split.pkl")
        annotate_pack.lab_paths.ANNOTATE_PACK_CACHE = os.path.join(self.tmp.name, "pack")
        app = Flask(__name__)
        app.secret_key = "test"
        ba.register_box_annotations(app, get_state=lambda: self.state)
        self.client = app.test_client()
        with self.client.session_transaction() as sess:
            sess["user"] = "tester"

    def tearDown(self):
        __import__('idtrackerai_validator_server.box_annotations', fromlist=['x']).wait_swaps()
        ba.EASY_CACHE_DIR, scene_scorer.MODEL_PATH, scene_scorer.MODEL_SPLIT_PATH, \
            annotate_pack.lab_paths.ANNOTATE_PACK_CACHE = self._dirs
        self.tmp.cleanup()

    def frame(self, fn, query="continuity=2&split=1"):
        return self.client.get(f"/api/annotate/frame/{fn}?{query}").get_json()

    def box(self, data, label):
        return next(b for b in data["boxes"] if b["label"] == label)

    def wait(self, job):
        t = time.time()
        while _jobs[str(job["id"])].status == "running" and time.time() - t < 30:
            time.sleep(0.02)
        self.assertEqual(_jobs[str(job["id"])].status, "done", _jobs[str(job["id"])].error)
        return _jobs[str(job["id"])]

    def test_frame_split_or_not(self):
        plain = self.client.get("/api/annotate/frame/35?continuity=2&split=0").get_json()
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

    def test_the_detections_half_carries_its_fragment(self):
        split = self.frame(35)
        linked = [b for b in split["boxes"] if b.get("fragment") is not None]
        self.assertEqual([b["fragment"] for b in linked], [4])
        self.assertIn(linked[0]["label"], ("1", "2"))
        self.assertFalse([b for b in self.frame(35, "continuity=2&split=0")["boxes"] if "fragment" in b])
        # kept when the frame is saved, read again, and by a copy of the annotations merged elsewhere
        self.assertEqual(self.client.post("/api/annotate/frame/35", json={"boxes": split["boxes"]}).status_code, 200)
        saved = self.frame(35)
        self.assertEqual(saved["source"], "saved")
        self.assertEqual(self.box(saved, linked[0]["label"])["fragment"], 4)
        mine = os.path.join(self.tmp.name, "mine.db")
        ba.connect_path(mine).close()
        path = ba.sidecar_path(self.basedir)
        the_plan = annotation_merge.plan(mine, path, "tester", "me", 0, 0)
        annotation_merge.apply(mine, the_plan)
        con = ba.connect_path(mine)
        self.assertEqual(sorted(b.get("fragment", 0) for b in ba.read_boxes(con)[35]), [0, 0, 0, 4])
        con.close()

    def test_labels_follow_the_fragment_of_a_split_blob(self):
        """A label changed on the detection's half reaches the saved frames of that fragment, as any other"""
        for fn in (33, 34, 35):
            self.client.post(f"/api/annotate/frame/{fn}", json={"boxes": self.frame(fn)["boxes"]})
        half = next(b for b in self.frame(35)["boxes"] if b.get("fragment") == 4)["label"]
        other = {"1": "2", "2": "1"}[half]
        where = {lab: self.box(self.frame(34), lab)["x0"] for lab in "12"}
        r = self.client.post("/api/annotate/relabel_fragments", json={
            "experiment": FLAT, "frame_number": 33, "mapping": {"4": other}}).get_json()
        self.assertEqual(r["changed"], [34, 35])
        after = self.frame(34)
        self.assertEqual({lab: self.box(after, lab)["x0"] for lab in "12"}, {"1": where["2"], "2": where["1"]})

    def test_older_annotations_database(self):
        """A sidecar made before boxes had a fragment: upgraded when opened, read as it is when opened read-only"""
        path = ba.sidecar_path(self.basedir)
        con = sqlite3.connect(path)
        con.executescript("CREATE TABLE boxes (frame_number INTEGER, x0 REAL, y0 REAL, x1 REAL, y1 REAL, label TEXT);"
                          "CREATE TABLE frames (frame_number INTEGER PRIMARY KEY, author TEXT, updated REAL, n_boxes INTEGER);"
                          "INSERT INTO boxes VALUES (31, 1, 2, 60, 70, '1'); INSERT INTO frames VALUES (31, 'a', 1.0, 1)")
        con.commit()
        box = {"x0": 1.0, "y0": 2.0, "x1": 60.0, "y1": 70.0, "label": "1"}
        self.assertEqual(ba.read_boxes(con), {31: [box]})
        con.close()
        self.assertEqual(self.frame(31)["boxes"], [box])

    def test_easy_scenes_of_the_choice(self):
        easy = {}
        for split in (0, 1):
            url = f"/api/annotate/scenes?easy=rules&continuity=2&split={split}"
            got = self.client.get(url).get_json()
            self.assertEqual(got["easy"]["split"], bool(split))
            self.wait(got["easy"]["pending"])
            easy[split] = self.client.get(url).get_json()["easy"]["scenes"]
        self.assertEqual(easy[0], {})                # fly lost away from the notches
        self.assertEqual(bool(easy[1]), continuity.EASY_SPLITS)
        self.assertEqual(sorted(os.listdir(ba.EASY_CACHE_DIR)), [f"{FLAT}.json", f"{FLAT}.split.json"])
        # v1 never splits
        self.assertFalse(self.client.get("/api/annotate/scenes?easy=rules&continuity=1&split=1").get_json()["easy"]["split"])
        options = self.client.get("/api/annotate/scenes").get_json()["options"]
        self.assertTrue(options["split_default"])
        self.assertFalse(options["learned_split_available"])
        scene_scorer.save_model({"threshold": 0.5}, scene_scorer.MODEL_PATH)      # only the other model is there
        learned = self.client.get("/api/annotate/scenes?easy=learned&continuity=2&split=1").get_json()
        self.assertTrue(learned["options"]["learned_available"])
        self.assertIn("--split", learned["easy"]["error"])

    def test_split_v2_is_what_a_request_without_choice_gets(self):
        """The server's default (lab_paths, no environment variable set): continuity v2 with merged flies split"""
        import subprocess
        import sys
        env = {k: v for k, v in os.environ.items() if k not in ("ANNOTATE_CONTINUITY_VERSION", "ANNOTATE_SPLIT_MERGED")}
        code = ("from idtrackerai_validator_server import box_annotations as ba; "
                "print(ba.continuity_version(), ba.split_choice(None, ba.continuity_version()), "
                "ba.split_choice('0', 2), ba.split_choice(None, 1))")

        def defaults(**extra):
            out = subprocess.run([sys.executable, "-c", code], env={**env, **extra}, capture_output=True, text=True, check=True)
            return out.stdout.split()

        self.assertEqual(defaults(), ["2", "True", "False", "False"])
        self.assertEqual(defaults(ANNOTATE_CONTINUITY_VERSION="1"), ["1", "False", "False", "False"])
        self.assertEqual(defaults(ANNOTATE_SPLIT_MERGED="0"), ["2", "False", "False", "False"])
        self.assertEqual(self.frame(36)["boxes"], self.frame(36, "continuity=2&split=1")["boxes"])
        self.assertNotEqual(self.frame(36)["boxes"], self.frame(36, "continuity=2&split=0")["boxes"])
        self.assertEqual(self.frame(36)["source"], "continuity2")

    def test_accept_easy_saves_the_proposal_chosen(self):
        for split, name in ((True, "continuity2 split"), (False, "continuity2")):
            shown = self.frame(36, f"continuity=2&split={int(split)}")["boxes"]
            r = self.client.post("/api/annotate/accept_easy", json={
                "experiment": FLAT, "continuity": 2, "split": split, "method": "rules", "scenes": [{"start": 30, "length": 20}]})
            batch = self.wait(r.get_json()["job"]).result["batch"]
            saved = self.frame(36)
            self.assertEqual(saved["source"], "saved")
            keys = ("x0", "y0", "x1", "y1", "label", "fragment")
            self.assertEqual([[b.get(k) for k in keys] for b in saved["boxes"]],
                             [[round(b[k], 1) if k[0] in "xy" else b.get(k) for k in keys] for b in shown])
            con = sqlite3.connect(ba.sidecar_path(self.basedir))
            self.assertEqual(con.execute("SELECT author FROM log WHERE frame_number = 36 ORDER BY rowid DESC LIMIT 1").fetchone()[0],
                             f"tester (accepted easy scene, {name}, rules, batch {batch})")
            con.close()
            self.assertEqual(self.client.get("/api/annotate/scenes").get_json()["accept_batches"][0]["split"], split)
            self.client.post(f"/api/annotate/accept_easy/{batch}/undo", json={"experiment": FLAT})

    def test_pre_download_per_choice(self):
        sigs, kept = {}, {}
        for choice in ((1, False), (2, False), (2, True)):
            sigs[choice] = annotate_pack.chunk_sigs(self.state, [0], *choice)[0]
            raw = annotate_pack.chunk_data(self.state, 0, [35], sigs[choice], *choice)
            kept[choice] = json.loads(gzip.decompress(raw))["frames"]["35"]
            query = f"continuity={choice[0]}&split={int(choice[1])}"
            self.assertEqual(kept[choice]["boxes"], self.frame(35, query)["boxes"])
        self.assertEqual(len(set(sigs.values())), 3)
        for choice, sig in sigs.items():        # none wrote over another's
            self.assertEqual(annotate_pack.kept_sig(EXPERIMENT, 0, *choice), sig)
        self.assertEqual(annotate_pack._data_path(EXPERIMENT, 0, 2, False)[-11:], ".data.c2.gz")    # as before the split

    def uncertain(self, query="split=1", start=30, length=20):
        r = self.client.get(f"/api/annotate/uncertain?start={start}&length={length}&continuity=2&{query}")
        self.assertEqual(r.status_code, 200, r.get_json())
        return r.get_json()["frames"]

    def save(self, fn, boxes):
        r = self.client.post(f"/api/annotate/frame/{fn}", json={"experiment": FLAT, "boxes": boxes})
        self.assertEqual(r.status_code, 200, r.get_json())

    def content(self):
        con = sqlite3.connect(ba.sidecar_path(self.basedir))
        out = {t: con.execute(f"SELECT * FROM {t} ORDER BY rowid").fetchall()
               for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()}
        con.close()
        return out

    def test_uncertain_frames(self):
        # merged in the scene's first frame, apart again at 40; the frames between can be taken as proposed
        for split in (0, 1):
            frames = self.uncertain(f"split={split}")
            self.assertEqual([fn for fn, _ in frames], [30, 40])
            for fn, why in frames:          # the reasons the frame shows when it opens
                self.assertEqual(self.frame(fn, f"continuity=2&split={split}")["uncertain"], why)
        self.assertIn("lost (merged)", " ".join(dict(map(tuple, self.uncertain()))[30]))
        self.assertEqual([fn for fn, _ in self.uncertain("split=1&after=30")], [40])
        self.assertEqual(self.uncertain("split=1&after=40"), [])
        self.assertEqual(self.uncertain("split=1&after=49"), [])
        for query in ("start=30&length=20&continuity=1", "start=30", "start=30&length=0&continuity=2"):
            self.assertEqual(self.client.get(f"/api/annotate/uncertain?{query}").status_code, 400)

    def test_uncertain_writes_nothing_and_follows_the_saves(self):
        # nothing saved in the scene yet: from the last clean frame before it
        self.assertEqual(self.frame(40)["anchor"], {"frame_number": 29, "kind": "tracking"})
        self.save(30, self.frame(30)["boxes"])
        before = self.content()
        for after in (29, 30, 40):
            self.uncertain(f"split=1&after={after}")
        self.frame(40)
        self.assertEqual(self.content(), before)
        # jumping 30 -> 40 with nothing between saved: the frame opened follows from the last saved one
        self.assertEqual(self.frame(40)["anchor"], {"frame_number": 30, "kind": "saved"})
        # flies 1 and 2 swapped there by the person: carried to the frames after, not to the skipped ones
        boxes = self.frame(40)["boxes"]
        for b in boxes:
            b["label"] = {"1": "2", "2": "1"}.get(b["label"], b["label"])
        left = self.box(self.frame(41), "1")["x0"]
        self.save(40, boxes)
        self.assertEqual(self.frame(41)["anchor"]["frame_number"], 40)
        self.assertEqual(self.box(self.frame(41), "2")["x0"], left)
        self.assertEqual(self.frame(39)["anchor"]["frame_number"], 30)
        self.assertFalse(self.frame(39)["saved"])
        # saved frames are left out, and those after them follow from them
        self.assertEqual(self.uncertain(), [])
        self.save(45, self.frame(45)["boxes"])
        for fn, why in self.uncertain():
            self.assertEqual(self.frame(fn)["uncertain"], why)

    def test_uncertain_same_as_the_frames(self):
        """Every frame of the scene, saved ones among them: as /api/annotate/frame says when it opens"""
        for fn in (33, 37, 38, 44):
            self.save(fn, self.frame(fn)["boxes"])
        for split in (0, 1):
            listed = dict(map(tuple, self.uncertain(f"split={split}")))
            for fn in range(30, 50):
                d = self.frame(fn, f"continuity=2&split={split}")
                self.assertEqual(listed.get(fn, []), [] if d["saved"] else d["uncertain"], fn)

    def test_uncertain_solver_and_no_anchor(self):
        self.save(35, self.frame(35)["boxes"])
        con = sqlite3.connect(ba.sidecar_path(self.basedir))
        con.execute("INSERT INTO proposal_frames VALUES (33, '[\"2 flies in one blob\"]'), (40, '[]')")
        con.commit()
        con.close()
        self.assertEqual(dict(map(tuple, self.uncertain()))[33], ["2 flies in one blob"])   # what the frame opens with
        self.assertNotIn(40, dict(map(tuple, self.uncertain())))


if __name__ == "__main__":
    unittest.main()
