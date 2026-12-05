"""Review sets (review_sets.py, correction_clip.py): importing a set (and refusing a broken one), verdicts appended per
experiment and read back (latest, verdicts.csv, history, clearing, a set imported again keeps them, many at once), the
routes, and a real clip of a synthetic recording made by the child process, outdated when its rows change. Nothing is
written outside the temporary folders: python -m unittest tests.test_review_sets"""
import csv
import json
import os
import shutil
import subprocess
import tempfile
import threading
import unittest
from unittest import mock

from flask import Flask

from idtrackerai_validator_server import lab_paths, review_sets as rs
from tests.test_accept_easy import wait
from tests.test_conflict_video import CHUNKS, EXPERIMENT, FLAT, FPS, HAS_FFMPEG, HOMES, SIZE, at, make_experiment

SWAP_AT = 300


def write_rows(path, swapped):
    with open(path, "w") as handle:
        handle.write("frame_number,identity,x,y\n")
        for fn in range(CHUNKS * SIZE):
            for fly in HOMES:
                ident = {1: 2, 2: 1}.get(fly, fly) if swapped and fn >= SWAP_AT else fly
                x, y = at(fly, fn)
                handle.write(f"{fn},{ident},{x},{y}\n")


def make_set(folder, set_id="test_set", groups=True):
    os.makedirs(os.path.join(folder, "rows"))
    os.makedirs(os.path.join(folder, "docs"))
    write_rows(os.path.join(folder, "rows", "a_before.csv"), False)
    write_rows(os.path.join(folder, "rows", "a_after.csv"), True)
    write_rows(os.path.join(folder, "rows", "b_before.csv"), False)
    with open(os.path.join(folder, "docs", "PLAN.md"), "w") as handle:
        handle.write("# plan\n")
    items = [
        {"id": "a", "title": "Number a", "group": "correction", "experiment": FLAT, "frame": SWAP_AT, "summary": "flies 1 and 2",
         "facts": [["What", "flies 1 and 2 change numbers"]],
         "render": {"kind": "correction", "flies": [1, 2], "what": "flies 1 and 2 change numbers", "how_long": "to the end",
                    "correction": "exchange 1 and 2", "before": "rows/a_before.csv", "after": "rows/a_after.csv"}},
        {"id": "b", "title": "Undecided b", "group": "undecided", "experiment": FLAT, "frame": SWAP_AT, "summary": "fly 3",
         "facts": [], "render": {"kind": "undecided", "flies": [3], "what": "fly 3", "before": "rows/b_before.csv", "after": None}},
    ]
    s = {"format": "review-set", "version": 1, "id": set_id, "title": "Test set", "renderer": "swap_correction",
         "question": "Is it right?", "experiments": {FLAT: {"chunksize": SIZE, "framerate": FPS, "n_animals": 3, "files": []}},
         "items": items, "docs": ["docs/PLAN.md"]}
    if groups:
        s["groups"] = [{"id": "correction", "title": "Corrections"}, {"id": "undecided", "title": "Undecided"}]
    with open(os.path.join(folder, "set.json"), "w") as handle:
        json.dump(s, handle)
    return s


class ReviewSetsTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = self.tmp.name
        self.src = os.path.join(t, "src")
        make_set(self.src)
        for name, value in (("REVIEW_SETS", os.path.join(t, "sets")), ("REVIEW_CLIP_CACHE", os.path.join(t, "clips")),
                            ("FLYHOSTEL_BACKUP", os.path.join(t, "backup"))):
            patch = mock.patch.object(lab_paths, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.videos = os.path.join(t, "videos")
        os.makedirs(self.videos)
        env = mock.patch.dict(os.environ, {"FLYHOSTEL_VIDEOS": self.videos})
        env.start()
        self.addCleanup(env.stop)

    def tearDown(self):
        self.tmp.cleanup()

    def test_import_and_refusals(self):
        s = rs.import_set(self.src)
        self.assertEqual(s["id"], "test_set")
        self.assertEqual([x["id"] for x in rs.list_sets()], ["test_set"])
        self.assertTrue(os.path.exists(os.path.join(lab_paths.REVIEW_SETS, "test_set", "rows", "a_after.csv")))
        with self.assertRaises(FileExistsError):
            rs.import_set(self.src)
        for change, message in ((lambda s: s["items"][1].update(id="a"), "twice"),
                                (lambda s: s["items"][0].update(id="../x"), "characters"),
                                (lambda s: s["items"][0].update(group="nope"), "group"),
                                (lambda s: s["items"][0]["render"].update(after="rows/none.csv"), "missing"),
                                (lambda s: s["items"][0].update(experiment="FlyHostel1_1X_2020-01-01_00-00-00"), "experiments"),
                                (lambda s: s.update(renderer="other"), "renderer"),
                                (lambda s: s.update(items=[]), "no item")):
            with open(os.path.join(self.src, "set.json")) as handle:
                broken = json.load(handle)
            change(broken)
            with self.assertRaisesRegex(ValueError, message):
                rs.check(broken, self.src)

    def test_verdicts(self):
        rs.import_set(self.src)
        rs.record("test_set", "a", "ok", "fine", "ana")
        rs.record("test_set", "a", "not_ok", "  the wing  ", "ben", clip="a-123")
        rs.record("test_set", "b", "ok", "", "ana")
        latest = rs.latest_verdicts("test_set")
        self.assertEqual((latest["a"]["verdict"], latest["a"]["note"], latest["a"]["user"], latest["a"]["reviews"]),
                         ("not_ok", "the wing", "ben", 2))
        self.assertEqual(latest["a"]["clip"], "a-123")
        self.assertEqual(rs.counts_of(rs.read_set("test_set"), latest), {"ok": 1, "not_ok": 1, "none": 0})
        # one file per experiment, appended
        with open(os.path.join(lab_paths.REVIEW_SETS, "test_set", "verdicts", FLAT + ".jsonl")) as handle:
            self.assertEqual(len(handle.readlines()), 3)
        with open(os.path.join(lab_paths.REVIEW_SETS, "test_set", "verdicts.csv")) as handle:
            rows = {r["item"]: r for r in csv.DictReader(handle)}
        self.assertEqual((rows["a"]["verdict"], rows["a"]["note"], rows["a"]["experiment"], rows["a"]["frame"], rows["a"]["group"]),
                         ("not_ok", "the wing", FLAT, str(SWAP_AT), "correction"))
        # clearing is a line too
        rs.record("test_set", "b", None, "", "ana")
        self.assertIsNone(rs.latest_verdicts("test_set")["b"]["verdict"])
        self.assertEqual([h["verdict"] for h in rs.history("test_set", "b")], ["ok", None])
        with self.assertRaises(ValueError):
            rs.record("test_set", "a", "maybe", "", "ana")
        with self.assertRaises(ValueError):
            rs.record("test_set", "a", "ok", "x" * (rs.NOTE_MAX + 1), "ana")
        with self.assertRaises(KeyError):
            rs.record("test_set", "zz", "ok", "", "ana")
        # imported again: the verdicts stay
        rs.import_set(self.src, replace=True)
        self.assertEqual(rs.latest_verdicts("test_set")["a"]["verdict"], "not_ok")

    def test_many_at_once(self):
        rs.import_set(self.src)
        threads = [threading.Thread(target=rs.record, args=("test_set", "ab"[i % 2], "ok", f"n{i}", f"u{i}")) for i in range(40)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        lines = rs.history("test_set", None)
        self.assertEqual(len(lines), 40)
        self.assertEqual(sorted(x["note"] for x in lines), sorted(f"n{i}" for i in range(40)))

    def test_routes(self):
        rs.import_set(self.src)
        app = Flask(__name__)
        app.secret_key = "test"
        rs.register_review_sets(app)
        c = app.test_client()
        self.assertEqual(c.get("/api/review_sets").get_json()["sets"][0]["items"], 2)
        d = c.get("/api/review_sets/test_set").get_json()
        self.assertEqual([x["id"] for x in d["items"]], ["a", "b"])
        self.assertEqual([g["id"] for g in d["groups"]], ["correction", "undecided"])
        self.assertIsNone(d["items"][0]["verdict"])
        self.assertIsNone(d["items"][0]["clip"])
        r = c.post("/api/review_sets/test_set/verdict", json={"item": "a", "verdict": "ok", "note": "good"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["counts"], {"ok": 1, "not_ok": 0, "none": 1})
        self.assertEqual(r.get_json()["item"]["verdict"]["note"], "good")
        self.assertEqual(c.post("/api/review_sets/test_set/verdict", json={"item": "a", "verdict": "maybe"}).status_code, 400)
        self.assertEqual(c.post("/api/review_sets/test_set/verdict", json={"item": "zz", "verdict": "ok"}).status_code, 404)
        self.assertEqual(c.get("/api/review_sets/nope").status_code, 404)
        self.assertEqual(c.get("/api/review_sets/..%2Fx").status_code, 404)
        self.assertEqual(len(c.get("/api/review_sets/test_set/history?item=a").get_json()["lines"]), 1)
        self.assertIn(b"a,correction," + FLAT.encode(), c.get("/api/review_sets/test_set/verdicts.csv").data)
        self.assertEqual(c.get("/api/review_sets/test_set/file/docs/PLAN.md").data, b"# plan\n")
        self.assertEqual(c.get("/api/review_sets/test_set/file/docs/..%2Fset.json").status_code, 404)
        self.assertEqual(c.get("/api/review_sets/test_set/file/rows/a_before.csv").status_code, 404)
        self.assertEqual(c.get("/api/review_sets/test_set/clip/a.mp4").status_code, 404)
        self.assertEqual(c.post("/api/review_sets/test_set/clips", json={"items": []}).status_code, 400)
        self.assertEqual(c.post("/api/review_sets/test_set/clips", json={"items": ["zz"]}).status_code, 404)

    @unittest.skipUnless(HAS_FFMPEG, "no ffmpeg")
    def test_clip(self):
        make_experiment(os.path.join(self.videos, EXPERIMENT))
        rs.import_set(self.src)
        app = Flask(__name__)
        app.secret_key = "test"
        rs.register_review_sets(app)
        c = app.test_client()
        r = c.post("/api/review_sets/test_set/clips", json={"items": ["a", "b"]})
        self.assertEqual(r.status_code, 202)
        job = wait(r.get_json()["job"]["id"], timeout=240)
        self.assertEqual(job.status, "done", job.to_dict())
        # asked again: nothing to make
        self.assertIsNone(c.post("/api/review_sets/test_set/clips", json={"items": ["a"]}).get_json()["job"])
        d = c.get("/api/review_sets/test_set").get_json()
        clip = d["items"][0]["clip"]
        self.assertFalse(clip["outdated"])
        self.assertTrue(clip["has_video"])
        self.assertGreater(clip["seconds"], 4)
        mp4 = c.get("/api/review_sets/test_set/clip/a.mp4")
        self.assertEqual(mp4.status_code, 200)
        self.assertEqual(mp4.mimetype, "video/mp4")
        path = os.path.join(lab_paths.REVIEW_CLIP_CACHE, "test_set", "a.mp4")
        probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                                "-of", "csv=p=0", path], capture_output=True, text=True) if shutil.which("ffprobe") else None
        if probe is not None:
            self.assertEqual(probe.stdout.strip(), "1920,1080")
        # nothing but the clip cache and the set folder written
        self.assertEqual(sorted(os.listdir(os.path.join(lab_paths.REVIEW_CLIP_CACHE, "test_set"))), ["a.json", "a.mp4", "b.json", "b.mp4"])
        # the proposal changes: the clip is outdated
        write_rows(os.path.join(lab_paths.REVIEW_SETS, "test_set", "rows", "a_after.csv"), False)
        self.assertTrue(c.get("/api/review_sets/test_set").get_json()["items"][0]["clip"]["outdated"])


if __name__ == "__main__":
    unittest.main()
