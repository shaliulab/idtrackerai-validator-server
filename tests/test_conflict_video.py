"""The video of doubtful scenes (conflict_video.py, conflict_make.py, conflict_render.py): a real one of a synthetic recording
with a swap in the saved boxes and in the validated tables, made by the child process; nothing written beside the experiment;
outdated, stop, the cache's limit, the routes: python -m unittest tests.test_conflict_video"""
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import cv2
import numpy as np
from flask import Flask

from idtrackerai_validator_server import box_annotations as ba, conflict_render, conflict_video as cv, lab_paths, label_check
from tests.test_accept_easy import wait
from tests.test_continuity_v2 import make_db

EXPERIMENT = "FlyHostel9/3X/2026-01-01_12-00-00"
FLAT = "FlyHostel9_3X_2026-01-01_12-00-00"
SIZE, FPS, CHUNKS, SIDE = 300, 10, 2, 400
SWAP = 150                 # the labels (and the tables' identities) of flies 1 and 2 trade places here until BACK
BACK = 170
HOMES = {1: (100, 100), 2: (180, 100), 3: (300, 300)}
HAS_FFMPEG = shutil.which(lab_paths.FFMPEG or "ffmpeg") is not None


def at(fly, fn):
    x, y = HOMES[fly]
    return x + fn % SIZE // 20, y


def name(fly, fn):
    return {1: 2, 2: 1}.get(fly, fly) if SWAP <= fn < BACK else fly


def box(fly, fn, label):
    x, y = at(fly, fn)
    return {"x0": x - 15, "y0": y - 15, "x1": x + 15, "y1": y + 15, "label": str(label), "track": None}


def make_experiment(basedir):
    """A recording of 3 slow dark flies with a machine tracking that is right and validated tables with the swap"""
    os.makedirs(ba._validation_folder(basedir))
    with sqlite3.connect(os.path.join(basedir, "index.db")) as con:
        con.execute("CREATE TABLE frames (chunk INTEGER, frame_idx INTEGER, frame_number INTEGER, frame_time INTEGER)")
        for c in range(CHUNKS):
            encoder = subprocess.Popen([lab_paths.FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{SIDE}x{SIDE}",
                                        "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-qp", "10", "-pix_fmt", "yuv420p",
                                        os.path.join(basedir, f"{c:06d}.mp4")], stdin=subprocess.PIPE)
            for i in range(SIZE):
                fn = c * SIZE + i
                image = np.full((SIDE, SIDE), 200, np.uint8)
                for fly in HOMES:
                    cv2.ellipse(image, at(fly, fn), (14, 7), 20 * fly, 0, 360, 25, -1)
                encoder.stdin.write(image.tobytes())
                con.execute("INSERT INTO frames VALUES (?, ?, ?, ?)", (c, i, fn, fn * 100))
            encoder.stdin.close()
            assert encoder.wait() == 0
    with open(os.path.join(basedir, "metadata.yaml"), "w") as handle:
        handle.write(f"__store:\n  chunksize: {SIZE}\n  framerate: {FPS}\n  extension: .mp4\n  imgshape: [{SIDE}, {SIDE}]\n")
    db = os.path.join(basedir, FLAT + ".db")
    frames = range(CHUNKS * SIZE)
    make_db(db, {fn: [(*at(fly, fn), fly, fly) for fly in HOMES] for fn in frames})
    with sqlite3.connect(db) as con:
        con.execute("CREATE TABLE METADATA (field TEXT, value TEXT)")
        con.executemany("INSERT INTO METADATA VALUES (?, ?)", [("date_time", "1767268800"), ("pixels_per_cm", "120")])
        con.execute("CREATE TABLE STORE_INDEX (frame_number INTEGER, frame_time REAL)")
        con.executemany("INSERT INTO STORE_INDEX VALUES (?, ?)", [(fn, fn * 100.0) for fn in frames])
        con.execute("CREATE TABLE ROI_0_VAL AS SELECT * FROM ROI_0")
        con.execute("CREATE TABLE IDENTITY_VAL (frame_number int, in_frame_index int, local_identity int, identity int)")
        con.executemany("INSERT INTO IDENTITY_VAL VALUES (?, ?, ?, ?)", [(fn, i, name(fly, fn), name(fly, fn))
                                                                         for fn in frames for i, fly in enumerate(HOMES)])
        con.execute("CREATE TABLE CONCATENATION_VAL (chunk int, local_identity int, identity int)")
        con.executemany("INSERT INTO CONCATENATION_VAL VALUES (?, ?, ?)", [(c, k, k) for c in range(CHUNKS) for k in HOMES])
    with open(os.path.join(ba._validation_folder(basedir), "scene_qc.csv"), "w") as handle:
        handle.write("scene_start,length,pass,all_valid_ids,maintains_id,broken,gap_n_frames,between_chunks,n_failed_fragments\n"
                     "400,20,False,False,True,0,0,0,0\n")
    return db


def listing(folder):
    """What is in a folder: names, sizes, times, content of the small files"""
    out = {}
    for where, _, files in os.walk(folder):
        for f in files:
            st = os.stat(os.path.join(where, f))
            out[os.path.relpath(os.path.join(where, f), folder)] = (st.st_size, st.st_mtime_ns)
    return out


class VideoTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.basedir = os.path.join(self.tmp.name, EXPERIMENT)
        self.db = make_experiment(self.basedir) if HAS_FFMPEG else None
        self.state = {"experiment": EXPERIMENT, "basedir": self.basedir, "dbfile": self.db, "chunksize": SIZE, "n_animals": 3,
                      "contours": lambda fn: [], "size": lambda: (SIDE, SIDE), "config": None, "framerate": float(FPS)}
        self.loaded = self.state
        for folder in (cv.CACHE_DIR, label_check.CACHE_DIR, lab_paths.QC_CACHE_DIR):
            shutil.rmtree(folder, ignore_errors=True)
        if os.path.exists(label_check.FINE_FILE):
            os.remove(label_check.FINE_FILE)
        cv._running.clear()
        label_check._results.clear()
        app = Flask(__name__)
        app.secret_key = "test"
        cv.register_conflict_video(app, get_state=lambda: self.loaded)
        label_check.register_label_check(app, get_state=lambda: self.loaded)
        self.client = app.test_client()

    def tearDown(self):
        __import__('idtrackerai_validator_server.box_annotations', fromlist=['x']).wait_swaps()
        self.tmp.cleanup()

    def save(self, frames, right=False):
        ba.write_frames(self.state, [(fn, [box(fly, fn, fly if right else name(fly, fn)) for fly in HOMES]) for fn in frames], author="tester")

    def get(self):
        r = self.client.get("/api/annotate/conflict_video")
        self.assertEqual(r.status_code, 200, r.get_json())
        return r.get_json()

    def make(self, **options):
        r = self.client.post("/api/annotate/conflict_video", json={"experiment": EXPERIMENT, "scenes": 5, "zt0": 11, **options})
        self.assertEqual(r.status_code, 202, r.get_json())
        return wait(r.get_json()["job"]["id"], 300)

    @unittest.skipUnless(HAS_FFMPEG, "needs ffmpeg with libx264")
    def test_a_video(self):
        self.save(range(130, 200))
        before = listing(self.basedir)
        job = self.make()
        self.assertEqual(job.status, "done", job.error)
        self.assertEqual(listing(self.basedir), before)                   # nothing written beside the experiment
        self.assertEqual([n for n in os.listdir(cv.CACHE_DIR) if n.startswith(".")], [])
        d = self.get()
        video = d["videos"][0]
        self.assertIsNone(video["outdated"])
        worst = video["scenes"][0]
        self.assertIn(worst["frame"], range(SWAP - 1, BACK + 2))
        self.assertEqual(set(worst["flies"]), {"1", "2"})
        self.assertIn("labels", worst["kinds"])                           # the tables and the saved boxes have it: one scene
        self.assertIn("tables", worst["kinds"])
        self.assertFalse(worst["compare"])                                # and the same names: nothing to compare
        self.assertTrue(worst["start"] < worst["moment"] < worst["end"])
        self.assertAlmostEqual(worst["zt"], 1, delta=0.02)
        # the file plays, is as long as it says and answers Range requests
        url = f"/api/annotate/conflict_video/{FLAT}/{video['id']}.mp4"
        whole = self.client.get(url)
        self.assertEqual(whole.status_code, 200)
        part = self.client.get(url, headers={"Range": "bytes=100-199"})
        self.assertEqual((part.status_code, part.data), (206, whole.data[100:200]))
        self.assertIn("attachment", self.client.get(url + "?download=1").headers["Content-Disposition"])
        path = os.path.join(cv.folder(FLAT), video["id"] + ".mp4")
        capture = cv2.VideoCapture(path)
        self.assertEqual((capture.get(cv2.CAP_PROP_FRAME_WIDTH), capture.get(cv2.CAP_PROP_FRAME_HEIGHT)), (1920, 1080))
        self.assertAlmostEqual(capture.get(cv2.CAP_PROP_FRAME_COUNT) / conflict_render.FPS, video["seconds"], delta=0.2)
        capture.release()

        # what was saved afterwards makes it outdated, and the scenes it is in
        self.save([SWAP + 1], right=True)
        again = self.get()["videos"][0]
        self.assertIn("1 frame was saved", again["outdated"])
        self.assertTrue(again["scenes"][0]["changed"])
        # fine: not in the next video
        r = self.client.post("/api/annotate/label_check/fine", json={"experiment": EXPERIMENT, "sigs": worst["sigs"]})
        self.assertEqual(r.status_code, 200)
        self.assertTrue(self.get()["videos"][0]["scenes"][0]["fine"])
        # deleted
        self.assertEqual(self.client.delete(f"/api/annotate/conflict_video/{FLAT}/{video['id']}").status_code, 200)
        self.assertEqual(self.get()["videos"], [])
        self.assertEqual(self.client.get(url).status_code, 404)

    @unittest.skipUnless(HAS_FFMPEG, "needs ffmpeg with libx264")
    def test_tables_older_than_the_correction_are_compared(self):
        self.save(range(130, 200), right=True)                            # the boxes are right, the tables still have the swap
        job = self.make(scenes=1)
        self.assertEqual(job.status, "done", job.error)
        scene = self.get()["videos"][0]["scenes"][0]
        self.assertEqual(scene["kinds"], ["tables"])
        self.assertTrue(scene["compare"])
        self.assertIn("older than that correction", scene["what"])

    @unittest.skipUnless(HAS_FFMPEG, "needs ffmpeg with libx264")
    def test_a_range_with_nothing_doubtful(self):
        self.save(range(130, 200))
        job = self.make(zt_start=1 + 500 / FPS / 3600, zt_end=2)
        self.assertEqual(job.status, "failed")
        self.assertIn("nothing doubtful was found", job.error)
        self.assertEqual(self.get()["videos"], [])
        self.assertIsNone(self.get()["job"])

    @unittest.skipUnless(HAS_FFMPEG, "needs ffmpeg with libx264")
    def test_stop(self):
        """Stop ends the process and everything it started, and leaves nothing behind"""
        pid_file = os.path.join(self.tmp.name, "pids")
        fake = os.path.join(self.tmp.name, "python")
        with open(fake, "w") as handle:
            handle.write(f"#!/bin/sh\nsleep 600 &\necho $$ $! > {pid_file}\necho '{{\"item\": 0, \"progress\": 0.5}}'\nwait\n")
        os.chmod(fake, 0o755)
        with mock.patch.object(sys, "executable", fake):
            r = self.client.post("/api/annotate/conflict_video", json={"experiment": EXPERIMENT})
            self.assertEqual(r.status_code, 202)
            self.assertEqual(self.client.post("/api/annotate/conflict_video", json={}).status_code, 409)     # one at a time
            t = time.time()
            while not (self.get()["job"] or {}).get("items", [{}])[0].get("progress"):
                self.assertLess(time.time() - t, 20)
                time.sleep(0.05)
            self.assertEqual(self.client.post("/api/annotate/conflict_video/stop", json={"experiment": EXPERIMENT}).status_code, 200)
            job = wait(r.get_json()["job"]["id"])
        self.assertEqual((job.status, job.error, job.result), ("failed", "stopped", {"stopped": True}))
        with open(pid_file) as handle:
            for pid in handle.read().split():
                self.assertFalse(os.path.exists(f"/proc/{pid}") and "Z" not in open(f"/proc/{pid}/stat").read().split(")")[1][:3])
        self.assertEqual([n for n in os.listdir(cv.CACHE_DIR) if n.startswith(".work")], [])
        self.assertEqual(self.client.post("/api/annotate/conflict_video/stop", json={}).status_code, 409)

    def test_refused(self):
        post = lambda **body: self.client.post("/api/annotate/conflict_video", json=body)
        self.assertEqual(post(experiment="FlyHostel1/3X/2026-01-01_12-00-00").status_code, 409)        # another one was loaded
        self.assertEqual(post(scenes="many").status_code, 400)
        self.assertEqual(post(scenes=1000).status_code, 400)
        self.assertEqual(post(zt_start=5, zt_end=4).status_code, 400)
        self.loaded = {**self.state, "n_animals": 1}
        self.assertEqual(post().status_code, 400)
        self.loaded = None
        self.assertEqual(post().status_code, 400)
        for bad in ("../x", "..%2F..%2Fetc"):
            self.assertEqual(self.client.get(f"/api/annotate/conflict_video/{bad}/20260101.mp4").status_code, 404)

    def test_the_cache_has_a_limit(self):
        for i, flat in enumerate((FLAT, "FlyHostel8_3X_2026-01-01_12-00-00", FLAT)):
            os.makedirs(cv.folder(flat), exist_ok=True)
            for end, data in ((".mp4", b"x" * 1000), (".json", json.dumps({"id": str(i), "made": i, "scenes": []}).encode())):
                path = os.path.join(cv.folder(flat), str(i) + end)
                with open(path, "wb") as handle:
                    handle.write(data)
                os.utime(path, (1000 + i, 1000 + i))
        cv.prune(most=2500)
        self.assertEqual([v["id"] for v in cv.videos(FLAT)], ["2"])        # the oldest went, of whichever experiment
        self.assertEqual(len(cv.videos("FlyHostel8_3X_2026-01-01_12-00-00")), 1)
        cv.prune(keep=(FLAT, "2"), most=0)                                 # never the one just made
        self.assertEqual([v["id"] for v in cv.videos(FLAT)], ["2"])
        self.assertEqual(cv.videos("FlyHostel8_3X_2026-01-01_12-00-00"), [])


if __name__ == "__main__":
    unittest.main()
