"""Movies of the Ethograms tab (ethogram_movie.py, ethogram_movie_render.py): the stretch and speed asked for, video time v showing
movie time start + v x speed (checked on the pixels: every chunk's crop has its own grey level), chunks without crop drawn grey
in place, the same request reusing a fresh movie (and a running job), the cache folder's cleanup (age, size cap, leftovers; never
anything outside it, never through a link), the age set by $ETHOGRAM_MOVIE_MAX_AGE_H, and the routes (Range requests).

Synthetic fly: 10 fps, chunks of 300 frames (30 s), movie time 0 = chunk 2; crops 64x64 made with ffmpeg (needs libx264):
python -m unittest tests.test_ethogram_movie"""
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import cv2
import numpy as np
from flask import Flask

from idtrackerai_validator_server import clip_movies as C
from idtrackerai_validator_server import ethogram as E
from idtrackerai_validator_server import ethogram_movie as M
from idtrackerai_validator_server import ethogram_movie_render as R
from idtrackerai_validator_server import jobs, lab_paths

FLY = "FlyHostel9_2X_2030-01-01_17-00-00__01"
OTHER = "FlyHostel9_2X_2030-01-01_17-00-00__02"
FPS, CHUNKSIZE, FIRST, LAST = 10.0, 300, 2, 7
NO_SOURCE = 5
N_SECONDS = (LAST - FIRST + 1) * CHUNKSIZE // int(FPS)      # 180 s of ethogram
BEHAVIORS = ["inactive", "inactive+micromovement", "feed", "groom", "walk"]


def grey_of(chunk):
    return 40 + 25 * chunk           # 90 .. 215


def crop_centre(path, video_s):
    """mean grey of the crop panel (its upper middle: no text there) at video time video_s"""
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(video_s * R.FPS)))
    ok, im = cap.read()
    cap.release()
    assert ok, f"no frame at {video_s} s"
    y = R.CROP_Y + 120
    return float(im[y - 40:y + 40, R.W // 2 - 40:R.W // 2 + 40].mean())


class EthogramMovieTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.sources = tempfile.TemporaryDirectory()
        for chunk in range(FIRST, LAST + 1):
            if chunk == NO_SOURCE:
                continue
            g = grey_of(chunk)
            subprocess.run([C.ffmpeg(), "-v", "error", "-nostdin", "-y", "-f", "lavfi",
                            "-i", f"color=c=0x{g:02x}{g:02x}{g:02x}:s=64x64:r={FPS}", "-t", str(CHUNKSIZE / FPS),
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", os.path.join(cls.sources.name, f"{chunk:06d}.mp4")],
                           check=True)

    @classmethod
    def tearDownClass(cls):
        cls.sources.cleanup()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cache = os.path.join(self.tmp.name, "cache")
        codes = [(s // 20) % len(BEHAVIORS) for s in range(N_SECONDS)]       # a behaviour every 20 s
        track = {"behaviors": BEHAVIORS, "kind": "behavior", "bin": 1, "codes": codes, "scores": [80] * N_SECONDS,
                 "zt0": 3600.0, "source": "fly.feather"}
        self.patches = [
            mock.patch.object(lab_paths, "ETHOGRAM_MOVIE_CACHE", self.cache),
            mock.patch.object(lab_paths, "ETHOGRAM_MOVIE_MAX_AGE_H", "72"),
            mock.patch.object(lab_paths, "ETHOGRAM_MOVIE_GB", "5"),
            mock.patch.object(E, "_properties", lambda fly: {"framerate": FPS, "chunksize": CHUNKSIZE, "first_chunk": FIRST,
                                                             "has_movie": False}),
            mock.patch.object(E, "track", lambda fly: dict(track)),
            mock.patch.object(C, "local_identities", lambda fly: {c: 1 for c in range(FIRST, LAST + 1)}),
            mock.patch.object(C, "source_mp4", lambda fly, chunk, lid: os.path.join(self.sources.name, f"{chunk:06d}.mp4")),
        ]
        for p in self.patches:
            p.start()
        # the child renderer imports this checkout
        os.environ["PYTHONPATH"] = os.pathsep.join([os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                    os.environ.get("PYTHONPATH", "")])

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def make(self, fly, start, end, speed="auto", timeout=120):
        kind, value = M.start_movie(fly, start, end, speed)
        if kind == "movie":
            return value, True
        t0 = time.time()
        while value.status == "running" and time.time() - t0 < timeout:
            time.sleep(0.1)
        self.assertEqual(value.status, "done", value.error)
        return value.result["movie"], False

    def path(self, movie):
        return os.path.join(self.cache, movie["fly"], movie["key"] + ".mp4")

    # ── speed, plan ──

    def test_auto_speed(self):
        self.assertEqual(M.auto_speed(60), 1)
        self.assertEqual(M.auto_speed(300), 1)
        self.assertEqual(M.auto_speed(301), 2)
        self.assertEqual(M.auto_speed(3600), 16)
        self.assertEqual(M.auto_speed(6 * 3600), 128)

    def test_plan_refuses(self):
        with self.assertRaisesRegex(ValueError, "at least"):
            M.plan(FLY, 10, 11, "auto")
        with self.assertRaisesRegex(ValueError, "speed"):
            M.plan(FLY, 10, 40, 3)
        with mock.patch.object(M, "MAX_RANGE_S", 60):
            with self.assertRaisesRegex(ValueError, "at most"):
                M.plan(FLY, 0, 90, "auto")
        with mock.patch.object(C, "local_identities", lambda fly: {}):
            with self.assertRaisesRegex(ValueError, "no single-fly crop"):
                M.plan(FLY, 0, 30, "auto")
        req, key, missing = M.plan(FLY, 0, 10_000, "auto")      # end clipped to the ethogram
        self.assertEqual(req["end"], N_SECONDS)
        self.assertEqual(missing, [NO_SOURCE])

    # ── the movie ──

    def test_time_mapping_on_the_pixels(self):
        """video time v shows movie time start + v * speed: each chunk's grey where it should be, the chunk without crop grey
        with 'no video', none skipped"""
        start, end, speed = 25.0, 125.0, 4          # chunks 2 (from 25 s) .. 6 (to 125 s); chunk 5 = 90..120 s has no crop
        movie, reused = self.make(FLY, start, end, speed)
        self.assertFalse(reused)
        self.assertEqual(movie["speed"], 4)
        self.assertEqual(movie["frames"], int(np.ceil((end - start) * R.FPS / speed)))
        cap = cv2.VideoCapture(self.path(movie))
        self.assertEqual((int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))), (R.W, R.H))
        self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), movie["frames"])
        cap.release()
        for t in (26, 31, 59, 61, 80, 95, 119, 121):
            chunk = FIRST + int(t // (CHUNKSIZE / FPS))
            grey = crop_centre(self.path(movie), (t - start) / speed)
            want = 225 if chunk == NO_SOURCE else grey_of(chunk)          # the 'no video' panel is (225, 225, 225)
            self.assertLess(abs(grey - want), 6, f"t={t}: grey {grey:.0f}, chunk {chunk} wants {want}")
        self.assertEqual(movie["missing_chunks"], [NO_SOURCE])

    def test_reused_while_fresh_and_job_shared(self):
        kind, job = M.start_movie(FLY, 0, 20, 1)
        kind2, job2 = M.start_movie(FLY, 0, 20, 1)        # asked again while it is being made: the same job
        self.assertEqual((kind, kind2), ("job", "job"))
        self.assertIs(job, job2)
        first, _ = self.make(FLY, 0, 20, 1)
        again, reused = self.make(FLY, 0, 20, 1)
        self.assertTrue(reused)
        self.assertEqual(again["key"], first["key"])
        other, reused = self.make(FLY, 0, 20, 2)             # another speed: another movie
        self.assertFalse(reused)
        self.assertNotEqual(other["key"], first["key"])
        self.assertEqual([m["key"] for m in M.list_movies(FLY)], [other["key"], first["key"]])
        # too old: made again
        info_path = self.path(first)[:-4] + ".json"
        info = json.load(open(info_path))
        info["made"] -= 73 * 3600
        with open(info_path, "w") as handle:
            json.dump(info, handle)
        self.assertNotIn(first["key"], [m["key"] for m in M.list_movies(FLY)])
        kind, job = M.start_movie(FLY, 0, 20, 1)
        self.assertEqual(kind, "job")
        while job.status == "running":
            time.sleep(0.1)
        self.assertEqual(job.status, "done")

    def test_a_changed_crop_makes_a_new_movie(self):
        first, _ = self.make(FLY, 0, 10, 1)
        src = os.path.join(self.sources.name, f"{FIRST:06d}.mp4")
        st = os.stat(src)
        os.utime(src, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
        try:
            again, reused = self.make(FLY, 0, 10, 1)
            self.assertFalse(reused)
            self.assertNotEqual(again["key"], first["key"])
        finally:
            os.utime(src, ns=(st.st_atime_ns, st.st_mtime_ns))

    # ── cleanup ──

    def fake_movie(self, fly, key, age_h, size=1000, json_too=True):
        d = os.path.join(self.cache, fly)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, key + ".mp4"), "wb") as handle:
            handle.write(b"\0" * size)
        made = time.time() - age_h * 3600
        if json_too:
            with open(os.path.join(d, key + ".json"), "w") as handle:
                json.dump({"made": made, "key": key, "fly": fly}, handle)
        os.utime(os.path.join(d, key + ".mp4"), (made, made))
        return os.path.join(d, key + ".mp4")

    def test_cleanup_age_cap_and_nothing_else(self):
        outside = os.path.join(self.tmp.name, "outside")
        os.makedirs(outside)
        precious = os.path.join(outside, "aaaaaaaaaaaaaaaa.mp4")      # a name cleanup would take, outside the folder
        open(precious, "wb").write(b"keep")
        os.utime(precious, (0, 0))
        old = self.fake_movie(FLY, "0" * 16, age_h=80)
        new = self.fake_movie(FLY, "1" * 16, age_h=1)
        orphan = self.fake_movie(OTHER, "2" * 16, age_h=2, json_too=False)        # no json, older than an hour: a leftover
        d = os.path.join(self.cache, FLY)
        # never touched: other names, other folders, links (to a file or a folder outside)
        for name in ("notes.txt", "abc.mp4", "0000000000000000.mp4.bak"):
            open(os.path.join(d, name), "w").write("x")
            os.utime(os.path.join(d, name), (0, 0))
        os.makedirs(os.path.join(self.cache, "not_a_fly"))
        stray = os.path.join(self.cache, "not_a_fly", "3333333333333333.mp4")
        open(stray, "wb").write(b"x")
        os.utime(stray, (0, 0))
        os.symlink(precious, os.path.join(d, "4444444444444444.mp4"))
        os.symlink(outside, os.path.join(self.cache, "FlyHostel9_2X_2030-01-01_17-00-00__03"))
        stale = os.path.join(d, ".work-5555555555555555-abc")
        os.makedirs(stale)
        open(os.path.join(stale, "movie.mp4"), "w").write("x")
        os.utime(stale, (0, 0))

        removed = M.cleanup()["removed"]
        self.assertFalse(os.path.exists(old))
        self.assertFalse(os.path.exists(old[:-4] + ".json"))
        self.assertTrue(os.path.exists(new))
        self.assertFalse(os.path.exists(orphan))
        self.assertFalse(os.path.exists(stale))
        self.assertFalse(os.path.isdir(os.path.join(self.cache, OTHER)))           # emptied: removed
        for p in (precious, stray, os.path.join(d, "notes.txt"), os.path.join(d, "abc.mp4"),
                  os.path.join(d, "0000000000000000.mp4.bak")):
            self.assertTrue(os.path.exists(p), p)
        self.assertTrue(os.path.islink(os.path.join(d, "4444444444444444.mp4")))
        self.assertTrue(os.path.islink(os.path.join(self.cache, "FlyHostel9_2X_2030-01-01_17-00-00__03")))
        self.assertEqual(open(precious, "rb").read(), b"keep")
        for p in removed:
            self.assertTrue(os.path.realpath(p).startswith(os.path.realpath(self.cache) + os.sep), p)

        # size cap: the oldest go first until the folder fits
        for i, age in enumerate((5, 4, 3, 2)):
            self.fake_movie(FLY, f"{6 + i:x}" * 16, age_h=age, size=400_000)
        with mock.patch.object(lab_paths, "ETHOGRAM_MOVIE_GB", "0.001"):         # 1 MB
            M.cleanup()
        left = sorted(f[:16] for f in os.listdir(d) if f.endswith(".mp4") and len(f) == 20 and not os.path.islink(os.path.join(d, f)))
        self.assertEqual(left, ["1" * 16, "8" * 16, "9" * 16])
        # the age: from the setting
        with mock.patch.object(lab_paths, "ETHOGRAM_MOVIE_MAX_AGE_H", "0.5"):
            M.cleanup()
        self.assertFalse(os.path.exists(new))

    def test_cleanup_refuses_a_cache_that_is_home(self):
        with mock.patch.object(lab_paths, "ETHOGRAM_MOVIE_CACHE", os.path.expanduser("~")):
            self.assertEqual(M.cleanup()["removed"], [])

    def test_max_age_from_the_environment(self):
        code = "from idtrackerai_validator_server import lab_paths as L; print(L.ETHOGRAM_MOVIE_MAX_AGE_H, L.ETHOGRAM_MOVIE_CACHE)"
        env = {**os.environ, "ETHOGRAM_MOVIE_MAX_AGE_H": "6", "ETHOGRAM_MOVIE_CACHE": "/somewhere/movies"}
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout.split()
        self.assertEqual(out, ["6", "/somewhere/movies"])
        env.pop("ETHOGRAM_MOVIE_MAX_AGE_H")
        env.pop("ETHOGRAM_MOVIE_CACHE")
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout.split()
        self.assertEqual(out[0], "72")
        self.assertTrue(out[1].endswith(os.path.join(".cache", "idtrackerai-validator", "ethogram_movies")))

    # ── routes ──

    def test_routes(self):
        app = Flask(__name__)
        with mock.patch.object(M, "_cleaner", True):       # no hourly thread in tests
            M.register_ethogram_movie(app)
        jobs.register_jobs(app)
        client = app.test_client()
        self.assertEqual(client.get("/api/ethogram/nonsense/movies").status_code, 400)
        r = client.get(f"/api/ethogram/{FLY}/movies")
        self.assertEqual(r.json["movies"], [])
        self.assertEqual(r.json["settings"]["max_age_h"], 72)
        self.assertEqual(client.post(f"/api/ethogram/{FLY}/movies", json={"start": 0}).status_code, 400)
        self.assertEqual(client.post(f"/api/ethogram/{FLY}/movies", json={"start": 0, "end": 1}).status_code, 400)
        r = client.post(f"/api/ethogram/{FLY}/movies", json={"start": 0, "end": 12, "speed": "auto"})
        self.assertEqual(r.status_code, 202)
        job_id = r.json["id"]
        t0 = time.time()
        while time.time() - t0 < 120:
            job = client.get(f"/api/jobs/{job_id}").json
            if job["status"] != "running":
                break
            time.sleep(0.1)
        self.assertEqual(job["status"], "done", job.get("error"))
        movie = job["result"]["movie"]
        self.assertEqual((movie["start"], movie["end"], movie["speed"]), (0, 12, 1))
        r = client.post(f"/api/ethogram/{FLY}/movies", json={"start": 0, "end": 12})
        self.assertEqual((r.status_code, r.json["reused"], r.json["movie"]["key"]), (200, True, movie["key"]))
        r = client.get(movie["url"], headers={"Range": "bytes=0-99"})
        self.assertEqual((r.status_code, len(r.data)), (206, 100))
        self.assertEqual(client.get(f"/api/ethogram/{FLY}/movies").json["movies"][0]["key"], movie["key"])
        self.assertEqual(client.get(f"/api/ethogram/{FLY}/movies/../x.mp4").status_code, 404)
        self.assertEqual(client.delete(f"/api/ethogram/{FLY}/movies/{movie['key']}").json["removed"], 2)
        self.assertEqual(client.get(movie["url"]).status_code, 404)


if __name__ == "__main__":
    unittest.main()
