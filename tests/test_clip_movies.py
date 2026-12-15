"""Clips of the Leg movements / Flight tabs (clip_movies.py): whether an event's chunks are in the fly's movie (ready / missing /
no_video, has_video), encoding a missing chunk on demand into a partial movie (or a new one), atomic writes, full movies never
written, failures and missing sources skipped with a reason, padding chunks never a reason to skip, one job per chunk, the newest
request first, and the route. On a synthetic fly: 10 fps, chunks of 300 frames (30 s, 3 segments of 10 s), ZT s = frame / 10,
sources made with ffmpeg's testsrc (needs ffmpeg with libx264): python -m unittest tests.test_clip_movies"""
import json
import os
import subprocess
import tempfile
import threading
import time
import unittest
from unittest import mock

from flask import Flask

from idtrackerai_validator_server import clip_movies as C
from idtrackerai_validator_server import ethogram as E

FLY = "FlyHostel9_2X_2030-01-01_17-00-00__01"
FULL = "FlyHostel9_2X_2030-01-01_17-00-00__02"
FPS, CHUNKSIZE, FIRST, LAST = 10.0, 300, 2, 7
NO_SOURCE = 6      # tracked, but its single_animal mp4 is missing
BROKEN = 5         # its mp4 is not a video: ffmpeg fails


def zt_of_chunk(chunk, offset=10.0):
    return chunk * CHUNKSIZE / FPS + offset


class ClipMoviesTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.sources = tempfile.TemporaryDirectory()
        for chunk in range(FIRST, LAST + 1):
            path = os.path.join(cls.sources.name, f"{chunk:06d}.mp4")
            if chunk == NO_SOURCE:
                continue
            if chunk == BROKEN:
                open(path, "w").write("not a video")
                continue
            subprocess.run([C.ffmpeg(), "-v", "error", "-nostdin", "-y", "-f", "lavfi", "-i", f"testsrc=s=64x48:r={FPS}",
                            "-t", str(CHUNKSIZE / FPS), "-c:v", "libx264", "-pix_fmt", "yuv420p", path], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.sources.cleanup()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.encoder = C.Encoder(workers=2)
        last_frame = (LAST + 1) * CHUNKSIZE - 1

        def zt_to_frame(experiment, zt):
            frame = int(round(float(zt) * FPS))
            if frame > last_frame:
                raise ValueError("after the end")
            return frame

        def properties(fly):
            return {"framerate": FPS, "chunksize": CHUNKSIZE, "first_chunk": FIRST,
                    "has_movie": os.path.exists(os.path.join(self.tmp.name, fly, "movie", "movie.m3u8"))}

        self.patches = [
            mock.patch.object(E, "_fly_dir", lambda fly: os.path.join(self.tmp.name, fly)),
            mock.patch.object(E, "zt_to_frame", zt_to_frame),
            mock.patch.object(E, "_properties", properties),
            mock.patch.object(C, "local_identities", lambda fly: {c: 1 for c in range(FIRST, LAST + 1)}),
            mock.patch.object(C, "source_mp4", lambda fly, chunk, lid: os.path.join(self.sources.name, f"{chunk:06d}.mp4")),
            mock.patch.object(C, "ENCODER", self.encoder),
        ]
        for p in self.patches:
            p.start()
        E._playlist.cache_clear()
        # a full movie (no PARTIAL) of FULL: chunks 2..7
        d = os.path.join(self.tmp.name, FULL, "movie")
        os.makedirs(d)
        lines = ["#EXTM3U"] + [f"#EXTINF:10.0,\nseg{i}.ts" for i in range(3 * (LAST - FIRST + 1))] + ["#EXT-X-ENDLIST"]
        open(os.path.join(d, "movie.m3u8"), "w").write("\n".join(lines) + "\n")

    def tearDown(self):
        for p in self.patches:
            p.stop()
        E._playlist.cache_clear()
        self.tmp.cleanup()

    def movie(self, fly=FLY):
        return os.path.join(self.tmp.name, fly, "movie")

    def wait(self, fly, start, end, timeout=60, **kw):
        t0 = time.time()
        while time.time() - t0 < timeout:
            s = C.event_status(fly, start, end, **kw)
            if s["state"] in ("ready", "no_video"):
                return s
            time.sleep(0.1)
        self.fail(f"still {s['state']} after {timeout} s")

    def blank_slots(self):
        """per chunk of the movie: True when it plays the blank segment"""
        out = {}
        for path, start, _ in E._playlist(FLY):
            chunk = FIRST + int(start // (CHUNKSIZE / FPS))
            out[chunk] = out.get(chunk, True) and path.endswith("blank.ts")
        return out

    def chunk_starts(self):
        """movie time of the first segment of every chunk (a chunk's segments need not be 10 s: keyframes every 150 frames)"""
        chunk_s = CHUNKSIZE / FPS
        return sorted({round(start, 6) for _, start, _ in E._playlist(FLY) if abs(start / chunk_s - round(start / chunk_s)) < 1e-6})

    # ── tests ──

    def test_full_movie_is_ready_and_never_written(self):
        before = open(os.path.join(self.movie(FULL), "movie.m3u8")).read()
        self.assertEqual(C.event_status(FULL, zt_of_chunk(3), zt_of_chunk(3) + 1, encode=True)["state"], "ready")
        late = C.event_status(FULL, zt_of_chunk(1), zt_of_chunk(1) + 1)     # before the movie's first chunk
        self.assertEqual(late["state"], "no_video")
        self.assertEqual(C.encode_chunk(FULL, 3), "kept")
        self.assertEqual(open(os.path.join(self.movie(FULL), "movie.m3u8")).read(), before)
        self.assertEqual(sorted(os.listdir(self.movie(FULL))), ["movie.m3u8"])
        self.assertEqual(self.encoder.state, {})

    def test_no_movie_then_encode_on_demand(self):
        start, end = zt_of_chunk(3), zt_of_chunk(3) + 0.5
        s = C.event_status(FLY, start, end)
        self.assertEqual((s["state"], s["chunks"]), ("missing", [3]))
        t0 = time.time()
        s = C.event_status(FLY, start, end, encode=True)
        self.assertIn(s["state"], ("queued", "encoding"))
        s = self.wait(FLY, start, end)
        print(f"\n  one 30 s chunk at 64x48 encoded in {time.time() - t0:.2f} s")
        self.assertEqual(s["state"], "ready")
        self.assertTrue(s["version"])
        d = self.movie()
        self.assertTrue(os.path.exists(os.path.join(d, "blank.ts")))
        self.assertEqual(json.load(open(os.path.join(d, "PARTIAL")))["chunks"], [3])
        # the movie spans first to last chunk, chunk 3 plays real video, the others blank
        self.assertAlmostEqual(E._movie_duration(FLY), (LAST - FIRST + 1) * CHUNKSIZE / FPS)
        self.assertEqual(self.blank_slots(), {c: c != 3 for c in range(FIRST, LAST + 1)})
        self.assertEqual(C.encoded_chunks(FLY), {3})
        # nothing temporary left behind
        self.assertEqual([f for f in os.listdir(d) if f.startswith(".") or "encoding" in f], [])

    def test_second_chunk_slots_in_and_keeps_the_first(self):
        C.encode_chunk(FLY, 3)
        first = self.chunk_starts()
        version = C.event_status(FLY, zt_of_chunk(3), zt_of_chunk(3) + 1)["version"]
        s = self.wait(FLY, zt_of_chunk(4), zt_of_chunk(4) + 1, encode=True)
        self.assertEqual(s["state"], "ready")
        self.assertNotEqual(s["version"], version)
        self.assertEqual(self.blank_slots(), {c: c not in (3, 4) for c in range(FIRST, LAST + 1)})
        self.assertEqual(self.chunk_starts(), first)    # every chunk starts where it did: movie times unchanged
        self.assertEqual(first, [i * CHUNKSIZE / FPS for i in range(LAST - FIRST + 1)])
        self.assertEqual(json.load(open(os.path.join(self.movie(), "PARTIAL")))["chunks"], [3, 4])

    def test_no_source_is_no_video_with_reason(self):
        s = C.event_status(FLY, zt_of_chunk(NO_SOURCE), zt_of_chunk(NO_SOURCE) + 1, encode=True)
        self.assertEqual(s["state"], "no_video")
        self.assertIn("no single_animal video", s["reason"])
        self.assertEqual(self.encoder.state, {})

    def test_failed_encoding_is_no_video(self):
        s = self.wait(FLY, zt_of_chunk(BROKEN), zt_of_chunk(BROKEN) + 1, encode=True)
        self.assertEqual(s["state"], "no_video")
        self.assertIn("encoding failed", s["reason"])
        self.assertFalse(os.path.exists(os.path.join(self.movie(), f"{BROKEN:06d}.m3u8")))
        # asked again: not queued again
        self.assertEqual(C.event_status(FLY, zt_of_chunk(BROKEN), zt_of_chunk(BROKEN) + 1, encode=True)["state"], "no_video")

    def test_padding_chunk_without_source_does_not_skip(self):
        # an event at the start of chunk 7, its padding reaching back into chunk 6 (no source)
        start = zt_of_chunk(LAST, offset=1.0)
        s = self.wait(FLY, start, start + 1, pad=5, encode=True)
        self.assertEqual(s["state"], "ready")
        self.assertEqual(s["chunks"], [LAST])

    def test_after_the_recording_is_no_video(self):
        s = C.event_status(FLY, zt_of_chunk(LAST + 5), zt_of_chunk(LAST + 5) + 1, encode=True)
        self.assertEqual(s["state"], "no_video")

    def test_one_job_per_chunk_newest_request_first(self):
        calls = []
        gate = threading.Event()

        def fake(fly, chunk, lock=None):
            calls.append(chunk)
            gate.wait(5)
            return "ok"

        enc = C.Encoder(workers=1)
        with mock.patch.object(C, "encode_chunk", fake):
            enc.submit((FLY, 2), 1, 0)          # starts running at once
            time.sleep(0.2)
            enc.submit((FLY, 3), 1, 1)
            enc.submit((FLY, 3), 1, 1)          # duplicate
            enc.submit((FLY, 2), 1, 0)          # running: not again
            enc.submit((FLY, 4), 2, 0)          # a newer request: before 3
            gate.set()
            t0 = time.time()
            while (enc.state or len(calls) < 3) and time.time() - t0 < 5:
                time.sleep(0.05)
        self.assertEqual(calls, [2, 4, 3])

    def test_frames_place_the_event(self):
        """frame_start / frame_end (the deepethogram bouts') are used instead of mapping start / end: here a ZT a chunk off"""
        frames = (3 * CHUNKSIZE + 10, 3 * CHUNKSIZE + 20)
        s = C.event_status(FULL, zt_of_chunk(1), zt_of_chunk(1) + 1, frames=frames)
        self.assertEqual((s["state"], s["chunks"]), ("ready", [3]))
        app = Flask(__name__)
        C.register_clip_movies(app)
        r = app.test_client().post("/api/clips/status", json={"events": [
            {"fly": FULL, "start": zt_of_chunk(1), "end": zt_of_chunk(1) + 1, "frame_start": frames[0], "frame_end": frames[1]},
            {"fly": FULL, "start": zt_of_chunk(1), "end": zt_of_chunk(1) + 1, "frame_start": None, "frame_end": None}],
            "pad": 0, "encode": False})
        self.assertEqual([(e["state"], e["chunks"]) for e in r.get_json()["events"]], [("ready", [3]), ("no_video", [1])])

    def test_route(self):
        app = Flask(__name__)
        C.register_clip_movies(app)
        client = app.test_client()
        events = [{"fly": FLY, "start": zt_of_chunk(NO_SOURCE), "end": zt_of_chunk(NO_SOURCE) + 1},
                  {"fly": FULL, "start": zt_of_chunk(3), "end": zt_of_chunk(3) + 1},
                  {"fly": "not a fly", "start": 0, "end": 1}]
        r = client.post("/api/clips/status", json={"events": events, "pad": 2, "encode": False})
        self.assertEqual(r.status_code, 200)
        states = [e["state"] for e in r.get_json()["events"]]
        self.assertEqual(states, ["no_video", "ready", "no_video"])
        r = client.post("/api/clips/status", json={"events": events * 10})
        self.assertEqual(r.status_code, 400)


if __name__ == "__main__":
    unittest.main()
