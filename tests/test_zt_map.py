"""Movie time <-> ZT of the Ethograms tab (/api/ethogram/<fly>/track `zt_map`, client ztClock.js).

The Ethograms tab placed leg events at `event ZT - zt0` movie seconds. Movie time counts frames at the nominal framerate,
ZT the frames' own times, and recordings run slower than nominal: FlyHostel3_12X_2026-11-10_17-00-00 records 46.874 fps
for 47, so fly __01's event 12 (ZT 47437.35, frame 1257045, movie 4245.64 s) was drawn at 4256.99 s, ~11 s / 534 frames
late (around frame 1257579), and nothing showed at frame 1257036 where the owner saw it happen.

python -m unittest tests.test_zt_map  (LEG_REAL=0 skips the checks on the real experiment)
"""
import json
import os
import shutil
import sqlite3
import subprocess
import tempfile
import unittest
from unittest import mock

import numpy as np

from idtrackerai_validator_server import ethogram

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLIENT = os.path.join(ROOT, "idtrackerai-validator-client", "src", "ztClock.js")
EXPERIMENT = "FlyHostel9_2X_2026-01-01_17-00-00"
REAL_FLY = "FlyHostel3_12X_2026-11-10_17-00-00__01"


def _make_db(folder, framerate=47.0, real_fps=46.874, n_frames=200000, first=0, gaps=()):
    """A database whose frames are `real_fps` apart (+ the gaps: (frame, ms)), date_time 17:00, reference hour 11."""
    path = os.path.join(folder, f"{EXPERIMENT}.db")
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE METADATA (field TEXT, value TEXT)")
    conn.execute("CREATE TABLE STORE_INDEX (chunk int, frame_number int, frame_time int, half_second int)")
    conn.execute("CREATE INDEX idx_fn ON STORE_INDEX (frame_number)")
    date_time = 1767286800   # 2026-01-01 17:00 UTC
    conn.execute("INSERT INTO METADATA VALUES ('date_time', ?)", (str(date_time),))
    conn.execute("INSERT INTO METADATA VALUES ('ethoscope_metadata', ?)", (",reference_hour\n0,11\n",))
    frames = np.arange(first, first + n_frames)
    times = (frames - first) * 1000.0 / real_fps + 5000
    for frame, ms in gaps:
        times[frames >= frame] += ms
    conn.executemany("INSERT INTO STORE_INDEX VALUES (0, ?, ?, 0)",
                     [(int(f), int(round(t))) for f, t in zip(frames, times)])
    conn.commit()
    conn.close()
    return frames, times


def _interp_movie(zt_map, zt):
    m = np.array(zt_map, dtype=float)
    return float(np.interp(zt, m[:, 1], m[:, 0]))


class MovieZtMap(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.folder = os.path.join(self.tmp, "2026-01-01_17-00-00")    # frame_time counts from the folder name's start
        os.makedirs(self.folder)
        ethogram._zt_offset.cache_clear()
        self.patch = mock.patch.object(ethogram, "get_basedir", lambda experiment: self.folder)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        ethogram._zt_offset.cache_clear()
        shutil.rmtree(self.tmp)

    def test_slower_recording(self):
        props = {"first_chunk": 2, "chunksize": 14100, "framerate": 47.0}
        frames, times = _make_db(self.folder, first=0, n_frames=28200 + 47 * 4300, gaps=[(150000, 132)])
        n = 4290
        zt_map = ethogram.movie_zt_map(EXPERIMENT, props, n)
        self.assertEqual(zt_map[0][0], 0)
        self.assertEqual(zt_map[-1][0], n)
        self.assertTrue(all(b[0] - a[0] <= ethogram.ZT_MAP_STEP for a, b in zip(zt_map, zt_map[1:])))
        offset = ethogram._zt_offset(EXPERIMENT)
        zt0 = ethogram.frame_to_zt(EXPERIMENT, 28200)
        self.assertAlmostEqual(zt_map[0][1], zt0, places=3)
        # every frame: the map's movie time = the frame's (movie = frames at the nominal rate), within a frame
        worst_map, worst_zt0 = 0, 0
        for frame in range(28200, 28200 + 47 * n, 997):
            zt = times[frame] / 1000 + offset
            movie = (frame - 28200) / 47.0
            worst_map = max(worst_map, abs(_interp_movie(zt_map, zt) - movie))
            worst_zt0 = max(worst_zt0, abs((zt - zt0) - movie))
        self.assertLess(worst_map, 1 / 47.0)
        self.assertGreater(worst_zt0, 10)      # what the tab did: > 10 s off at the end

    def test_missing_start(self):
        _make_db(self.folder, first=50000, n_frames=1000)
        props = {"first_chunk": 0, "chunksize": 14100, "framerate": 47.0}
        self.assertIsNone(ethogram.movie_zt_map(EXPERIMENT, props, 100))

    def test_client_clock(self):
        """ztClock.js interpolates the same map both ways and falls back to zt0 + t without it."""
        node = shutil.which("node") or os.path.expanduser("~/opt/node-v18.16.0-linux-x64/bin/node")
        if not os.path.exists(CLIENT) or not os.path.exists(node):
            self.skipTest("client or node missing")
        props = {"first_chunk": 2, "chunksize": 14100, "framerate": 47.0}
        frames, times = _make_db(self.folder, first=0, n_frames=28200 + 47 * 4300)
        zt_map = ethogram.movie_zt_map(EXPERIMENT, props, 4290)
        zt0 = zt_map[0][1]
        script = (
            f"import {{ makeZtClock }} from {json.dumps('file://' + CLIENT)};\n"
            f"const map = {json.dumps(zt_map)};\n"
            f"const c = makeZtClock({{ zt0: {zt0}, zt_map: map }});\n"
            f"const old = makeZtClock({{ zt0: {zt0} }});\n"
            "const zt = map[300][1] + 3.3;\n"
            "console.log(JSON.stringify({ movie: c.toMovie(zt), back: c.toZt(c.toMovie(zt)), old: old.toMovie(zt),"
            " none: makeZtClock({ zt0: null }), beyond: c.toZt(5000) }));\n"
        )
        path = os.path.join(self.folder, "check.mjs")
        with open(path, "w") as handle:
            handle.write(script)
        out = json.loads(subprocess.run([node, path], capture_output=True, text=True, check=True, timeout=60).stdout)
        zt = zt_map[300][1] + 3.3
        self.assertAlmostEqual(out["movie"], _interp_movie(zt_map, zt), places=6)
        self.assertAlmostEqual(out["back"], zt, places=6)
        self.assertAlmostEqual(out["old"], zt - zt0, places=6)
        self.assertIsNone(out["none"])
        self.assertGreater(out["beyond"], zt_map[-1][1])     # past the map: extrapolated


@unittest.skipIf(os.environ.get("LEG_REAL") == "0", "LEG_REAL=0")
class RealExperiment(unittest.TestCase):
    """The case reported: fly __01 of FlyHostel3_12X_2026-11-10, events 12 and 13 (read only)."""

    def setUp(self):
        os.environ.setdefault("FLYHOSTEL_VIDEOS", "/flyhostel_data/videos")
        try:
            self.track = ethogram.track(REAL_FLY)
        except Exception as error:
            self.skipTest(f"real experiment not readable here: {error}")

    def test_events_on_their_frames(self):
        zt_map = self.track["zt_map"]
        self.assertIsNotNone(zt_map)
        for zt, frame in ((47437.35, 1257045), (47446.522, 1257475)):     # events 12, 13 (gui_predictions.csv)
            located = ethogram.locate(REAL_FLY, zt=zt)
            self.assertEqual(located["frame_number"], frame)
            movie = _interp_movie(zt_map, zt)
            self.assertAlmostEqual(movie, located["movie_time"], delta=1 / 47)
            self.assertGreater(zt - self.track["zt0"] - movie, 11)          # where the tab drew it before
        # the owner's frame 1257036 is 9 frames before event 12's start
        self.assertAlmostEqual(_interp_movie(zt_map, 47437.35) - ethogram.locate(REAL_FLY, frame_number=1257036)["movie_time"],
                               9 / 47, delta=0.01)


if __name__ == "__main__":
    unittest.main()
