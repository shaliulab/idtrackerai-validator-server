"""ZT <-> frame of the Ethograms / Leg movements / Leg events tabs (ethogram._zt_offset, zt_to_frame, frame_to_zt): frame_time counts
from the experiment start in the folder name (flyhostel's get_frame_time_origin), as the pose's t and the leg events do, not from
METADATA date_time (created_utc) floored to the hour. The two differ when the recording was created more than an hour after the
folder's start: FlyHostel1_3X_2025-04-01_16-00-00 (created 17:00:17, first frame_time 3617 s) and
FlyHostel4_3X_2025-03-25_16-00-00 (17:00:04, 3605 s), whose leg events the viewer placed 1 h early in the movie (every
deepethogram bout of the two outside its clip). A synthetic experiment of each kind, then the two real ones (read only; skipped
when they are not there): python -m unittest tests.test_zt_origin"""
import calendar
import datetime
import os
import sqlite3
import tempfile
import unittest
from unittest import mock

import pandas as pd

from idtrackerai_validator_server import ethogram as E
from idtrackerai_validator_server import lab_paths

FPS = 150
REAL_VIDEOS = "/flyhostel_data/videos"
REAL = ["FlyHostel1_3X_2025-04-01_16-00-00", "FlyHostel4_3X_2025-03-25_16-00-00"]
QUEUE = os.path.join(lab_paths.LEG_MOVEMENTS_DIR, "model", "deg_missed_queue.csv")


def make_experiment(videos, experiment, created, first_frame_time_ms, reference_hour=12, n=600):
    """FlyHostel<N>/<X>X/<date> folder with a database holding METADATA (date_time, ethoscope_metadata) and STORE_INDEX"""
    flyhostel, group, date, time = experiment.split("_")
    folder = os.path.join(videos, flyhostel, group, f"{date}_{time}")
    os.makedirs(folder)
    with sqlite3.connect(os.path.join(folder, f"{experiment}.db")) as conn:
        conn.execute("CREATE TABLE METADATA (field TEXT, value TEXT)")
        conn.execute("CREATE TABLE STORE_INDEX (chunk INT, frame_number INT, frame_time INT)")
        meta = pd.DataFrame({"identity": [1, 2], "reference_hour": [reference_hour] * 2}).to_csv()
        conn.executemany("INSERT INTO METADATA VALUES (?, ?)", [
            ("date_time", str(float(calendar.timegm(created.timetuple())))), ("ethoscope_metadata", meta),
            ("first_time", str(int(first_frame_time_ms / 1000))), ("framerate", str(FPS))])
        conn.executemany("INSERT INTO STORE_INDEX VALUES (0, ?, ?)",
                         [(f, int(first_frame_time_ms + f * 1000 / FPS)) for f in range(n)])


class SyntheticTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = mock.patch.dict(os.environ, {"FLYHOSTEL_VIDEOS": self.tmp.name})
        self.env.start()
        E._zt_offset.cache_clear()

    def tearDown(self):
        self.env.stop()
        E._zt_offset.cache_clear()
        self.tmp.cleanup()

    def test_created_an_hour_after_the_folder_start(self):
        """folder 16:00, created 17:00:17, frame 0 at frame_time 3617.482 s: ZT of frame 0 = 16:00 + 3617.482 s - ZT0 (12:00)"""
        exp = "FlyHostel9_3X_2025-04-01_16-00-00"
        make_experiment(self.tmp.name, exp, datetime.datetime(2025, 4, 1, 17, 0, 17), 3617482)
        self.assertEqual(E._zt_offset(exp), 4 * 3600)                  # not 5 h: 17:00, date_time floored
        self.assertAlmostEqual(E.frame_to_zt(exp, 0), 4 * 3600 + 3617.482)
        self.assertEqual(E.zt_to_frame(exp, 4 * 3600 + 3617.482 + 2), 2 * FPS)
        self.assertEqual(E.zt_to_frame(exp, E.frame_to_zt(exp, 450)), 450)

    def test_created_in_the_folder_hour(self):
        """the usual case: folder 17:00, created 17:00:17 (frame_time 17 s): the offset is the folder hour's, as before"""
        exp = "FlyHostel9_2X_2025-04-01_17-00-00"
        make_experiment(self.tmp.name, exp, datetime.datetime(2025, 4, 1, 17, 0, 17), 17482, reference_hour=10)
        self.assertEqual(E._zt_offset(exp), 7 * 3600)
        self.assertAlmostEqual(E.frame_to_zt(exp, 0), 7 * 3600 + 17.482)

    def test_half_hour_into_the_folder_hour(self):
        """folder 18:00, created 18:30:09 (FlyHostel1_2X_2025-10-29: first frame_time 1809 s): unchanged"""
        exp = "FlyHostel9_2X_2025-10-29_18-00-00"
        make_experiment(self.tmp.name, exp, datetime.datetime(2025, 10, 29, 18, 30, 9), 1809609)
        self.assertEqual(E._zt_offset(exp), 6 * 3600)


@unittest.skipUnless(all(os.path.isdir(os.path.join(REAL_VIDEOS, e.split("_")[0], e.split("_")[1], "_".join(e.split("_")[2:])))
                         for e in REAL), "the two real experiments are not here")
class RealTest(unittest.TestCase):
    """The two experiments of 2025-03/04 (read only)"""

    def setUp(self):
        self.env = mock.patch.dict(os.environ, {"FLYHOSTEL_VIDEOS": REAL_VIDEOS})
        self.env.start()
        E._zt_offset.cache_clear()

    def tearDown(self):
        self.env.stop()
        E._zt_offset.cache_clear()

    def test_offset_is_the_pose_one(self):
        from flyhostel.utils.utils import load_meta_info
        from flyhostel.utils import get_basedir
        for exp in REAL:
            dbfile = os.path.join(get_basedir(exp), f"{exp}.db")
            with sqlite3.connect(f"file:{dbfile}?mode=ro", uri=True) as conn:
                first_time = float(conn.execute("SELECT value FROM METADATA WHERE field = 'first_time'").fetchone()[0])
            self.assertGreater(first_time, 3600, exp)                    # created over an hour after the folder start
            self.assertEqual(E._zt_offset(exp), load_meta_info(dbfile, 1)["t_after_ref"], exp)
            self.assertEqual(E._zt_offset(exp), 4 * 3600, exp)           # 16:00 - ZT0 12:00

    @unittest.skipUnless(os.path.exists(QUEUE), "no deg_missed_queue.csv")
    def test_deepethogram_bouts_land_in_their_clips(self):
        """every bout of the two in deg_missed_queue.csv: its pose t maps to its frame_start (± 1 frame), inside its clip"""
        from idtrackerai_validator_server import leg_validation as lv
        q = lv._read_deg_missed(QUEUE)
        q = q.loc[q["fly"].str.split("__").str[0].isin(REAL)]
        self.assertGreater(len(q), 20)
        for r in q.itertuples():
            exp = r.fly.split("__")[0]
            frame = E.zt_to_frame(exp, r.start)
            self.assertTrue(r.deg_first <= frame <= r.deg_last, (r.fly, r.start, frame, r.deg_first, r.deg_last))
            if not pd.isna(r.frame_start):
                self.assertLessEqual(abs(frame - r.frame_start), 1, (r.fly, r.start, frame, r.frame_start))


if __name__ == "__main__":
    unittest.main()
