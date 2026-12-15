"""One origin of the frames' times everywhere (zt_origin.py): the Group viewer's ZT (backend.load_experiment_metadata), the
Annotate tab's clock and ZT (box_annotations._clock / _clocks: scenes, frames, label check, swaps, conflict videos, review
sets), the lasting swaps' clock / ZT and the Ethograms' ZT now all count frame_time from the folder name's start (flyhostel's
get_frame_time_origin), not from METADATA date_time floored to the hour. They differ for recordings created an hour or more
after their folder's start (FlyHostel1_3X_2025-04-01_16-00-00, FlyHostel4_3X_2025-03-25_16-00-00 and 35 others of
/flyhostel_data/videos), where the old rule put every ZT 1 h (FlyHostel3_2X_2026-04-16: 2 h) late; for every other
experiment nothing changes. Synthetic experiments, then the real ones read only (skipped when not here;
ZT_ORIGIN_ALL=0 skips the pass over every database of index.txt): python -m unittest tests.test_zt_origin_everywhere"""
import calendar
import datetime
import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from unittest import mock

import pandas as pd

from idtrackerai_validator_server import box_annotations as B
from idtrackerai_validator_server import ethogram as E
from idtrackerai_validator_server import zt_origin as Z

FPS = 150
REAL_VIDEOS = "/flyhostel_data/videos"
REAL = ["FlyHostel1_3X_2025-04-01_16-00-00", "FlyHostel4_3X_2025-03-25_16-00-00"]


def folder_of(videos, experiment):
    flyhostel, group, date, time = experiment.split("_")[:4]
    return os.path.join(videos, flyhostel, group, f"{date}_{time}")


def make_experiment(videos, experiment, created, first_frame_time_ms, reference_hour=12, n=600, first_frame=0):
    folder = folder_of(videos, experiment)
    os.makedirs(folder)
    dbfile = os.path.join(folder, f"{experiment}.db")
    with closing(sqlite3.connect(dbfile)) as conn:
        conn.execute("CREATE TABLE METADATA (field TEXT, value TEXT)")
        conn.execute("CREATE TABLE STORE_INDEX (chunk INT, frame_number INT, frame_time INT)")
        conn.execute("CREATE TABLE ROI_0 (frame_number INT, in_frame_index INT, x REAL, y REAL, fragment INT, modified INT, area INT)")
        conn.execute("CREATE TABLE IDENTITY (frame_number INT, in_frame_index INT, local_identity INT, identity INT)")
        meta = pd.DataFrame({"identity": [1, 2], "reference_hour": [reference_hour] * 2}).to_csv()
        conn.executemany("INSERT INTO METADATA VALUES (?, ?)", [
            ("date_time", str(float(calendar.timegm(created.timetuple())))), ("ethoscope_metadata", meta),
            ("framerate", str(FPS)), ("chunksize", "45000")])
        conn.executemany("INSERT INTO STORE_INDEX VALUES (0, ?, ?)",
                         [(f, int(first_frame_time_ms + f * 1000 / FPS)) for f in range(first_frame, first_frame + n)])
        conn.commit()
    return dbfile


class FakeTable:
    """What load_experiment_metadata reads of the METADATA model: query.filter_by(field=).all()[0].value"""

    def __init__(self, dbfile):
        with closing(sqlite3.connect(dbfile)) as conn:
            self.values = dict(conn.execute("SELECT field, value FROM METADATA"))
        self.query = self

    def filter_by(self, field):
        value = self.values[field]
        return mock.Mock(all=lambda: [mock.Mock(value=value)])


def old_floor(dbfile):
    """the rule until v1.32.0"""
    with closing(sqlite3.connect(f"file:{dbfile}?mode=ro", uri=True)) as conn:
        start = int(float(conn.execute("SELECT value FROM METADATA WHERE field='date_time'").fetchone()[0]))
    return (start - start % 3600) % 86400


class SyntheticTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = mock.patch.dict(os.environ, {"FLYHOSTEL_VIDEOS": self.tmp.name})
        self.env.start()
        E._zt_offset.cache_clear()
        B._start_hours.clear()

    def tearDown(self):
        self.env.stop()
        E._zt_offset.cache_clear()
        B._start_hours.clear()
        self.tmp.cleanup()

    def moved(self):
        """folder 16:00, created 17:00:17, frame 0 at frame_time 3617.482 s (FlyHostel1_3X_2025-04-01)"""
        exp = "FlyHostel9_3X_2025-04-01_16-00-00"
        return exp, make_experiment(self.tmp.name, exp, datetime.datetime(2025, 4, 1, 17, 0, 17), 3617482)

    def usual(self):
        """folder 17:00, created 17:00:17, frame_time 17 s"""
        exp = "FlyHostel9_2X_2025-04-01_17-00-00"
        return exp, make_experiment(self.tmp.name, exp, datetime.datetime(2025, 4, 1, 17, 0, 17), 17482)

    def test_origin(self):
        _, db = self.moved()
        self.assertEqual(Z.frame_time_origin(db), datetime.datetime(2025, 4, 1, 16))
        self.assertEqual(Z.clock_origin_s(db), 16 * 3600)
        self.assertEqual(Z.zt_offset_s(db, 12), 4 * 3600)
        self.assertEqual(Z.viewer_offset_s(db, 12), 4 * 3600)
        self.assertTrue(Z.moved(db))
        _, db = self.usual()
        self.assertEqual(Z.clock_origin_s(db), old_floor(db))
        self.assertFalse(Z.moved(db))

    def test_copy_without_flyhostel_is_the_same(self):
        for _, db in (self.moved(), self.usual()):
            from flyhostel.utils.utils import get_frame_time_origin
            self.assertEqual(Z._origin_copy(os.path.dirname(db), db), get_frame_time_origin(os.path.dirname(db), dbfile=db))

    def test_renamed_folder_keeps_the_floor(self):
        """folder name far from the recording (FlyHostel4_2X_2025-12-31_00-00-00): created floored, as flyhostel"""
        exp = "FlyHostel9_2X_2025-12-31_00-00-00"
        db = make_experiment(self.tmp.name, exp, datetime.datetime(2025, 6, 28, 16, 36, 31), 2191334)
        self.assertEqual(Z.frame_time_origin(db), datetime.datetime(2025, 6, 28, 16))
        self.assertFalse(Z.moved(db))

    def test_viewer_offset_not_wrapped(self):
        """a folder starting before ZT0 keeps the Group viewer's negative offset (13:00, ZT0 14:00 → -1 h)"""
        exp = "FlyHostel9_1X_2025-04-01_13-00-00"
        db = make_experiment(self.tmp.name, exp, datetime.datetime(2025, 4, 1, 13, 0, 5), 5000, reference_hour=14)
        self.assertEqual(Z.viewer_offset_s(db, 14), -3600)
        self.assertEqual(Z.zt_offset_s(db, 14), 23 * 3600)        # the Ethograms': from the ZT0 before, as before

    def test_bundle_extrapolates_the_first_frame(self):
        """a minimal bundle's database starts at a scene frame: the recording's first frame time is extrapolated"""
        exp = "FlyHostel9_3X_2025-04-02_16-00-00"
        db = make_experiment(self.tmp.name, exp, datetime.datetime(2025, 4, 2, 17, 0, 17), 3617482,
                             first_frame=3_000_000)
        self.assertNotEqual(Z.frame_time_origin(db), datetime.datetime(2025, 4, 2, 16))     # not a bundle: as flyhostel
        Z._cache.clear()
        with open(os.path.join(os.path.dirname(db), "bundle.json"), "w") as handle:
            handle.write("{}")
        self.assertEqual(Z.frame_time_origin(db), datetime.datetime(2025, 4, 2, 16))

    def test_group_viewer_offset(self):
        from idtrackerai_validator_server.backend import load_experiment_metadata
        _, db = self.moved()
        self.assertEqual(load_experiment_metadata(FakeTable(db), db), (4 * 3600, 45000, FPS))   # was 5 h
        _, db = self.usual()
        self.assertEqual(load_experiment_metadata(FakeTable(db), db)[0], 5 * 3600)               # unchanged

    def test_annotate_clock(self):
        _, db = self.moved()
        self.assertAlmostEqual(B._clock(db, 0), 16 * 3600 + 3617.482)
        self.assertEqual(B._clocks(db, [0, 150]), {0: 16 * 3600 + 3617.482, 150: 16 * 3600 + 3618.482})
        _, db = self.usual()
        self.assertAlmostEqual(B._clock(db, 0), 17 * 3600 + 17.482)

    def test_clock_agrees_with_the_ethograms(self):
        exp, db = self.moved()
        self.assertAlmostEqual(B._clock(db, 300) - 12 * 3600, E.frame_to_zt(exp, 300))

    def test_lasting_swaps_and_review_sets(self):
        from idtrackerai_validator_server.lasting_swaps import _clock_zt
        from idtrackerai_validator_server.review_sets import zt_hours
        exp, db = self.moved()
        result = {"suspects": [{"frame": 0, "end": 150}], "doubles": []}
        _clock_zt(result, db, exp)
        s = result["suspects"][0]
        self.assertAlmostEqual(s["clock"], 16 * 3600 + 3617.482)
        self.assertEqual(s["zt"], round((16 * 3600 + 3617.482) / 3600 - 12, 3))
        self.assertEqual(zt_hours(exp, [0], self.tmp.name), {0: round((16 * 3600 + 3617.482) / 3600 - 12, 4)})

    def test_pack_sig_moves_only_for_moved(self):
        from idtrackerai_validator_server import annotate_pack as P
        for (exp, db), changes in ((self.moved(), True), (self.usual(), False)):
            state = {"dbfile": db, "basedir": os.path.dirname(db), "chunksize": 45000}
            with mock.patch.object(P.tracking_rows, "known_hash", return_value="h"):
                with_origin = P.chunk_sigs(state, [0], wait=False)
                with mock.patch.object(Z, "moved", return_value=False):
                    without = P.chunk_sigs(state, [0], wait=False)
            self.assertEqual(with_origin != without, changes, exp)


def _real_db(experiment):
    return os.path.join(folder_of(REAL_VIDEOS, experiment), f"{experiment}.db")


@unittest.skipUnless(all(os.path.exists(_real_db(e)) for e in REAL), "the two real experiments are not here")
class RealTest(unittest.TestCase):
    """FlyHostel1_3X_2025-04-01_16-00-00 and FlyHostel4_3X_2025-03-25_16-00-00 (read only)"""

    def setUp(self):
        self.env = mock.patch.dict(os.environ, {"FLYHOSTEL_VIDEOS": REAL_VIDEOS})
        self.env.start()
        E._zt_offset.cache_clear()

    def tearDown(self):
        self.env.stop()

    def test_one_hour_earlier_and_the_pose_clock(self):
        from flyhostel.utils.utils import load_meta_info
        for exp in REAL:
            db = _real_db(exp)
            self.assertEqual(Z.clock_origin_s(db), 16 * 3600, exp)
            self.assertEqual(old_floor(db) - Z.clock_origin_s(db), 3600, exp)
            self.assertTrue(Z.moved(db), exp)
            t_after_ref = load_meta_info(db, 1)["t_after_ref"]
            self.assertEqual(Z.viewer_offset_s(db, 12), t_after_ref, exp)       # Group viewer = pose t
            self.assertEqual(E._zt_offset(exp), t_after_ref, exp)               # = Ethograms, leg events
            with closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as conn:
                frame = conn.execute("SELECT MIN(frame_number) + 100000 FROM STORE_INDEX").fetchone()[0]
            self.assertAlmostEqual(B._clock(db, frame) - 12 * 3600, E.frame_to_zt(exp, frame), places=3)

    def test_group_viewer(self):
        from idtrackerai_validator_server.backend import load_experiment_metadata
        for exp in REAL:
            self.assertEqual(load_experiment_metadata(FakeTable(_real_db(exp)), _real_db(exp))[0], 4 * 3600, exp)


@unittest.skipIf(os.environ.get("ZT_ORIGIN_ALL") == "0" or not os.path.exists(os.path.join(REAL_VIDEOS, "index.txt")),
                 "no pass over index.txt")
class EveryExperimentTest(unittest.TestCase):
    """Every database of index.txt (read only, ~1 min): flyhostel's origin = the copy here; experiments whose origin is
    date_time floored keep their clock and Group viewer offset; the others are those created ≥ 1 h after their folder's
    start, whose first frame_time says so."""

    def test_all(self):
        from flyhostel.utils.utils import get_frame_time_origin
        moved = []
        with open(os.path.join(REAL_VIDEOS, "index.txt")) as handle:
            dbs = [os.path.join(REAL_VIDEOS, line.strip()[2:]) for line in handle if line.strip().endswith(".db")]
        dbs = [d for d in dbs if os.path.exists(d)]
        self.assertGreater(len(dbs), 100)
        for db in dbs:
            origin = Z.frame_time_origin(db)
            self.assertEqual(Z._origin_copy(os.path.dirname(db), db), get_frame_time_origin(os.path.dirname(db), dbfile=db), db)
            if Z.moved(db):
                created, first = Z._recording_start(db)
                self.assertLess(abs((created - datetime.timedelta(milliseconds=first) - origin).total_seconds()), 3600, db)
                self.assertGreaterEqual(old_floor(db) - Z.clock_origin_s(db), 3600, db)
                moved.append(os.path.basename(db)[:-3])
            else:
                self.assertEqual(Z.clock_origin_s(db), old_floor(db), db)
        for exp in REAL:
            self.assertIn(exp, moved)
        print(f"\n{len(dbs)} databases, {len(moved)} with another origin: {json.dumps(sorted(moved))}")


if __name__ == "__main__":
    unittest.main()
