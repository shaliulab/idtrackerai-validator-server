"""clip_movies.local_identities: the local identity (folder of flyhostel/single_animal) of a fly per chunk, which the Ethograms tab's
Make movie and the Leg movements / Flight clips read their crops from. A single-animal (1X) experiment's CONCATENATION numbers its fly 1
(local identity 0 or 1) while the fly is __00 and its crops are in single_animal/000 (v1.21.0 said every chunk was "not tracked for this
fly"); groups keep CONCATENATION(_VAL)'s identities: python -m unittest tests.test_local_identities"""
import os
import sqlite3
import tempfile
import unittest
from unittest import mock

from idtrackerai_validator_server import clip_movies as C
from idtrackerai_validator_server import ethogram as E

SOLO = "FlyHostel9_1X_2030-01-01_17-00-00"
GROUP = "FlyHostel9_3X_2030-01-01_17-00-00"

COLUMNS = ("id INTEGER PRIMARY KEY, chunk int, in_frame_index int, in_frame_index_after int, local_identity int, "
           "local_identity_after int, is_inferred int, is_broken int, identity int")


def make_db(folder, experiment, tables):
    os.makedirs(folder, exist_ok=True)
    with sqlite3.connect(os.path.join(folder, experiment + ".db")) as c:
        for table, rows in tables.items():
            c.execute(f"CREATE TABLE {table} ({COLUMNS})")
            c.executemany(f"INSERT INTO {table} (chunk, local_identity, identity) VALUES (?, ?, ?)", rows)


class LocalIdentitiesTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.patch = mock.patch.object(E, "get_basedir", lambda experiment: os.path.join(self.tmp.name, experiment))
        self.patch.start()
        C._LOCAL.clear()

    def tearDown(self):
        self.patch.stop()
        C._LOCAL.clear()
        self.tmp.cleanup()

    def test_single_animal_is_folder_000_in_every_chunk(self):
        # as FlyHostel3_1X_2026-03-27_16-00-00: identity 1, local identity 0 in the first chunk then 1
        make_db(os.path.join(self.tmp.name, SOLO), SOLO,
                {"CONCATENATION": [(10, 0, 1)] + [(c, 1, 1) for c in range(11, 130)] + [(130, 1, 0)]})
        local = C.local_identities(SOLO + "__00")
        self.assertEqual(local, {c: 0 for c in range(10, 131)})
        crop = os.path.join(self.tmp.name, SOLO, "flyhostel", "single_animal", "000", "000124.mp4")
        self.assertEqual(C.source_mp4(SOLO + "__00", 124, local[124]), crop)

    def test_single_animal_plan_finds_the_crops(self):
        from idtrackerai_validator_server import ethogram_movie as M
        make_db(os.path.join(self.tmp.name, SOLO), SOLO, {"CONCATENATION": [(c, 1, 1) for c in range(10, 130)]})
        folder = os.path.join(self.tmp.name, SOLO, "flyhostel", "single_animal", "000")
        os.makedirs(folder)
        for c in (124, 125, 126):
            open(os.path.join(folder, f"{c:06d}.mp4"), "w").close()
        props = {"framerate": 10.0, "chunksize": 300, "first_chunk": 124, "has_movie": False}
        track = {"behaviors": ["walk"], "codes": [0] * 90, "scores": [90] * 90, "zt0": 0, "kind": "behavior", "source": "test"}
        with mock.patch.object(E, "_properties", lambda fly: props), mock.patch.object(E, "track", lambda fly: track):
            req, _, missing = M.plan(SOLO + "__00", 0, 80, 1)
        self.assertEqual(missing, [])
        self.assertEqual([s[0] for s in req["sources"]], [124, 125, 126])
        for chunk, path, why in req["sources"]:
            self.assertEqual(path, os.path.join(folder, f"{chunk:06d}.mp4"))

    def test_group_keeps_its_identities(self):
        make_db(os.path.join(self.tmp.name, GROUP), GROUP,
                {"CONCATENATION": [(10, 0, 1), (10, 1, 2), (10, 2, 3), (11, 2, 1), (11, 0, 2), (11, 1, 3)]})
        self.assertEqual(C.local_identities(GROUP + "__01"), {10: 0, 11: 2})
        self.assertEqual(C.local_identities(GROUP + "__02"), {10: 1, 11: 0})
        self.assertEqual(C.local_identities(GROUP + "__00"), {})

    def test_group_prefers_concatenation_val(self):
        make_db(os.path.join(self.tmp.name, GROUP), GROUP,
                {"CONCATENATION": [(10, 0, 1), (10, 1, 2)], "CONCATENATION_VAL": [(10, 1, 1), (10, 0, 2)]})
        self.assertEqual(C.local_identities(GROUP + "__01"), {10: 1})


if __name__ == "__main__":
    unittest.main()
