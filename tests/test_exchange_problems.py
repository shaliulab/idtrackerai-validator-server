"""exchange_problems.py: the problems of the publisher's integration sent to the Drive exchange's annotators.
python -m unittest tests.test_exchange_problems"""
import json
import os
import shutil
import tempfile
import unittest

from idtrackerai_validator_server import exchange_problems as xp

CHECKS = {
    "label": "integrate-human-annotations", "ok": False, "number_of_animals": 12,
    "fragment_conflicts": [{"chunk": 212, "fragment": 7, "identities": [
        {"local_identity": 10, "rows": 4278, "majority": True, "first_frame": 2989200, "last_frame": 2993477},
        {"local_identity": 9, "rows": 542, "majority": False, "first_frame": 2992936, "last_frame": 2993477}]}],
    "n_fragment_conflicts": 1,
    "missing_stretches": [{"first_frame": 3478398, "last_frame": 3478398, "frames": 1, "chunk": 246, "min_flies": 11, "missing": "3"}],
    "n_missing_stretches": 1, "missing_frames": 1,
}


class ExchangeProblems(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.basedir = os.path.join(self.dir, "FlyHostel3", "12X", "2026-12-04_15-00-00")
        self.validation = os.path.join(self.basedir, "flyhostel", "validation")
        os.makedirs(self.validation)
        with open(os.path.join(self.validation, "integration_checks.json"), "w") as handle:
            json.dump(CHECKS, handle)
        with open(os.path.join(self.validation, "validator_problem_frames.csv"), "w") as handle:
            handle.write("frame_number,problem\n2993000,missing fly\n2993000,two flies\n")

    def tearDown(self):
        shutil.rmtree(self.dir)

    def lasting(self):
        return {"result": {"suspects": [{"id": "s1", "frame": 3000000, "end": 3001000}], "set": "lasting_x",
                           "min_lasts_s": 60}, "outdated": None}

    def test_build(self):
        doc = xp.build(self.basedir, self.lasting(), sent_by="owner")
        self.assertEqual(doc["experiment"], "FlyHostel3_12X_2026-12-04_15-00-00")
        self.assertEqual([i["key"] for i in doc["items"]],
                         ["conflict:212:7", "missing:3478398", "lasting:s1", "frame:2993000"])
        self.assertEqual(doc["items"][0]["frame"], 2992936)          # where its row jumps: the minority's first frame
        self.assertEqual(doc["problems"]["frames"], [{"frame_number": 2993000, "problems": ["missing fly", "two flies"]}])
        self.assertNotIn("set", doc["lasting"])                       # the review set is the publisher's own
        frames = xp.bundle_frames(doc)
        # every row's frame, with context; a long stretch only by its ends
        for fn in (2992936, 2993477, 2989200, 3478398, 3000000, 3001000, 2993000, 2992933, 3000010):
            self.assertIn(fn, frames)
        self.assertNotIn(2991000, frames)                             # middle of the 4278-frame stretch
        self.assertEqual(xp.bundle_frames(doc, lo=2992950, hi=2992960), set(range(2992950, 2992961)))
        self.assertEqual(xp.summary(doc)["kinds"], {"conflict": 1, "missing": 1, "lasting": 1, "frame": 1})

    def test_seen(self):
        self.assertIsNone(xp.for_annotator(self.basedir, "annotator"))
        doc = xp.build(self.basedir, None, sent_by="owner")
        xp.write(self.basedir, doc)
        self.assertIsNone(xp.for_annotator(self.basedir, "publisher"))
        self.assertEqual(xp.for_annotator(self.basedir, "annotator")["sent_at"], doc["sent_at"])
        with self.assertRaises(KeyError):
            xp.set_seen(self.basedir, "frame:1", True)
        xp.set_seen(self.basedir, "conflict:212:7", True, by="alice")
        self.assertEqual(xp.seen_counts(self.basedir), {"sent_at": doc["sent_at"], "items": 3, "seen": 1})
        xp.set_seen(self.basedir, "conflict:212:7", False)
        self.assertEqual(xp.read_seen(self.basedir), {})
        xp.set_seen(self.basedir, "frame:2993000", True)
        # a new list: the old marks are gone
        newer = dict(doc, sent_at=doc["sent_at"] + 10)
        xp.write(self.basedir, newer)
        self.assertEqual(xp.read_seen(self.basedir), {})

    def test_panel(self):
        """box_annotations.integration_panel: an annotator's copy shows the publisher's doc, a publisher its own files"""
        from idtrackerai_validator_server import box_annotations as boxes
        state = {"basedir": self.basedir, "experiment": "FlyHostel3/12X/2026-12-04_15-00-00", "n_animals": 1, "dbfile": None}
        own = boxes.integration_panel(state)
        self.assertIsNone(own["exchange"])
        self.assertEqual(own["checks"]["n_fragment_conflicts"], 1)
        with open(os.path.join(self.validation, "exchange.json"), "w") as handle:
            json.dump({"role": "publisher", "kind": "minimal"}, handle)
        doc = xp.build(self.basedir, self.lasting(), sent_by="owner")
        xp.write(self.basedir, doc)
        pub = boxes.integration_panel(state)
        self.assertEqual(pub["problems_sent"]["n_items"], 4)
        self.assertNotIn("problems_from", pub)
        with open(os.path.join(self.validation, "exchange.json"), "w") as handle:
            json.dump({"role": "annotator", "kind": "minimal", "publisher": "owner"}, handle)
        # the annotator's copy: its own (publisher's) csv says something else, the sent doc wins
        with open(os.path.join(self.validation, "validator_problem_frames.csv"), "w") as handle:
            handle.write("frame_number,problem\n1,other\n")
        ann = boxes.integration_panel(state)
        self.assertEqual(ann["problems"]["frames"][0]["frame_number"], 2993000)
        self.assertTrue(ann["lasting_swaps"]["from_publisher"])
        self.assertEqual(ann["problems_from"]["n_items"], 4)
        self.assertEqual(ann["problems_from"]["publisher"], "owner")

    def keep_label_check(self):
        """A Check labels result of this experiment's (empty) database, as label_check.keep_result writes it"""
        import sqlite3
        from idtrackerai_validator_server import label_check
        self.dbfile = os.path.join(self.basedir, "FlyHostel3_12X_2026-12-04_15-00-00.db")
        sqlite3.connect(self.dbfile).close()
        label_check.CACHE_DIR = os.path.join(self.dir, "label_check")
        label_check._results.clear()
        label_check._disk.clear()
        entry = {"kind": "same_place", "chunk": 212, "flies": [9, 10], "frame": 2993100, "until": 2993110, "first": 2993100,
                 "last": 2993110, "frames": 11, "effect": "few", "doubtful": False, "fragments": [], "before": 2993100,
                 "sig": "abc123"}
        fine = dict(entry, frame=2994000, first=2994000, last=2994000, until=2994000, sig="fine1")
        stamp = label_check.database_stamp(self.dbfile, 14100, 12)
        result = {"stamp": stamp, "chunks": {"212": {"digest": "x", "entries": [entry, fine]}}, "made": 1, "seconds": 1.0,
                  "saved_frames": 50, "checked": 1797400000.0}
        label_check._write_json(label_check._cache_path("FlyHostel3_12X_2026-12-04_15-00-00"), result)
        label_check.FINE_FILE = os.path.join(self.dir, "fine.json")
        label_check.write_fine("FlyHostel3_12X_2026-12-04_15-00-00", "fine1", {"by": "owner", "at": 1})
        return label_check

    def test_label_check_only(self):
        """Check labels without integration: its findings are sent (fine ones left out), with their frames ± 3"""
        lc = self.keep_label_check()
        os.remove(os.path.join(self.validation, "integration_checks.json"))
        os.remove(os.path.join(self.validation, "validator_problem_frames.csv"))
        flat = "FlyHostel3_12X_2026-12-04_15-00-00"
        self.assertEqual(lc.last_summary(flat, self.dbfile), {"checked": 1797400000.0, "n": 1, "database_changed": False})
        found = lc.last_findings(flat, self.dbfile, self.basedir)
        self.assertFalse(found["current"])                                 # no sidecar here
        self.assertEqual([e["sig"] for e in found["entries"]], ["abc123"])
        self.assertIn("flies 9 and 10 are on the same fly", found["entries"][0]["what"])
        doc = xp.build(self.basedir, None, sent_by="owner", label_check=found)
        self.assertIsNone(doc["integrated_at"])
        self.assertEqual(doc["items"], [{"key": "label:abc123", "kind": "label", "frame": 2993100}])
        self.assertEqual(doc["frames"], [[2993097, 2993113]])
        summary = xp.summary(doc)
        self.assertFalse(summary["integration"])
        self.assertEqual(summary["label_checked_at"], 1797400000.0)
        # a database written since: nothing of the old check is sent
        with open(self.dbfile, "ab") as handle:
            handle.write(b"\0" * 512)
        self.assertIsNone(lc.last_findings(flat, self.dbfile, self.basedir))
        self.assertTrue(lc.last_summary(flat, self.dbfile)["database_changed"])

    def test_label_check_and_integration(self):
        """Both: the integration's rows and the findings, each with its time; the panels show them"""
        from idtrackerai_validator_server import box_annotations as boxes
        lc = self.keep_label_check()
        flat = "FlyHostel3_12X_2026-12-04_15-00-00"
        doc = xp.build(self.basedir, None, sent_by="owner", label_check=lc.last_findings(flat, self.dbfile, self.basedir))
        self.assertEqual([i["kind"] for i in doc["items"]], ["label", "conflict", "missing", "frame"])
        self.assertIsNotNone(doc["integrated_at"])
        state = {"basedir": self.basedir, "experiment": "FlyHostel3/12X/2026-12-04_15-00-00", "n_animals": 1, "dbfile": self.dbfile}
        with open(os.path.join(self.validation, "exchange.json"), "w") as handle:
            json.dump({"role": "publisher", "kind": "minimal"}, handle)
        self.assertEqual(boxes.integration_panel(state)["label_check_last"]["n"], 1)
        xp.write(self.basedir, doc)
        with open(os.path.join(self.validation, "exchange.json"), "w") as handle:
            json.dump({"role": "annotator", "kind": "minimal", "publisher": "owner"}, handle)
        ann = boxes.integration_panel(state)
        self.assertEqual(ann["label_check_from"]["entries"][0]["flies"], [9, 10])
        self.assertTrue(ann["problems_from"]["integration"])
        xp.set_seen(self.basedir, "label:abc123", True, by="alice")
        self.assertEqual(xp.seen_counts(self.basedir)["seen"], 1)


if __name__ == "__main__":
    unittest.main()
