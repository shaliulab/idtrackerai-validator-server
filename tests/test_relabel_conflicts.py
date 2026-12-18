"""relabel_chunk (Carry labels: the labels a person gives fragments written into every saved frame of the chunk) no
longer spreads an inconsistent label through its swap: the case of FlyHostel3_18X_2026-11-23 chunk 72 frames
1027050 / 1027051, where giving fly 6's fragment the label 6 put 11 on fragment 76 in one frame and 16 in the next.
python -m unittest tests.test_relabel_conflicts"""
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

from idtrackerai_validator_server import box_annotations as ba

# per frame the machine rows: fragment 71 (the fly given 6), 76 and 75 (the two flies after a merge)
ROWS = {"71": (1080, 1060), "76": (545, 339), "75": (638, 344), "80": (300, 300)}


def box(frag, label):
    x, y = ROWS[frag]
    return {"x0": x - 30, "y0": y - 20, "x1": x + 30, "y1": y + 20, "label": label}


class RelabelConflictTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.con = ba.connect_path(os.path.join(self.tmp, "validator_annotations.db"))

    def tearDown(self):
        self.con.close()
        shutil.rmtree(self.tmp)

    def save(self, frames):
        with self.con:
            for fn, boxes in frames.items():
                ba.insert_boxes(self.con, fn, boxes)
                self.con.execute("INSERT INTO frames VALUES (?, 'test', 0, ?)", (fn, len(boxes)))

    def labels(self, fn):
        return {b["label"]: next(f for f, (x, y) in ROWS.items() if b["x0"] <= x <= b["x1"] and b["y0"] <= y <= b["y1"])
                for b in ba.read_boxes(self.con, "WHERE b.frame_number = ?", (fn,))[fn]}

    def relabel(self, mapping, skip=99):
        rows = {fn: [{"x": x, "y": y, "fragment": int(f)} for f, (x, y) in ROWS.items()] for fn in range(100, 200)}
        conflicts = []
        with mock.patch.object(ba, "_fragment_rows", lambda dbfile, frames: {fn: rows[fn] for fn in frames}):
            with self.con:
                changed = ba.relabel_chunk(self.con, "unused.db", 0, 1000, mapping, skip, "test", conflicts=conflicts)
        return changed, conflicts

    def test_inconsistent_swap_not_spread(self):
        # fly 71 had 11 in one frame and 16 in the next (already wrong); fragment 76 had 6 in both
        self.save({150: [box("71", "11"), box("76", "6"), box("75", "16")],
                   151: [box("71", "16"), box("76", "6"), box("75", "11")]})
        changed, conflicts = self.relabel({"71": "6"})
        self.assertEqual(changed, [150, 151])
        self.assertEqual(self.labels(150).get("6"), "71")
        self.assertEqual(self.labels(151).get("6"), "71")
        # before: 11 on fragment 76 in 150 and 16 in 151, the label of fragment 75 in that frame on two flies
        self.assertEqual(self.labels(150).get(""), "76")
        self.assertEqual(self.labels(151).get(""), "76")
        self.assertEqual(conflicts, [{"fragment": "76", "labels": {"11": [150], "16": [151]}, "cleared": [150, 151]}])
        logged = [json.loads(b) for (b,) in self.con.execute("SELECT boxes FROM log ORDER BY rowid")]
        self.assertTrue(all(not any(x["label"] in ("11", "16") and x["x0"] < 600 for x in b) for b in logged))

    def test_one_label_from_the_swaps_kept(self):
        # the swaps give 76 one label (11); it has another one (4) elsewhere: not made worse, written as before
        self.save({150: [box("71", "11"), box("76", "6")], 160: [box("71", "3"), box("76", "4")]})
        changed, conflicts = self.relabel({"71": "6"})
        self.assertEqual(conflicts, [])
        self.assertEqual(self.labels(150), {"6": "71", "11": "76"})
        self.assertEqual(self.labels(160), {"6": "71", "4": "76"})

    def test_consistent_swap_kept(self):
        # the usual case: the two flies traded their labels everywhere
        self.save({150: [box("71", "11"), box("76", "6")], 151: [box("71", "11"), box("76", "6")],
                   152: [box("76", "11"), box("75", "2")]})
        changed, conflicts = self.relabel({"71": "6"})
        self.assertEqual(conflicts, [])
        self.assertEqual(changed, [150, 151])      # 152 holds no box of fragment 71
        self.assertEqual(self.labels(150), {"6": "71", "11": "76"})
        self.assertEqual(self.labels(151), {"6": "71", "11": "76"})
        self.assertEqual(self.labels(152), {"11": "76", "2": "75"})

    def test_mapped_fragments_swap_as_before(self):
        # both fragments in the mapping (a swap made in one frame): written as given, no conflict
        self.save({150: [box("71", "11"), box("76", "6")], 151: [box("71", "16"), box("76", "6")]})
        changed, conflicts = self.relabel({"71": "6", "76": "11"})
        self.assertEqual(conflicts, [])
        self.assertEqual(self.labels(151), {"6": "71", "11": "76"})


if __name__ == "__main__":
    unittest.main()
