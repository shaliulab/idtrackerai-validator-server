"""Check labels (label_check.py): boxes beside their fly. A labelled box that holds no tracked fly's centre is matched by
the integration's own rule (the outline covering most of the box), which quick_match alone did not do:
- `beside`: such a box lies on ANOTHER fly's blob, whose fragment then gets that label too. Built from the real case,
  FlyHostel3_18X_2026-11-23 chunk 216: box 17 left behind on fly 5's fragment 53 in 3048631-3048633 (the integration of
  12:56 UTC on 2026-12-19 then put 17 on fragment 53 from 3049441 to 3053749 and dropped fly 17's own track);
- `empty_box`: the box holds no fly while a tracked fly without box is next to it (a box left behind).
python -m unittest tests.test_label_check_beside"""
import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from idtrackerai_validator_server import box_annotations as ba, label_check as lc
from tests.test_continuity_v2 import make_db
from tests.test_label_check import HOMES, SIZE, box, contours as synthetic_contours, labels

FIXTURE = Path(__file__).parent / "data" / "label_check_beside" / "chunk216.json"


def write_sidecar(path, saved):
    con = ba.connect_path(path)
    with con:
        for fn, boxes in sorted(saved.items()):
            ba.insert_boxes(con, fn, [{"track": None, "fragment": None, **b} for b in boxes])
            con.execute("INSERT INTO frames VALUES (?, ?, ?, ?)", (fn, "tester", 0.0, len(boxes)))
    con.close()


class Chunk216Test(unittest.TestCase):
    """The real case, cut to the three flies concerned (tests/data/label_check_beside/chunk216.json)"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        data = json.loads(FIXTURE.read_text())
        self.chunksize = data["chunksize"]
        frames = {}
        for fn, x, y, fragment, lid in data["rows"]:
            frames.setdefault(fn, []).append((x, y, lid, fragment))
        self.db = os.path.join(self.tmp.name, "exp.db")
        make_db(self.db, frames)
        self.saved = {int(k): v for k, v in data["saved"].items()}
        self.sidecar = os.path.join(self.tmp.name, "validator_annotations.db")
        write_sidecar(self.sidecar, self.saved)
        outlines = {int(k): [np.array(c) for c in v] for k, v in data["contours"].items()}
        self.contours = lambda fn: outlines[fn]

    def tearDown(self):
        self.tmp.cleanup()

    def entries(self):
        r = lc.check(self.db, self.sidecar, self.chunksize, 18, self.contours)
        self.assertEqual(list(r["chunks"]), ["216"])
        return lc.sort_entries(r["chunks"]["216"]["entries"])

    def test_box_17_on_fragment_53(self):
        found = [e for e in self.entries() if e["kind"] == "beside"]
        self.assertEqual(len(found), 1, found)
        e = found[0]
        self.assertEqual((e["flies"], e["box"], e["frame"], e["until"], e["beside"]), ([17, 5], 17, 3048631, 3048633, [3048631, 3048633]))
        self.assertEqual(e["fragments"][0]["fragment"], 53)
        self.assertEqual([r[2] for r in e["fragments"][0]["runs"]], [5, 17])
        self.assertFalse(e["doubtful"])
        # the scene it opens (client tempScene.js: the saved frames of frame..until) is exactly those three frames
        self.assertEqual([fn for fn in sorted(self.saved) if e["frame"] <= fn <= e["until"]], [3048631, 3048632, 3048633])
        what, _ = lc.describe(e)
        self.assertIn("The box of fly 17 in frames 3,048,631–3,048,633 is beside its fly", what)
        self.assertIn("fragment f53", what)
        self.assertIsNone(lc.why_doubtful(e))
        # the exchange this left in the simulation (5 and 17 at 3048685) is the same mistake: not listed again
        self.assertFalse([x for x in self.entries() if x["kind"] == "exchange" and set(x["flies"]) == {5, 17}])

    def test_frames_3048625_to_3048633_alone(self):
        """only the saved frames 3048625-3048633 (box 17 beside its fly from 3048625, on fragment 53 from 3048631) and the
        frames where fragment 53 is saved as 5: still found"""
        keep = {fn: b for fn, b in self.saved.items() if 3048625 <= fn <= 3048633 or 3048606 <= fn <= 3048612 or fn >= 3048685}
        os.remove(self.sidecar)
        write_sidecar(self.sidecar, keep)
        e = [e for e in self.entries() if e["kind"] == "beside"]
        self.assertEqual([(x["frame"], x["until"], x["flies"]) for x in e], [(3048631, 3048633, [17, 5])])

    def test_not_found_by_quick_match_alone(self):
        """what Check labels said before (v1.41.0): nothing in chunk 216"""
        with mock.patch.object(lc.ChunkCheck, "match", lambda self, fn: self.quick(fn)), \
                mock.patch.object(lc.ChunkCheck, "empty_boxes", lambda self, tracked, others: []):
            self.assertEqual(self.entries(), [])


class SyntheticTest(unittest.TestCase):
    """test_label_check's three flies (1 px per 20 frames, idtrackerai right, fragments end at 300 and 600)"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        frames = {}
        for k in range(SIZE):
            piece = sum(k >= b for b in (300, 600))
            frames[k] = [(x + k // 20, y, fly, 10 * piece + fly) for fly, (x, y) in HOMES.items()]
        self.db = os.path.join(self.tmp.name, "exp.db")
        make_db(self.db, frames)
        self.sidecar = os.path.join(self.tmp.name, "validator_annotations.db")

    def tearDown(self):
        self.tmp.cleanup()

    def entries(self, saved, outlines=synthetic_contours):
        if os.path.exists(self.sidecar):
            os.remove(self.sidecar)
        write_sidecar(self.sidecar, saved)
        r = lc.check(self.db, self.sidecar, SIZE, 3, outlines)
        return [e for c in r["chunks"].values() for e in c["entries"]]

    def shifted(self, fly, label, fn, dx, dy=0):
        b = box(fly, label, fn)
        return {**b, "x0": b["x0"] + dx, "x1": b["x1"] + dx, "y0": b["y0"] + dy, "y1": b["y1"] + dy}

    def test_box_left_behind(self):
        """fly 1's box 60 px to its left in 320-324: no fly in it, fly 1 without box next to it"""
        saved = {fn: labels(fn, (1, 2, 3)) for fn in range(310, 320)}
        saved.update({fn: [self.shifted(1, 1, fn, -60), box(2, 2, fn), box(3, 3, fn)] for fn in range(320, 325)})
        e = [e for e in self.entries(saved) if e["kind"] == "empty_box"]
        self.assertEqual([(x["flies"], x["frame"], x["until"], x["effect"]) for x in e], [([1], 320, 324, "few")])
        self.assertIn("The box of fly 1 holds no tracked fly in frames 320–324", lc.describe(e[0])[0])

    def test_box_beside_on_another_fly(self):
        """box 1 moved onto fly 2's blob (its centre still outside the box) in 330-332, fly 2 saved as 2 around it"""
        saved = {fn: labels(fn, (1, 2, 3)) for fn in range(310, 330)}
        saved.update({fn: [self.shifted(2, 1, fn, -28), box(3, 3, fn)] for fn in range(330, 333)})
        e = [e for e in self.entries(saved) if e["kind"] in ("beside", "double", "exchange")]
        self.assertEqual([(x["kind"], x["flies"], x["frame"], x["until"]) for x in e], [("beside", [1, 2], 330, 332)])

    def test_box_drawn_where_nothing_was_detected(self):
        """a box where idtrackerai saw no fly, every tracked fly boxed or far: not flagged"""
        saved = {fn: labels(fn, (1, 2, None)) + [dict(box(3, 3, fn), x0=880, x1=930, y0=880, y1=930)] for fn in range(310, 320)}
        self.assertEqual([e for e in self.entries(saved) if e["kind"] in ("empty_box", "beside")], [])

    def test_loose_box_on_its_own_fly(self):
        """box 1 drawn off-centre, its fly's centre just outside it but its outline covering most of it: the integration
        matches it to fly 1, so nothing is wrong"""
        saved = {fn: [self.shifted(1, 1, fn, 26), box(2, 2, fn), box(3, 3, fn)] for fn in range(310, 320)}
        saved[305] = labels(305, (1, 2, 3))
        self.assertEqual(self.entries(saved), [])

    def test_without_the_image_nothing_is_guessed(self):
        """no outlines: a box beside its fly is not matched (no beside), the box left behind is still said"""
        saved = {fn: labels(fn, (1, 2, 3)) for fn in range(310, 330)}
        saved.update({fn: [self.shifted(2, 1, fn, -28), box(3, 3, fn)] for fn in range(330, 333)})
        kinds = {e["kind"] for e in self.entries(saved, outlines=lambda fn: [])}
        self.assertNotIn("beside", kinds)


if __name__ == "__main__":
    unittest.main()
