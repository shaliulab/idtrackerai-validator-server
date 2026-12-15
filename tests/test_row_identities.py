"""The Annotate tab's identities of the tracked dots and limits of a box (item 155): box_annotations.fragment_row_labels
(the label integrate gives each row from the other saved frames of the chunk) and frame_outlines (YOLO squares).
python -m unittest tests.test_row_identities"""
import unittest

from idtrackerai_validator_server import box_annotations as ba


def row(x, y, fragment, lid, modified=1):
    return {"x": x, "y": y, "fragment": fragment, "local_identity": lid, "modified": modified}


class RowLabels(unittest.TestCase):
    def test_nearest_saved_frame_before_else_after(self):
        # FH3_12X_2026-12-04 2993476: two flies on one spot, fragments 13 and 7 labelled 9 / 10 in frame 2993475
        labels = {"13": [(2993475, "9"), (2993480, "3")], "7": [(2993475, "10")], "5": [(2993490, "12")]}
        rows = [row(690, 896, 13, 9), row(688, 895, 7, 10), row(616, 992, 5, 12), row(10, 10, 99, 4), row(1, 1, None, 0)]
        ba.fragment_row_labels(rows, labels, {}, 2993476)
        self.assertEqual([(r.get("label"), r.get("label_from")) for r in rows],
                         [("9", 2993475), ("10", 2993475), ("12", 2993490), (None, None), (None, None)])

    def test_own_frame_left_to_the_client(self):
        rows = [row(5, 5, 1, 2)]
        ba.fragment_row_labels(rows, {"1": [(100, "7")]}, {}, 100)
        self.assertNotIn("label", rows[0])

    def test_new_fragment_tag_splits_the_stretch(self):
        # a NEW-FRAGMENT tag at 105: labels before it do not reach the stretch after it
        rows = [row(5, 5, 1, 2)]
        ba.fragment_row_labels(rows, {"1": [(100, "7")], "1@105": [(110, "8")]}, {1: [105]}, 107)
        self.assertEqual(rows[0]["label"], "8")


class Outlines(unittest.TestCase):
    def test_yolo_rows_give_squares(self):
        rows = [row(100, 200, 1, 1, modified=1), row(300, 400, 2, 2, modified=0)]
        orig = ba._machine_rows
        ba._machine_rows = lambda dbfile, fn: rows
        try:
            out = ba.frame_outlines({"dbfile": None, "contours": lambda fn: []}, 5)
        finally:
            ba._machine_rows = orig
        self.assertEqual(out["kind"], "squares")
        self.assertEqual(out["outlines"][0], [[75, 175], [125, 175], [125, 225], [75, 225]])

    def test_blobs_simplified(self):
        circle = [[int(50 + 20 * __import__("math").cos(t / 10)), int(50 + 20 * __import__("math").sin(t / 10))] for t in range(63)]
        orig = ba._machine_rows
        ba._machine_rows = lambda dbfile, fn: [row(50, 50, 1, 1, modified=0)]
        try:
            out = ba.frame_outlines({"dbfile": None, "contours": lambda fn: [circle]}, 5)
        finally:
            ba._machine_rows = orig
        self.assertEqual(out["kind"], "blobs")
        self.assertTrue(3 <= len(out["outlines"][0]) < len(circle))


if __name__ == "__main__":
    unittest.main()
