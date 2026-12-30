"""Boxes left behind by their flies (stale_boxes.py): found, repaired from two checked frames, undone. Synthetic experiment
in a temporary folder: python -m unittest tests.test_stale_boxes"""
import os
import sqlite3
import tempfile
import unittest
from unittest import mock

from flask import Flask

from idtrackerai_validator_server import box_annotations as ba
from idtrackerai_validator_server import stale_boxes as sb
from tests.test_continuity_v2 import make_db

EXPERIMENT = "FlyHostel9/3X/2026-01-01_12-00-00"
FLAT = "FlyHostel9_3X_2026-01-01_12-00-00"
FIRST, LAST = 40, 120


def box(x, y, label, half=30, **more):
    return {"x0": float(x - half), "y0": float(y - half), "x1": float(x + half), "y1": float(y + half), "label": label, **more}


def where(fn):
    """The flies: 1 (fragment 3) and 3 (fragment 7) at rest, 2 (fragment 5) walks off from frame 50 on"""
    return {1: (200, 200), 2: (500, 500 + 6 * max(0, fn - 50)), 3: (1500, 300)}


def rows(fn, lids=(1, 2, 3)):
    p = where(fn)
    return [(*p[1], lids[0], 3), (*p[2], lids[1], 5), (*p[3], lids[2], 7)]


class Base(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.basedir = os.path.join(self.tmp.name, EXPERIMENT)
        os.makedirs(os.path.join(self.basedir, "flyhostel", "validation"))
        self.db = os.path.join(self.basedir, FLAT + ".db")
        make_db(self.db, self.tracking())
        self.state = {"experiment": EXPERIMENT, "basedir": self.basedir, "dbfile": self.db, "chunksize": 1000,
                      "n_animals": 3, "contours": lambda fn: [], "size": lambda: (2100, 2100)}
        ba._chunk_labels.clear()
        sb._found.clear()
        app = Flask(__name__)
        app.secret_key = "test"
        ba.register_box_annotations(app, get_state=lambda: self.state)
        sb.register_stale_boxes(app, get_state=lambda: self.state)
        self.client = app.test_client()
        with self.client.session_transaction() as sess:
            sess["user"] = "tester"

    def tearDown(self):
        ba.wait_swaps()
        self.tmp.cleanup()

    def tracking(self):
        return {fn: rows(fn) for fn in range(FIRST, LAST + 1)}

    def save(self, frames):
        """{frame: boxes} saved as the app does"""
        items = [{"frame_number": fn, "boxes": b} for fn, b in frames.items()]
        r = self.client.post("/api/annotate/frames", json={"experiment": FLAT, "frames": items})
        self.assertEqual((r.status_code, r.get_json()["errors"]), (200, {}), r.get_json())

    def copied(self, first=50, last=100, blank=True, start=45):
        """Good frames up to `first`, then its boxes copied into the frames up to `last` (blank: with the unlabelled box
        the frame had on the fly that walked off)"""
        def boxes(fn, at):
            p, q = where(at), where(fn)
            out = [box(*p[1], "1"), box(*p[2], "2"), box(*p[3], "3")]
            if blank and q[2] != p[2]:
                out.append(box(*q[2], "", half=25))
            return out
        self.save({fn: boxes(fn, min(fn, first)) for fn in range(start, last + 1)})

    def saved(self):
        con = sqlite3.connect(ba.sidecar_path(self.basedir))
        try:
            return ba.read_boxes(con)
        finally:
            con.close()

    def dump(self):
        con = sqlite3.connect(ba.sidecar_path(self.basedir))
        try:
            return ([tuple(r) for r in con.execute("SELECT * FROM boxes ORDER BY frame_number, label, x0")],
                    [tuple(r) for r in con.execute("SELECT * FROM frames ORDER BY frame_number")])
        finally:
            con.close()

    def found(self, **query):
        r = self.client.get("/api/annotate/stale_boxes", query_string={"experiment": FLAT, **query})
        self.assertEqual(r.status_code, 200, r.get_json())
        return r.get_json()["stretches"]

    def post(self, what, stretch, names=None, **more):
        names = names or [e["names"] for e in stretch["ends"]]
        return self.client.post(f"/api/annotate/stale_boxes/{what}", json={
            "experiment": FLAT, "start": stretch["start"], "end": stretch["end"], "ends": names, **more})

    def labels(self, fn):
        """{label: centre} of the saved boxes, "" for the unlabelled ones"""
        return {b["label"]: ((b["x0"] + b["x1"]) / 2, (b["y0"] + b["y1"]) / 2) for b in self.saved()[fn]}


class FindTest(Base):

    def test_found_with_its_ends(self):
        self.copied()
        [s] = self.found()
        # the box holds the fly (centre inside) up to frame 55: 30 px
        self.assertEqual((s["first"], s["last"], s["frames"]), (56, 100, 45))
        self.assertEqual((s["labels"], s["fragments"]), (["2"], [5]))
        self.assertEqual([(e["frame"], e["kind"], e["names"]) for e in s["ends"]],
                         [(55, "saved", {"5": "2"}), (100, "followed", {"5": "2"})])
        self.assertTrue(s["agree"])
        self.assertEqual(s["stops"], [None, {"frame": 121, "why": "idtrackerai's fragment 5 is not there"}])      # looked for a good frame
        fly = s["ends"][1]["flies"][0]
        self.assertEqual((fly["x"], fly["y"], fly["label"]), (500, 800, "2"))
        self.assertEqual(fly["box"], [475, 775, 525, 825])        # the unlabelled box that is on it

    def test_a_good_saved_frame_after_it_is_the_other_end(self):
        self.copied()
        self.save({104: [box(*where(104)[i], str(i)) for i in (1, 2, 3)]})
        [s] = self.found()
        self.assertEqual([(e["frame"], e["kind"]) for e in s["ends"]], [(55, "saved"), (104, "saved")])
        self.save({104: [box(*where(104)[i], str(n)) for i, n in ((1, 1), (2, 3), (3, 2))]})      # named otherwise there
        [s] = self.found()
        self.assertFalse(s["agree"])
        self.assertEqual([e["names"] for e in s["ends"]], [{"5": "2"}, {"5": "3"}])

    def test_nothing_when_flies_rest_or_boxes_differ(self):
        self.copied(last=54)                       # still inside its box
        self.assertEqual(self.found(), [])
        # each frame its own rectangle, off its fly: drawn by hand, not a copy
        self.save({fn: [box(200, 200, "1"), box(900 + 2 * fn, 900, "2"), box(1500, 300, "3")] for fn in range(60, 90)})
        self.assertEqual(self.found(), [])

    def test_short_ones_left_out(self):
        self.copied(last=56 + sb.MIN_FRAMES - 2)
        self.assertEqual(self.found(), [])
        self.copied(last=56 + sb.MIN_FRAMES - 1)
        self.assertEqual(len(self.found()), 1)

    def test_read_again_after_a_save_and_only_the_chunks_asked(self):
        self.copied()
        self.assertEqual(len(self.found(chunks="0")), 1)
        self.assertEqual(self.found(chunks="1"), [])
        self.save({fn: [box(*where(fn)[i], str(i)) for i in (1, 2, 3)] for fn in range(56, 101)})
        self.assertEqual(self.found(), [])
        self.assertEqual(self.client.get("/api/annotate/stale_boxes?chunks=x").status_code, 400)
        self.assertEqual(self.client.get("/api/annotate/stale_boxes?experiment=other").status_code, 409)

    def test_budget(self):
        self.copied()
        self.assertEqual(sb.scan(self.state, [0, 1, 2], budget_s=0)[1], 1)       # one chunk at least, then where to go on


class MissingFlyTest(Base):
    """A fly nobody detects keeps the box a person gave it: not a box left behind"""

    def tracking(self):
        return {fn: [r for r in rows(fn) if fn <= 50 or r[3] != 5] for fn in range(FIRST, LAST + 1)}

    def test_not_found(self):
        self.copied(blank=False)
        self.assertEqual(self.found(), [])


class SplitTest(Base):
    """The fly that walked off gets another fragment at frame 80 (as after a crossing) and meets fly 3 at frame 95"""

    def tracking(self):
        out = {}
        for fn in range(FIRST, LAST + 1):
            r = rows(fn)
            if fn >= 80:
                r[1] = (*r[1][:3], 9)
            if fn >= 95:
                r[2] = (r[1][0] + 20, r[1][1], 3, 7)
            out[fn] = r
        return out

    def test_stops_at_the_split_and_at_the_collision(self):
        self.copied()
        one, two = self.found()
        self.assertEqual((one["first"], one["last"], one["end"]), (56, 79, 79))
        self.assertEqual(one["stops"], [None, {"frame": 80, "why": "idtrackerai's fragment 5 is not there"}])
        self.assertEqual((two["first"], two["last"], two["fragments"]), (80, 94, [9]))
        self.assertEqual(two["stops"], [{"frame": 79, "why": "idtrackerai's fragment 9 is not there"},
                                        {"frame": 95, "why": "another fly is too close"}])
        self.assertEqual([e["kind"] for e in two["ends"]], ["guess", "guess"])
        self.assertEqual(two["ends"][0]["names"], {"9": "2"})
        # and a repair asked for across them is refused
        r = self.post("preview", {"start": 55, "end": 90}, [{"5": "2"}] * 2)
        self.assertEqual(r.status_code, 400)
        self.assertIn("cannot be followed through frame 80", r.get_json()["error"])
        r = self.post("preview", {"start": 85, "end": 100}, [{"9": "2"}] * 2)
        self.assertIn("through frame 95: another fly is too close", r.get_json()["error"])

    def test_a_tag_stops_it_too(self):
        self.copied()
        saved = self.saved()
        self.save({70: saved[70] + [box(*where(70)[2], "NEW-FRAGMENT")]})
        self.assertEqual([(s["first"], s["last"]) for s in self.found()], [(56, 69), (71, 79), (80, 94)])


class RepairTest(Base):

    def test_preview_writes_nothing_then_apply_then_undo(self):
        self.copied()
        before = self.dump()
        [s] = self.found()
        r = self.post("preview", s)
        self.assertEqual(r.status_code, 200, r.get_json())
        p = r.get_json()
        self.assertEqual([f["frame_number"] for f in p["frames"]], list(range(56, 101)))
        self.assertEqual(p["frames"][0]["moved"], [{"label": "2", "from": [470, 470, 530, 530], "to": [475, 511, 525, 561]}])
        self.assertEqual(p["skipped"], {})
        self.assertEqual(self.dump(), before)                                   # nothing written

        r = self.post("apply", s, sig=p["sig"])
        self.assertEqual(r.status_code, 200, r.get_json())
        batch = r.get_json()["batch"]
        for fn in range(56, 101):
            got = self.labels(fn)
            self.assertEqual(sorted(got), ["1", "2", "3"], fn)                  # the box left behind is gone, no double
            self.assertEqual((got["1"], got["3"]), ((200, 200), (1500, 300)))
            self.assertLessEqual(abs(got["2"][1] - where(fn)[2][1]), 30, fn)
        self.assertEqual(self.found(), [])
        con = sqlite3.connect(ba.sidecar_path(self.basedir))
        self.assertEqual(con.execute("SELECT DISTINCT author FROM log WHERE author LIKE '%put back%'").fetchall(),
                         [(f"tester (boxes put back on their flies, frames 56-100, batch {batch})",)])
        self.assertEqual({a for (a,) in con.execute("SELECT DISTINCT author FROM frames")}, {"tester"})
        con.close()
        [b] = self.client.get(f"/api/annotate/stale_boxes?experiment={FLAT}").get_json()["batches"]
        self.assertEqual((b["id"], b["frames"], b["kept"], b["labels"], b["undone"]), (batch, 45, 45, ["2"], None))
        # not one of the "idtrackerai → end" batches, whose undo leaves it alone
        self.assertEqual(ba.tracking_batches(self.state), [])
        self.assertEqual(self.client.post(f"/api/annotate/tracking_boxes/{batch}/undo", json={"experiment": FLAT}).status_code, 404)

        r = self.client.post(f"/api/annotate/stale_boxes/{batch}/undo", json={"experiment": FLAT})
        self.assertEqual((r.status_code, r.get_json()["restored"], r.get_json()["kept"]), (200, 45, 0))
        self.assertEqual(self.dump(), before)                                   # the whole stretch in one step, times too
        self.assertEqual(self.client.post(f"/api/annotate/stale_boxes/{batch}/undo", json={"experiment": FLAT}).status_code, 409)
        self.assertEqual(self.client.post("/api/annotate/stale_boxes/99/undo", json={"experiment": FLAT}).status_code, 404)

    def test_undo_looks_at_the_swap_labels_again(self):
        """A swap label given because of the repaired boxes must not outlive them: as after a save, complete_swaps runs"""
        self.copied()
        [s] = self.found()
        batch = self.post("apply", s, sig=self.post("preview", s).get_json()["sig"]).get_json()["batch"]
        ba.wait_swaps()
        with mock.patch.object(ba, "schedule_swaps") as again:
            self.client.post(f"/api/annotate/stale_boxes/{batch}/undo", json={"experiment": FLAT})
        again.assert_called_once_with(self.state, {0}, "tester")

    def test_undo_keeps_frames_saved_again(self):
        self.copied()
        [s] = self.found()
        batch = self.post("apply", s, sig=self.post("preview", s).get_json()["sig"]).get_json()["batch"]
        mine = [box(201, 201, "1"), box(*where(70)[2], "2"), box(1500, 300, "3")]
        self.save({70: mine})
        r = self.client.post(f"/api/annotate/stale_boxes/{batch}/undo", json={"experiment": FLAT}).get_json()
        self.assertEqual((r["restored"], r["kept"]), (44, 1))
        self.assertEqual(self.saved()[70], mine)
        self.assertEqual(self.labels(71)["2"], (500, 500))

    def test_two_frames_that_disagree_repair_nothing(self):
        self.copied()
        [s] = self.found()
        before = self.dump()
        for what in ("preview", "apply"):
            r = self.post(what, s, [{"5": "2"}, {"5": "3"}], sig="x")
            self.assertEqual(r.status_code, 400)
            self.assertIn("do not give the same names", r.get_json()["error"])
        for bad in ([{"5": ""}, {"5": ""}], [{"5": "9"}, {"5": "9"}], [{}, {}], [{"5": "2"}], [{"x": "2"}, {"x": "2"}]):
            self.assertEqual(self.post("preview", s, bad).status_code, 400, bad)
        self.assertEqual(self.client.post("/api/annotate/stale_boxes/preview", json={"start": 1}).status_code, 409)   # no experiment
        self.assertEqual(self.dump(), before)

    def test_boxes_saved_since_the_preview(self):
        self.copied()
        [s] = self.found()
        sig = self.post("preview", s).get_json()["sig"]
        self.save({60: [box(200, 200, "1"), box(*where(60)[2], "2"), box(1500, 300, "3")]})
        before = self.dump()
        r = self.post("apply", s, sig=sig)
        self.assertEqual(r.status_code, 409)
        self.assertIn("saved since the preview", r.get_json()["error"])
        self.assertEqual(self.dump(), before)
        # also when it is saved between reading and writing
        with self.assertRaises(ValueError):
            ba.write_frames(self.state, [(61, [])], author="x", batch={"kind": ba.REPAIR, "after": 60, "first": 61, "last": 61,
                                                                      "expect": {61: 1.0}})
        self.assertEqual(self.dump(), before)

    def test_work_of_the_person_kept(self):
        self.copied()
        saved = self.saved()
        hand = [box(200, 200, "1"), box(700, 700, "2"), box(1500, 300, "3")]      # fly 2 drawn elsewhere by hand
        moved = [box(210, 190, "1"), *saved[65][1:], box(1000, 1000, "CROSSING")]  # another fly's box and a tag
        other = [box(200, 200, "1"), box(*where(75)[2], "3"), box(1500, 300, "2")]   # named otherwise by hand
        self.save({60: hand, 65: moved, 75: other})
        [s] = [x for x in self.found() if x["first"] == 56]
        r = self.post("preview", {**s, "end": 100}, [{"5": "2"}] * 2).get_json()
        self.assertEqual(sorted(r["skipped"]), ["60", "75"])
        self.assertEqual(r["skipped"]["60"], ["box 2 was put there in this frame only"])
        self.assertEqual(r["skipped"]["75"], ["box 2 is on another fly"])
        frames = {f["frame_number"]: f["boxes"] for f in r["frames"]}
        self.assertNotIn(60, frames)
        self.assertNotIn(75, frames)
        kept = {(b["label"], b["x0"]) for b in frames[65]}
        self.assertTrue({("1", 180.0), ("3", 1470.0), ("CROSSING", 970.0)} <= kept, kept)
        self.assertEqual(self.post("apply", {**s, "end": 100}, [{"5": "2"}] * 2, sig=r["sig"]).status_code, 200)
        self.assertEqual((self.saved()[60], self.saved()[75]), (hand, other))

    def test_a_resting_fly_keeps_its_copied_box(self):
        """Its box is the same in every frame too: right there, whatever name the person gives the one that walked off"""
        self.copied()
        [s] = self.found()
        r = self.post("preview", s, [{"5": "1"}] * 2).get_json()       # wrong: 1 is on the fly at (200, 200)
        self.assertEqual(r["frames"], [])
        self.assertEqual(r["skipped"]["70"], ["box 1 is on another fly"])

    def test_without_an_unlabelled_box_a_new_one(self):
        self.copied(blank=False)
        [s] = self.found()
        p = self.post("preview", s).get_json()
        to = p["frames"][-1]["moved"][0]["to"]
        self.assertEqual(to, [470, 770, 530, 830])              # on the detection, of the size of the fly's own box


class TwoFliesTest(Base):
    """Flies 1 and 2 both walk off, 2 later: one stretch, both followed"""

    def tracking(self):
        out = {}
        for fn in range(FIRST, LAST + 1):
            r = rows(fn)
            r[0] = (200, 200 + 6 * max(0, fn - 70), 1, 3)
            out[fn] = r
        return out

    def test_one_stretch(self):
        self.copied()
        [s] = self.found()
        self.assertEqual((s["first"], s["last"], s["labels"], s["fragments"]), (56, 100, ["1", "2"], [3, 5]))
        p = self.post("preview", s).get_json()
        self.assertEqual([m["label"] for m in p["frames"][0]["moved"]], ["2"])
        self.assertEqual([m["label"] for m in p["frames"][-1]["moved"]], ["1", "2"])


if __name__ == "__main__":
    unittest.main()
