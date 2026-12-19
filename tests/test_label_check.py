"""Check of the saved labels before Integrate (label_check.py) on a synthetic experiment: two flies whose labels trade
places (for a moment, to the end of the chunk, a correction that stopped partway), a fragment with two labels, two boxes on
one fly; what is not reported; the routes: never a stale clean result, findings marked as fine, the ZT range:
python -m unittest tests.test_label_check"""
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from flask import Flask

from idtrackerai_validator_server import box_annotations as ba, label_check as lc
from tests.test_accept_easy import wait
from tests.test_continuity_v2 import make_db

EXPERIMENT = "FlyHostel9/3X/2026-01-01_12-00-00"
FLAT = "FlyHostel9_3X_2026-01-01_12-00-00"
SIZE = 1000                # frames of a chunk
HOMES = {1: (100, 100), 2: (200, 100), 3: (600, 600)}


def contours(fn):
    """idtrackerai's outlines: a square around each fly (they walk 1 px per 20 frames)"""
    import numpy as np
    out = []
    for x, y in HOMES.values():
        x += fn % SIZE // 20
        out.append(np.array([[x - 20, y - 20], [x + 20, y - 20], [x + 20, y + 20], [x - 20, y + 20]]))
    return out


def box(fly, label, fn):
    x, y = HOMES[fly]
    x += fn % SIZE // 20
    return {"x0": x - 25, "y0": y - 25, "x1": x + 25, "y1": y + 25, "label": str(label), "track": None}


def labels(fn, names):
    """boxes of the three flies with these labels (fly 1's, 2's, 3's)"""
    return [box(fly, name, fn) for fly, name in zip((1, 2, 3), names) if name is not None]


class LabelCheckTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.basedir = os.path.join(self.tmp.name, EXPERIMENT)
        os.makedirs(ba._validation_folder(self.basedir))
        self.db = os.path.join(self.basedir, FLAT + ".db")
        self.make([0, 1])
        self.state = {"experiment": EXPERIMENT, "basedir": self.basedir, "dbfile": self.db, "chunksize": SIZE, "n_animals": 3,
                      "contours": contours, "size": lambda: (1000, 1000), "config": None}
        self.loaded = self.state
        patches = [mock.patch.object(lc, "CACHE_DIR", os.path.join(self.tmp.name, "cache")),
                   mock.patch.object(lc, "FINE_FILE", os.path.join(self.tmp.name, "fine.json")),
                   mock.patch("idtrackerai_validator_server.blob_halves.file_contours", lambda *a, **k: self.contours)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.contours = contours
        for kept in (lc._results, lc._running, lc._ranges):
            kept.clear()
        app = Flask(__name__)
        app.secret_key = "test"
        lc.register_label_check(app, get_state=lambda: self.loaded)
        self.client = app.test_client()

    def tearDown(self):
        __import__('idtrackerai_validator_server.box_annotations', fromlist=['x']).wait_swaps()
        self.tmp.cleanup()

    def make(self, chunks, breaks=(300, 600), lids=None):
        """Three flies in their places, fragments ending at `breaks` (10 x piece + fly), idtrackerai's identities right"""
        if os.path.exists(self.db):
            os.remove(self.db)
        frames = {}
        for chunk in chunks:
            for k in range(SIZE):
                piece = sum(k >= b for b in breaks)
                frames[chunk * SIZE + k] = [(x + k // 20, y, (lids or {}).get((piece, fly), fly), 10 * piece + fly)
                                            for fly, (x, y) in HOMES.items()]
        make_db(self.db, frames)
        with sqlite3.connect(self.db) as con:
            con.execute("CREATE TABLE METADATA (field TEXT, value TEXT)")
            con.execute("INSERT INTO METADATA VALUES ('date_time', '1767268800')")           # 12:00
            con.execute("CREATE TABLE STORE_INDEX (frame_number INTEGER, frame_time REAL)")
            con.executemany("INSERT INTO STORE_INDEX VALUES (?, ?)", [(fn, fn * 100.0) for fn in frames])
        con.close()

    def save(self, frames):
        """{frame: boxes} saved as the app does"""
        ba.write_frames(self.state, [(fn, boxes) for fn, boxes in sorted(frames.items())], author="tester")

    def entries(self):
        r = lc.check(self.db, ba.sidecar_path(self.basedir), SIZE, 3, self.contours)
        return lc.sort_entries([e for c in r["chunks"].values() for e in c["entries"]])

    def one(self):
        found = self.entries()
        self.assertEqual(len(found), 1, found)
        return found[0]

    # what is found
    def test_right_labels(self):
        self.save({fn: labels(fn, (1, 2, 3)) for fn in range(280, 330)})
        self.assertEqual(self.entries(), [])

    def test_right_labels_other_than_idtrackerai(self):
        """the fragments nobody labelled keep idtrackerai's names: here those are exchanged from 300 on, corrected to 600"""
        self.make([0, 1], lids={(1, 1): 2, (1, 2): 1})
        self.save({fn: labels(fn, (1, 2, 3)) for fn in range(290, 310)})
        self.assertEqual(self.entries(), [])

    def test_short_trade(self):
        self.save({fn: labels(fn, (2, 1, 3) if 305 <= fn < 310 else (1, 2, 3)) for fn in range(290, 330)})
        e = self.one()
        self.assertEqual((e["kind"], e["flies"], e["frame"], e["until"]), ("exchange", [1, 2], 305, 309))
        # it is inside fragments 11 and 12, so Integrate puts both names on both of them, to their ends
        self.assertEqual({f["fragment"] for f in e["fragments"]}, {11, 12})
        self.assertEqual((e["first"], e["last"], e["effect"]), (300, 599, "few"))

    def test_trade_to_the_end_of_the_chunk(self):
        """the last fragments got each other's label: the names go on into the next chunk"""
        self.save({**{fn: labels(fn, (1, 2, 3)) for fn in range(580, 600)}, **{fn: labels(fn, (2, 1, 3)) for fn in range(600, 620)}})
        e = self.one()
        self.assertEqual((e["kind"], e["flies"], e["frame"], e["last"], e["effect"], e["doubtful"]), ("exchange", [1, 2], 600, 999, "later", False))
        self.assertEqual(e["fragments"], [])
        what, reach = lc.describe(e, 8)
        self.assertIn("Flies 1 and 2 swap labels at frame 600", what)
        self.assertIn("later chunks", reach)

    def test_correction_that_stopped_partway(self):
        """idtrackerai exchanged them at 300; corrected in 300-599, whose neighbours after 600 were saved before with the
        wrong names: the swap is now at 600"""
        self.make([0, 1], lids={(1, 1): 2, (1, 2): 1, (2, 1): 2, (2, 2): 1})
        self.save({**{fn: labels(fn, (1, 2, 3)) for fn in range(295, 320)}, **{fn: labels(fn, (2, 1, 3)) for fn in range(700, 705)}})
        e = self.one()
        self.assertEqual((e["kind"], e["flies"], e["frame"], e["effect"]), ("exchange", [1, 2], 600, "later"))

    def test_fragment_with_two_labels(self):
        """fly 1 saved as 1, later (the other has no box) as 2: both names spread over its whole fragment"""
        self.save({**{fn: labels(fn, (1, 2, 3)) for fn in range(310, 315)}, **{fn: labels(fn, (2, None, 3)) for fn in range(500, 503)}})
        found = [e for e in self.entries() if any(f["fragment"] == 11 for f in e["fragments"])]
        self.assertEqual(len(found), 1)
        self.assertEqual((found[0]["flies"], found[0]["first"], found[0]["last"]), ([1, 2], 300, 599))
        self.assertEqual([r[2] for r in found[0]["fragments"][0]["runs"]], [1, 2])

    def test_new_fragment_tag_splits(self):
        """the same with a NEW-FRAGMENT tag where the labels change: nothing spreads over it"""
        saved = {fn: labels(fn, (1, 2, 3)) for fn in range(310, 320)}
        saved.update({fn: labels(fn, (2, 1, 3)) for fn in range(320, 330)})
        with_tags = {**saved, 320: saved[320] + [dict(box(1, "x", 320), label="NEW-FRAGMENT"), dict(box(2, "x", 320), label="NEW-FRAGMENT")]}
        self.save(saved)
        self.assertEqual({f["fragment"] for f in self.one()["fragments"]}, {11, 12})
        self.save(with_tags)
        e = self.one()                # the labels still trade places, but each fragment has one
        self.assertEqual((e["frame"], e["fragments"]), (320, []))

    def test_two_boxes_on_one_fly(self):
        self.save({fn: [box(1, 1, fn), box(1, 2, fn), box(3, 3, fn)] for fn in range(310, 313)})
        e = self.one()
        self.assertEqual((e["kind"], e["flies"], e["frame"], e["until"], e["effect"]), ("same_place", [1, 2], 310, 312, "few"))

    def test_box_drawn_over_two_flies(self):
        """a box reaching over the fly beside it holds its centroid, but the outline covering most of it is its own fly's: the
        integration takes that one, so the fragment beside it has one label"""
        wide = dict(box(1, 1, 400), x1=HOMES[2][0] + 22)
        self.save({**{fn: labels(fn, (1, 2, 3)) for fn in range(310, 315)}, 400: [wide, box(3, 3, 400)]})
        self.assertEqual([e for e in self.entries() if e["kind"] == "double"], [])

    def test_without_the_image_it_is_doubtful(self):
        self.save({**{fn: labels(fn, (1, 2, 3)) for fn in range(310, 315)}, **{fn: labels(fn, (3, 2, None)) for fn in range(500, 503)}})
        self.assertFalse(any(e["doubtful"] for e in self.entries() if e["kind"] == "double"))
        self.contours = lambda fn: []
        doubles = [e for e in self.entries() if e["kind"] == "double"]
        self.assertTrue(doubles and all(e["doubtful"] and lc.why_doubtful(e) for e in doubles))

    def test_idtrackerais_own_swaps_are_not_listed(self):
        """between fragments nobody labelled they are the QC tab's; from a labelled fragment on, Integrate would write them"""
        self.make([0, 1], breaks=(300, 500, 600), lids={(1, 1): 2, (1, 2): 1})
        self.save({fn: labels(fn, (1, 2, 3)) for fn in range(700, 705)})
        self.assertEqual(self.entries(), [])
        self.save({fn: labels(fn, (1, 2, 3)) for fn in range(10, 15)})
        e = self.one()
        self.assertEqual((e["frame"], e["until"], e["saved_after"]), (300, 499, False))
        self.assertIn("idtrackerai's own", lc.describe(e)[0])
        # the other way round: exchanged by idtrackerai at 300, right again from the labelled fragments on
        self.make([0, 1], breaks=(300, 500, 600), lids={(1, 1): 2, (1, 2): 1})
        ba.write_frames(self.state, [(fn, labels(fn, (1, 2, 3))) for fn in range(510, 515)], author="tester")
        with sqlite3.connect(ba.sidecar_path(self.basedir)) as con:
            con.execute("DELETE FROM frames WHERE frame_number < 300")
        con.close()
        e = self.one()
        self.assertEqual((e["frame"], e["until"], e["effect"]), (300, 499, "few"))

    def test_order(self):
        e = lambda effect, doubtful, frames: {"effect": effect, "doubtful": doubtful, "frames": frames, "frame": 1}
        items = [e("few", False, 3), e("later", True, 900), e("chunk", False, 600), e("later", False, 500), e("later", False, 700)]
        self.assertEqual([(x["effect"], x["doubtful"], x["frames"]) for x in lc.sort_entries(items)],
                         [("later", False, 700), ("later", False, 500), ("chunk", False, 600), ("few", False, 3), ("later", True, 900)])

    def test_worker_processes(self):
        self.make(range(6))
        for c in (0, 3):
            self.save_swap(c)
        self.save({c * SIZE + 5: labels(c * SIZE + 5, (1, 2, 3)) for c in (1, 2, 4, 5)})
        here = lc.check(self.db, ba.sidecar_path(self.basedir), SIZE, 3, self.contours)
        there = lc.check(self.db, ba.sidecar_path(self.basedir), SIZE, 3, source={k: self.state[k] for k in ("basedir", "experiment", "config")})
        self.assertGreater(len(there["chunks"]), lc.IN_PROCESS)
        self.assertEqual(there["chunks"], here["chunks"])
        self.assertEqual([c for c, v in sorted(there["chunks"].items()) if v["entries"]], ["0", "3"])

    # the routes
    def post(self, **body):
        return self.client.post("/api/annotate/label_check", json={"experiment": FLAT, **body})

    def result(self, **body):
        """as the client: follow the job, ask again"""
        for _ in range(5):
            r = self.post(**body)
            self.assertIn(r.status_code, (200, 202), r.get_json())
            if r.status_code == 200:
                return r.get_json()["result"]
            job = wait(r.get_json()["job"]["id"])
            self.assertEqual(job.status, "done", job.error)
            body.pop("force", None)
        raise AssertionError("never an answer")

    SWAP = {**{fn: (1, 2, 3) for fn in range(580, 600)}, **{fn: (2, 1, 3) for fn in range(600, 620)}}

    def save_swap(self, chunk=0):
        self.save({chunk * SIZE + k: labels(chunk * SIZE + k, names) for k, names in self.SWAP.items()})

    def test_never_stale(self):
        self.save_swap()
        self.assertEqual(self.post().status_code, 202)
        self.assertEqual(len(self.result()["entries"]), 1)
        self.assertEqual(self.post().status_code, 200)                       # nothing saved since
        lc._results.clear()
        self.assertEqual(self.post().status_code, 200)                       # after a restart: from disk
        self.save({k: labels(k, (1, 2, 3)) for k in range(600, 620)})
        self.assertEqual(self.post().status_code, 202)                       # corrected: not the old answer
        self.assertEqual(self.result()["entries"], [])
        with sqlite3.connect(ba.sidecar_path(self.basedir)) as con:          # written by something else, same times
            con.execute("UPDATE boxes SET label = CASE label WHEN '1' THEN '2' ELSE '1' END WHERE frame_number >= 600 AND label IN ('1', '2')")
        con.close()
        self.assertEqual(len(self.result()["entries"]), 1)                   # not the old "clean" either
        os.utime(self.db, (1, 1))                                            # tracked again
        r = self.post()
        self.assertEqual(r.status_code, 202)
        wait(r.get_json()["job"]["id"])
        self.assertEqual(self.result()["entries"][0]["clock"], 12 * 3600 + 60)

    def test_only_changed_chunks_are_read_again(self):
        self.save_swap(0)
        self.save_swap(1)
        self.assertEqual(len(self.result()["entries"]), 2)
        self.save({SIZE + 5: labels(SIZE + 5, (1, 2, 3))})
        r = self.post()
        self.assertEqual(wait(r.get_json()["job"]["id"]).result["checked_chunks"], 1)
        r = self.post(force=True)
        self.assertEqual(wait(r.get_json()["job"]["id"]).result["checked_chunks"], 2)

    def test_a_failed_check_is_no_result(self):
        self.save_swap()
        with mock.patch.object(lc, "read_machine", side_effect=sqlite3.OperationalError("disk I/O error")):
            with self.assertLogs("idtrackerai_validator_server.jobs", "ERROR"):
                job = wait(self.post().get_json()["job"]["id"])
        self.assertEqual((job.status, job.error), ("failed", "disk I/O error"))
        r = self.post()
        self.assertEqual(r.status_code, 202)                                 # asked again: checked again, not "clean"
        wait(r.get_json()["job"]["id"])

    def test_untracked_chunks_are_said(self):
        self.save({5 * SIZE + 3: labels(3, (1, 2, 3))})
        r = self.result()
        self.assertEqual((r["entries"], r["untracked"]), ([], [5]))

    def fine(self, sig, value=True):
        return self.client.post("/api/annotate/label_check/fine", json={"experiment": FLAT, "sig": sig, "fine": value})

    def test_fine(self):
        self.save_swap()
        e = self.result()["entries"][0]
        self.assertIsNone(e["fine"])
        with mock.patch.object(ba, "_author", lambda: "ana"):
            self.assertEqual(self.fine(e["sig"]).status_code, 200)
        self.assertTrue(self.result()["entries"][0]["fine"]["by"])
        # other frames saved: still fine; the boxes of these flies changed: asked again
        self.save({30: labels(30, (1, 2, 3))})
        self.assertTrue(self.result()["entries"][0]["fine"])
        self.save({605: labels(605, (2, 1, 3))[:2] + [dict(box(3, 3, 605), x0=1)]})
        self.assertTrue(self.result()["entries"][0]["fine"])                 # another fly's box
        self.save({605: [dict(box(1, 2, 605), x0=80), *labels(605, (2, 1, 3))[1:]]})
        again = self.result()["entries"][0]
        self.assertIsNone(again["fine"])
        self.fine(again["sig"])
        self.fine(again["sig"], False)
        self.assertIsNone(self.result()["entries"][0]["fine"])

    def test_fine_file_that_cannot_be_read_is_kept(self):
        self.save_swap()
        e = self.result()["entries"][0]
        with open(lc.FINE_FILE, "w") as handle:
            handle.write("{broken")
        with self.assertLogs(lc.logger, "WARNING"):
            self.assertIsNone(self.result()["entries"][0]["fine"])
        self.assertEqual(self.fine(e["sig"]).status_code, 500)
        with open(lc.FINE_FILE) as handle:
            self.assertEqual(handle.read(), "{broken")

    def test_range(self):
        self.save_swap(0)
        self.save_swap(1)
        with mock.patch.object(lc, "chunk_range", lambda *a: (1, 4)):
            r = self.result(start_zt=12, end_zt="24")
        self.assertEqual([(e["chunk"], e["inside"]) for e in sorted(r["entries"], key=lambda e: e["chunk"])], [(0, False), (1, True)])
        self.assertEqual(r["range"], [1, 4])
        with mock.patch.object(lc, "chunk_range", side_effect=ValueError("No chunk")), self.assertLogs(lc.logger, "WARNING"):
            r = self.result(start_zt=12)
        self.assertTrue(all(e["inside"] for e in r["entries"]))              # not known: nothing is put aside
        self.assertEqual(r["range_error"], "No chunk")
        self.assertEqual(self.post(start_zt="x").status_code, 400)

    def test_refusals(self):
        self.assertEqual(self.post().status_code, 400)                       # nothing saved
        self.save_swap()
        self.assertEqual(self.client.post("/api/annotate/label_check", json={"experiment": "FlyHostel1_3X_2020-01-01_00-00-00"}).status_code, 409)
        with open(os.path.join(self.basedir, "bundle.json"), "w") as handle:
            handle.write('{"kind": "minimal"}')
        self.assertEqual(self.post().status_code, 400)
        self.loaded = None
        self.assertEqual(self.post().status_code, 400)

    def test_reads_only(self):
        self.save_swap()
        path = ba.sidecar_path(self.basedir)
        before = [Path(p).read_bytes() for p in (path, self.db)]
        self.result(force=True)
        self.assertEqual([Path(p).read_bytes() for p in (path, self.db)], before)


if __name__ == "__main__":
    unittest.main()
