"""Two flies of a merged blob split in two must not change places unseen (continuity.RunV2._check_swaps): synthetic flies
drawn as ellipses, segmented as idtrackerai would (touching flies = one blob), followed with the blobs' own halves; and
what a doubtful place does in the app (uncertain, Where to look's "swaps", never easy, never accepted):
python -m unittest tests.test_split_swaps"""
import os
import sqlite3
import unittest
from unittest import mock

import cv2
import numpy as np

from idtrackerai_validator_server import box_annotations as ba, continuity, scene_scorer
from idtrackerai_validator_server.blob_halves import BlobHalves
from tests import test_merged_split as base

SIZE = 900
LONG, SHORT = 42, 15      # half axes of a fly: area ~2000, as on 12X


class Movie:
    """Frames of flies {fly: (x, y, degrees)} -> detections and outlines"""

    def __init__(self, frames):
        self.rows, self.outlines = {}, {}
        self.truth = frames
        fragment, before = 0, None
        for fn, flies in enumerate(frames):
            mask = np.zeros((SIZE, SIZE), np.uint8)
            for x, y, turned in flies.values():
                cv2.ellipse(mask, (int(round(x)), int(round(y))), (LONG, SHORT), turned, 0, 360, 255, -1)
            n, labels, stats, centres = cv2.connectedComponentsWithStats(mask)
            if n != before:
                fragment, before = fragment + 10, n
            order = sorted(range(1, n), key=lambda k: tuple(centres[k]))
            self.rows[fn] = [(float(centres[k][0]), float(centres[k][1]), 0, fragment + i, float(stats[k][4]))
                             for i, k in enumerate(order)]
            self.outlines[fn] = [c.reshape(-1, 2) for c in
                                 cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2]]

    def run(self, cls=continuity.RunV2, outlines=True, upto=None):
        start = {lab: (x, y, True) for lab, (x, y, _) in self.truth[0].items()}
        key = object()
        run = cls("x.db", 0, "saved", start, [], len(start), split=True,
                  halves=BlobHalves(lambda fn: self.outlines[fn] if outlines else [], key))
        for fn in range(1, len(self.truth)):
            run.results[fn] = run.step(fn, self.rows[fn])
        return run


def positions(movie, res, fn):
    out = {lab: movie.rows[fn][i][:2] for i, (lab, _, _) in enumerate(res["rows"]) if lab is not None}
    out.update({lab: (x, y) for lab, x, y, _ in res["ghosts"]})
    for _, halves in res["splits"]:
        out.update({lab: (x, y) for lab, x, y in halves})
    return out


FAR = {3: (700.0, 700.0, 0), 4: (700.0, 200.0, 0)}


def pair(x, y, apart, turned, body=None, flies=(1, 2)):
    """Two flies end to end around (x, y), `apart` px between their centres, on a line turned `turned` degrees"""
    u = np.array([np.cos(np.radians(turned)), np.sin(np.radians(turned))]) * apart / 2
    body = turned if body is None else body
    return {flies[0]: (x - u[0], y - u[1], body), flies[1]: (x + u[0], y + u[1], body), **FAR}


class SwapCheckTest(unittest.TestCase):

    def right(self, movie, run, tolerance=25):
        """Every fly where it really is in every frame"""
        for fn, res in run.results.items():
            at = positions(movie, res, fn)
            for lab, (x, y, _) in movie.truth[fn].items():
                self.assertLess(np.hypot(at[lab][0] - x, at[lab][1] - y), tolerance, f"fly {lab} in frame {fn}")

    def whys(self, run):
        return [s["why"] for s in run.swaps]

    def split_frames(self, run):
        return [fn for fn, r in run.results.items() if r["splits"]]

    def test_merge_and_separate(self):
        movie = Movie([pair(300, 300, a, 0) for a in [*range(120, 70, -5), *[72] * 10, *range(75, 160, 5)]])
        run = movie.run()
        self.assertGreater(len(self.split_frames(run)), 10)
        self.right(movie, run)
        self.assertEqual(run.swaps, [])

    def test_halves_turn_with_the_blob(self):
        # a full turn in 60 frames, then apart: without the outlines the halves would stay where they were
        movie = Movie([pair(300, 300, 100, 0)] + [pair(300, 300, 72, 6 * k) for k in range(45)]
                      + [pair(300, 300, a, 6 * 45) for a in range(80, 140, 6)])
        run = movie.run()
        self.right(movie, run)
        self.assertEqual(run.swaps, [])
        blind = movie.run(outlines=False)
        self.assertTrue(all("outline was not found" in w or "swapped" in w for w in self.whys(blind)))
        self.assertEqual([s["frame"] for s in blind.swaps if "outline" in s["why"]], self.split_frames(blind))

    def test_turn_too_fast_to_follow(self):
        # a quarter turn in one frame: both ways are as good
        movie = Movie([pair(300, 300, 100, 0)] + [pair(300, 300, 72, 0)] * 5 + [pair(300, 300, 72, 90)] * 5)
        run = movie.run()
        self.assertEqual([(s["frame"], s["flies"]) for s in run.swaps], [(6, [1, 2])])
        self.assertEqual(self.whys(run), ["1 and 2 may have swapped after being split"])
        self.assertIn("1 and 2 may have swapped after being split", run.results[6]["uncertain"])
        self.assertEqual(run.results[7]["uncertain"], [])

    def test_fast_flies_are_not_flagged(self):
        # the pair runs 18 px a frame (99.9 % of the frames of undisturbed flies are slower) and turns, then parts running
        movie = Movie([pair(150, 300, 86, 0)] + [pair(150 + 18 * k, 300, 72, 5 * k) for k in range(1, 20)]
                      + [pair(150 + 18 * 19, 300, 72 + 14 * k, 95) for k in range(1, 8)])
        run = movie.run()
        self.right(movie, run)
        self.assertEqual(run.swaps, [])

    def test_separation_the_other_way_round(self):
        # while one fly is not detected the two go round each other: where they come apart nothing tells who is who
        movie = Movie([pair(300, 300, 100, 0)] + [pair(300, 300, 72, 0)] * 6 + [pair(300, 300, 110, 90)] * 6)
        run = movie.run()
        self.assertEqual([s["flies"] for s in run.swaps], [[1, 2]])
        self.assertEqual(run.swaps[0]["frame"], 7)

    def test_jump_of_a_split_fly(self):
        # fly 2 leaves the blob and is next seen 60 px further
        away = {1: (264.0, 300.0, 0), 2: (410.0, 300.0, 0), **FAR}
        movie = Movie([pair(300, 300, 100, 0)] + [pair(300, 300, 72, 0)] * 6 + [away] * 4)
        run = movie.run()
        self.assertEqual([s["frame"] for s in run.swaps], [7])
        self.assertIn("1 and 2 may have swapped after being split: 2 jumped 7", run.swaps[0]["why"])

    def test_several_runs_close_together(self):
        touch, apart = pair(300, 300, 72, 0), pair(300, 300, 96, 0)
        movie = Movie([apart] * 3 + ([touch] * 4 + [apart] * 3) * 4)
        run = movie.run()
        self.assertEqual(len(self.split_frames(run)), 16)
        self.right(movie, run)
        self.assertEqual(run.swaps, [])
        # changing places between two of the runs, when both are detected and the blob is not split
        turned = [pair(300, 300, 96, 180)] * 3
        movie = Movie([apart] * 3 + [touch] * 4 + [apart] * 2 + [pair(300, 300, 96, 90)] + turned + [touch] * 4)
        self.assertIn([1, 2], [s["flies"] for s in movie.run().swaps])

    def test_merged_blob_not_split_in_between(self):
        """Frames where the blob is one detection too small to be split: the lost fly stays where its half was, the other
        one's box goes to the middle and back, which is not smooth: flagged both times, nobody swapped"""
        movie = Movie([pair(300, 300, 100, 0)] + [pair(300, 300, 72, 0)] * 12 + [pair(300, 300, 110, 0)] * 4)
        for fn in (5, 6, 7):
            movie.rows[fn] = [(*r[:4], min(r[4], 2600.0)) for r in movie.rows[fn]]
        run = movie.run()
        self.assertNotIn(6, self.split_frames(run))
        self.assertEqual([s["frame"] for s in run.swaps], [5, 8])
        at = positions(movie, run.results[13], 13)
        self.assertLess(abs(at[1][0] - 245), 5)
        self.assertLess(abs(at[2][0] - 355), 5)

    def test_third_fly_close_by(self):
        # fly 5 waits next to the pair and is where fly 2 should come out of it
        def frame(apart, x5):
            return {**pair(300, 300, apart, 0), 5: (x5, 345.0, 0)}
        calm = Movie([frame(100, 336)] + [frame(72, 336)] * 8 + [frame(a, 336) for a in range(80, 130, 6)])
        run = calm.run()
        self.right(calm, run)
        self.assertEqual(run.swaps, [])
        # the three are one fly-length apart and the pair comes apart with fly 2 on fly 5's place and fly 5 on its
        after = {1: (264.0, 300.0, 0), 2: (336.0, 345.0, 0), 5: (345.0, 300.0, 0), **FAR}
        swapped = Movie([frame(100, 336)] + [frame(72, 336)] * 8 + [after] * 3).run()
        self.assertTrue(all(len(s["flies"]) == 2 for s in swapped.swaps))

    def test_jump_just_before_the_split(self):
        # what is called fly 2 is another place's detection: it jumped into the blob
        away = {**pair(300, 300, 72, 0), 2: (430.0, 300.0, 0)}
        movie = Movie([away] * 4 + [pair(300, 300, 100, 0)] * 2 + [pair(300, 300, 72, 0)] * 5)
        run = movie.run()
        self.assertEqual([s["frame"] for s in run.swaps], [6])
        self.assertIn("1 and 2 may not be the flies of this blob: 2 jumped", run.swaps[0]["why"])
        # long before: forgotten
        movie = Movie([away] * 4 + [pair(300, 300, 100, 0)] * 40 + [pair(300, 300, 72, 0)] * 5)
        self.assertEqual(movie.run().swaps, [])

    def test_round_blob(self):
        # side by side and close: no long axis
        movie = Movie([pair(300, 300, 100, 90, 0)] + [pair(300, 300, 60, 90, 0)]
                      + [pair(300, 300, 29, 90, 0)] * 3)
        with mock.patch.object(continuity.RunV2, "MIN_ELONGATION", 1.6):
            run = movie.run()
        self.assertTrue(run.swaps)
        self.assertTrue(all("round blob" in w for w in self.whys(run) if "swapped" not in w))

    def test_injected_swap_is_caught_everywhere(self):
        """The two halves exchanged by hand in any frame of the split: always flagged there, naming both"""
        frames = [pair(300, 300, 100, 0)] + [pair(300 + 4 * k, 300, 72, 4 * k) for k in range(20)] \
            + [pair(380, 300, a, 80) for a in range(80, 130, 6)]
        movie = Movie(frames)
        for at in self.split_frames(movie.run()):
            class Swapped(continuity.RunV2):
                def _split_merged(self, fn, rows, res, was, unseen):
                    out = super()._split_merged(fn, rows, res, was, unseen)
                    if fn == at:
                        (i, ((a, *pa), (b, *pb))), = out
                        self.own[a], self.own[b] = tuple(pb), tuple(pa)
                        self.last[b][:2] = pa
                        out = [(i, [(a, *pb), (b, *pa)])]
                    return out
            run = movie.run(Swapped)
            self.assertEqual([(s["frame"], s["flies"]) for s in run.swaps], [(at, [1, 2])], at)

    def test_from_a_saved_split_frame(self):
        """Anchor saved by a person while the two are merged: each fly starts at its own box"""
        movie = Movie([pair(300, 300, 72, 6 * k) for k in range(10)] + [pair(300, 300, a, 60) for a in range(80, 130, 6)])
        boxes = [{"x0": x - 30, "y0": y - 30, "x1": x + 30, "y1": y + 30, "label": str(lab)}
                 for lab, (x, y, _) in movie.truth[0].items()]
        blob = min(movie.rows[0], key=lambda r: abs(r[0] - 300))
        for linked in (None, 0, 1):
            saved = [dict(b) for b in boxes]
            if linked is not None:
                saved[linked]["fragment"] = blob[3]
            run = continuity.RunV2("x.db", 0, "saved", continuity._box_positions(saved, movie.rows[0]), [], 4,
                                   continuity._box_fragments(saved, movie.rows[0]), split=True,
                                   halves=BlobHalves(movie.outlines.get, object()))
            run.start_from_boxes(saved, movie.rows[0])
            for fn in range(1, len(movie.truth)):
                run.results[fn] = run.step(fn, movie.rows[fn])
            self.right(movie, run)
            self.assertEqual(run.swaps, [])

    def test_only_with_split(self):
        movie = Movie([pair(300, 300, 100, 0)] + [pair(300, 300, 72, 0)] * 5 + [pair(300, 300, 72, 90)] * 5)
        run = continuity.RunV2("x.db", 0, "saved", {lab: (x, y, True) for lab, (x, y, _) in movie.truth[0].items()}, [], 4)
        for fn in range(1, 11):
            self.assertEqual(run.step(fn, movie.rows[fn])["swaps"], [])


class SwapInTheAppTest(base.RoutesTest):
    """RoutesTest's experiment (flies 1 and 2 one blob in frames 30-39 of the scene 30-49), the blob a quarter turned
    from frame 35 on"""

    def setUp(self):
        super().setUp()
        flat = self.state["contours"](30)
        upright = [[[int(130 - (y - 100)), int(100 + (x - 130))] for x, y in c] for c in flat]
        self.state["contours"] = lambda fn: flat if 30 <= fn < 35 else upright if fn < 40 else []
        self.state["dbfile_key"] = None
        from idtrackerai_validator_server import blob_halves
        blob_halves._kept.clear()
        con = sqlite3.connect(self.db)          # they come apart as the blob lay last
        con.execute("UPDATE ROI_0 SET x = 130, y = 60 WHERE frame_number BETWEEN 40 AND 60 AND in_frame_index = 0")
        con.execute("UPDATE ROI_0 SET x = 130, y = 140 WHERE frame_number BETWEEN 40 AND 60 AND in_frame_index = 1")
        con.commit()
        con.close()

    WHY = "1 and 2 may have swapped after being split"

    def test_flagged_frame(self):
        data = self.frame(35)
        self.assertEqual(data["swaps"], [{"flies": [1, 2], "why": self.WHY}])
        self.assertEqual(data["uncertain"][0], self.WHY)
        self.assertEqual(self.frame(34)["swaps"], [])
        self.assertIn([35, self.WHY], [[fn, why[0]] for fn, why in self.uncertain()])
        self.assertEqual(self.uncertain("split=1&after=30")[0][0], 35)      # J stops there
        self.assertEqual(self.frame(35, "continuity=2&split=0")["swaps"], [])

    def swaps(self, query="split=1", start=30, length=20):
        r = self.client.get(f"/api/annotate/uncertain?start={start}&length={length}&continuity=2&{query}")
        self.assertEqual(r.status_code, 200)
        return r.get_json()["swaps"]

    def test_possible_swaps_of_a_scene(self):
        # what Save all asks before it writes a scene: the flags each frame opens with, and only those (not every uncertain frame)
        flagged = {str(fn): d["swaps"] for fn in range(30, 50) for d in [self.frame(fn)] if d["swaps"]}
        self.assertEqual(flagged["35"], [{"flies": [1, 2], "why": self.WHY}])
        self.assertEqual(self.swaps(), flagged)
        self.assertGreater(len(self.uncertain()), len(flagged))
        self.assertEqual(self.swaps("split=0"), {})
        self.save(35, self.frame(35)["boxes"])              # looked at and saved
        self.assertNotIn("35", self.swaps())

    def test_scene_after_it_says_so(self):
        with open(os.path.join(self.basedir, "flyhostel", "validation", "scene_qc.csv"), "a") as handle:
            handle.write("1,False,0,0,0,0,True,0,0,8,0,False,48\n")
        ba._scene_cache.clear()
        start = next(s["start"] for s in self.client.get("/api/annotate/scenes").get_json()["scenes"] if s["start"] > 30)
        self.assertGreater(start, 40)
        data = self.frame(start)
        self.assertEqual(data["swaps"], [{"flies": [1, 2], "why": f"{self.WHY} (frame 35, before this scene)", "frame": 35}])
        self.assertEqual(self.frame(start + 1)["swaps"], [])
        self.assertIn(start, [fn for fn, _ in self.uncertain("split=1", start=start, length=5)])
        self.assertEqual(self.swaps(start=start, length=5), {str(start): data["swaps"]})
        self.save(start - 1, self.frame(start - 1)["boxes"])          # a person saved after it: settled
        self.assertEqual(self.frame(start)["swaps"], [])

    def test_never_easy(self):
        url = "/api/annotate/scenes?easy=rules&continuity=2&split=1"
        self.wait(self.client.get(url).get_json()["easy"]["pending"])
        self.assertEqual(self.client.get(url).get_json()["easy"]["scenes"], {})
        scenes = [{"start": 30, "length": 20, "reason": ""}]
        halves = ba._job_halves(self.state)
        out = continuity.classify_scenes(self.db, scenes, 1000, 4, split=True, halves=halves)
        self.assertEqual(out[30], {"easy": False, "why": f"frame 35: {self.WHY}"})
        # each stretch on its own: the scene before the turn is easy, the one after it is not
        out = continuity.classify_scenes(self.db, [{"start": 5, "length": 5}, {"start": 30, "length": 4},
                                                   {"start": 36, "length": 3}], 1000, 4, split=True, halves=halves)
        self.assertEqual([out[s]["easy"] for s in (5, 30, 36)], [False, True, False])

        class Sure:
            def predict_proba(self, X):
                return np.tile([0.0, 1.0], (len(X), 1))
        model = {"model": Sure(), "features": scene_scorer.FEATURES, "threshold": 0.5, "split": True}
        out = scene_scorer.score_scenes(self.db, scenes, 1000, 4, lambda f: None, lambda f: None, model, split=True,
                                        halves=halves)
        self.assertFalse(out[30]["easy"])
        self.assertEqual(out[30]["p"], 1.0)
        self.assertIn(self.WHY, out[30]["why"])

    def test_never_accepted(self):
        # sent as easy all the same (classified before, from another anchor)
        r = self.client.post("/api/annotate/accept_easy", json={
            "experiment": base.FLAT, "continuity": 2, "split": True, "method": "rules", "scenes": [{"start": 30, "length": 20}]})
        result = self.wait(r.get_json()["job"]).result
        self.assertEqual(result["frames"], 0)
        self.assertEqual(len(result["skipped"]), 20)
        self.assertIn(f"look at frame 35: {self.WHY}", result["skipped"]["35"])
        self.assertFalse(self.frame(35)["saved"])


# RoutesTest's own tests run in tests.test_merged_split
for name in [n for n in dir(base.RoutesTest) if n.startswith("test_")]:
    if name not in vars(SwapInTheAppTest):
        setattr(SwapInTheAppTest, name, None)
del name


if __name__ == "__main__":
    unittest.main()
