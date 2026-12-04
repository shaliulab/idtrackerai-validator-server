"""Choosing and ranking the scenes of the video of doubtful scenes (conflict_scenes.py): made-up places, and what the checks
found in two 12X experiments as they were before people corrected them (tests/data/conflict_scenes: the known errors must be
among the first scenes): python -m unittest tests.test_conflict_scenes"""
import json
import os
import unittest

from idtrackerai_validator_server import conflict_scenes as cs
from idtrackerai_validator_server.label_check import describe

DATA = os.path.join(os.path.dirname(__file__), "data", "conflict_scenes")
FPS = 47


def place(frame, p, seconds, flies=("1", "2"), kind="merged", marks=None, **more):
    return {"kind": kind, "frame": frame, "marks": marks or [frame], "flies": [("label", f, frame // 14100) for f in flies], "p": p,
            "seconds": seconds, "what": f"place {frame}", "long": "a while", "sig": str(frame), **more}


def event(frame, a=1, b=2, kind="exchange", score=1.0, length=1, **more):
    return {"start": frame, "end": frame + length - 1, "frame": frame, "chunk": frame // 14100, "a": a, "b": b, "type": kind,
            "score": score, "net_swap": True, "n_transitions": 2, **more}


class ChooseTest(unittest.TestCase):

    def test_worst_first(self):
        places = [place(1000, 0.9, 0.02), place(5000, 0.9, 3600), place(9000, 0.05, 43200), place(12000, 0.4, 43200)]
        scenes = cs.choose(places, 10, FPS)
        self.assertEqual([s["frame"] for s in scenes], [5000, 12000, 1000, 9000])     # sure and long, half sure and long, sure
        self.assertEqual([s["n"] for s in scenes], [1, 2, 3, 4])

    def test_as_many_as_asked(self):
        places = [place(k * 1000, 0.3 + k / 100, 60) for k in range(40)]
        scenes = cs.choose(places, 7, FPS)
        self.assertEqual([s["frame"] for s in scenes], [k * 1000 for k in range(39, 32, -1)])

    def test_neighbours_are_one_scene(self):
        # the same flies within 2 s; other flies at the same time are another scene unless they are at the same spot
        places = [place(1000, 0.9, 10), place(1050, 0.4, 10), place(1010, 0.5, 10, flies=("7", "8"))]
        scenes = cs.choose(places, 10, FPS)
        self.assertEqual([(s["frame"], s["marks"]) for s in scenes], [(1000, [1000, 1050]), (1010, [1010])])
        self.assertGreater(scenes[0]["p"], 0.9)                     # two doubts about one spot
        scenes = cs.choose(places, 10, FPS, near=lambda p, q: True)
        self.assertEqual([s["marks"] for s in scenes], [[1000, 1010, 1050]])

    def test_a_place_joins_a_scene_also_after_the_last_one_was_chosen(self):
        scenes = cs.choose([place(1000, 0.9, 10), place(90000, 0.8, 10), place(1020, 0.2, 10)], 1, FPS)
        self.assertEqual([s["marks"] for s in scenes], [[1000, 1020]])

    def test_a_scene_does_not_grow_without_end(self):
        # doubts every second for a minute: what is too far from the worst one is only said
        scenes = cs.choose([place(50000, 0.9, 10)] + [place(50000 + 47 * k, 0.3, 1) for k in range(1, 60)], 1, FPS)
        self.assertLessEqual(max(scenes[0]["marks"]) - 50000, cs.REACH_S * FPS)
        self.assertTrue(scenes[0]["more"])

    def test_at_most_four_flies_are_followed(self):
        places = [place(1000, 0.5, 10, flies=tuple(str(k) for k in range(1, 10)))]
        self.assertEqual(len(cs.choose(places, 1, FPS)[0]["flies"]), cs.MAX_FLIES)

    def test_nothing(self):
        self.assertEqual(cs.choose([], 20, FPS), [])


class PlacesTest(unittest.TestCase):

    def test_a_swap_that_stays_and_one_that_comes_back(self):
        events = [event(1000), event(3000), event(5000, kind="onto", score=0.3), event(7000, kind="onto", score=0.1)]
        sides = {0: ((5, 6), (6, 5)), 1: ((5, 5), (6, 6)), 2: ((5, 5), (6, 6)), 3: ((5, 0), (6, 6))}
        stays, back, noise, lost = cs.table_places(events, "validated", sides, FPS, 1_000_000)
        self.assertGreater(stays["seconds"], 20000)
        self.assertIn("does not come back", stays["what"])
        self.assertLess(back["seconds"], 1)
        self.assertGreater(back["p"], 0.8)
        self.assertLess(noise["p"], 0.2)
        self.assertGreater(lost["seconds"], 20000)                 # fly 1 has no rows afterwards
        self.assertIn("fly 1 is missing", lost["what"])

    def test_machine_events_somebody_saved_are_left_out(self):
        events = [event(1000), event(3000)]
        places = cs.table_places(events, "machine", {}, FPS, 100_000, saved={999, 1000})
        self.assertEqual([p["frame"] for p in places], [3000])
        self.assertEqual(places[0]["flies"], [("label", 1, 0), ("label", 2, 0)])

    def test_merged_flies_flags_of_one_pair_are_one(self):
        why = [{"flies": ["1", "2"], "why": "round blob"}]
        places = cs.merged_places({100: why, 110: why, 9000: why}, 14100, FPS, 100_000, lambda fn: 500 if fn < 500 else None)
        self.assertEqual([p["marks"] for p in places], [[100, 110], [9000]])
        self.assertAlmostEqual(places[0]["seconds"], 400 / FPS)    # to the next saved frame
        self.assertGreater(places[1]["seconds"], 1900)             # nobody saved later in the chunk: to the end

    def test_uncertain_frames_are_never_first(self):
        frames = [[k, ["fly 3 reappeared", "a detection no fly claimed", "fly 2: crossing (no identity, two flies near)"]]
                  for k in (100, 101, 150, 2000)]
        places = cs.uncertain_places(frames, 14100, FPS, 3_000_000, lambda fn: None)
        self.assertEqual([p["frame"] // 1000 for p in places], [0, 2])
        self.assertLessEqual(max(p["p"] for p in places), cs.UNCERTAIN_MAX)
        sure = place(7000, 0.9, 1 / FPS)
        self.assertEqual(cs.choose([*places, sure], 5, FPS)[0]["frame"], 7000)

    def test_uncertain_frames_of_one_chunk_do_not_fill_the_video(self):
        why = ["a detection no fly claimed"]
        size, quiet = 14100, 5 * 14100
        frames = [[k * 1000, why] for k in range(10)] + [[quiet + 500, why]]
        places = cs.uncertain_places(frames, size, FPS, 3_000_000, lambda fn: None)
        scenes = cs.choose(places, 3, FPS)
        self.assertEqual(sorted(s["frame"] // size for s in scenes), [0, 0, 5])

    def test_an_uncertain_scene_is_about_one_moment(self):
        frames = [[100, ["fly 3 reappeared", "a detection no fly claimed"]], [160, ["fly 8 reappeared"]]]
        p, = cs.uncertain_places(frames, 14100, FPS, 3_000_000, lambda fn: None)
        self.assertEqual(([f[1] for f in p["flies"]], p["frame"]), (["3"], 100))

    def test_swap_reasons_are_the_merged_places_not_uncertain_ones(self):
        self.assertEqual(cs.uncertain_places([[5, ["flies 1 and 2 may have swapped"]]], 14100, FPS, 1000, lambda fn: None), [])

    def test_names_of_the_whole_recording(self):
        # the labels 5 and 9 of chunk 0 are the flies 7 and 3: one scene with the tables' jump, and its words say 7 and 3
        why = [{"flies": ["5", "9"], "why": "round blob"}]
        places = cs.merged_places({1000: why}, 14100, FPS, 100_000, lambda fn: None)
        places += cs.table_places([event(1004, 7, 3)], "validated", {}, FPS, 100_000)
        named = cs.in_fly_numbers(places, lambda chunk, label: {"5": "7", "9": "3"}.get(str(label)))
        self.assertIn("Flies 7 and 3", named[0]["what"])
        scenes = cs.choose(named, 5, FPS)
        self.assertEqual(len(scenes), 1)
        self.assertEqual({f[1] for f in scenes[0]["flies"]}, {"7", "3"})
        plain = cs.in_fly_numbers(places, None)
        self.assertIn("Flies 5 and 9", plain[0]["what"])

    def test_corrected_since(self):
        p = cs.table_places([event(1000)], "validated", {0: ((5, 6), (6, 5))}, FPS, 1_000_000)[0]
        before = p["p"]
        cs.already_corrected(p)
        self.assertLess(p["p"], before / 2)
        self.assertIn("older than that correction", p["what"])


class PlanTest(unittest.TestCase):

    def test_slow_near_the_moment_and_every_frame_shown(self):
        plan, held = cs.plan([1000], 1000, 47)
        frames = [fn for fn, _ in plan]
        self.assertEqual(frames, list(range(1000 - 94, 1000 + 142)))
        self.assertEqual(held, (999, 1000))
        self.assertEqual(dict(plan)[1000], 6)
        self.assertEqual(dict(plan)[910], 1)
        self.assertAlmostEqual(cs.plan_seconds(plan), 16, delta=3)

    def test_the_ends_of_the_recording(self):
        plan, _ = cs.plan([10], 10, 47, lo=0, hi=20)
        self.assertEqual((plan[0][0], plan[-1][0]), (0, 20))

    def test_a_fast_recording(self):
        plan, held = cs.plan([3000], 3000, 150)
        self.assertTrue(set(held) <= {fn for fn, _ in plan})
        self.assertLess(cs.plan_seconds(plan), 30)


class KnownErrorsTest(unittest.TestCase):
    """Two 12X as they were before the corrections of 2 December 2026"""

    def scenes(self, name, n):
        with open(os.path.join(DATA, name + ".json")) as handle:
            d = json.load(handle)
        links = {(c, label): fly for c, label, fly in d["links"]}
        places = cs.table_places(d["events"], "validated", {int(k): v for k, v in d["sides"].items()}, d["fps"], d["end"])
        places += cs.label_places(d["entries"], describe, d["fps"], d["end"])
        # what a recording is full of besides: merged flies and uncertain proposals that were right
        uncertain = [[fn, ["fly 3 reappeared", "a detection no fly claimed"]] for fn in range(1_000_500, 1_400_000, 900)]
        places += cs.uncertain_places(uncertain, d["chunksize"], d["fps"], d["end"], lambda fn: None)
        places = cs.settle(cs.in_fly_numbers(places, lambda c, label: links.get((c, str(label)))), d["fps"])
        scenes = cs.choose(places, n, d["fps"])
        at = {}
        for k in d["known"]:
            at[k] = next((s["n"] for s in scenes if any(abs(k - m) <= 3 * d["fps"] for m in s["marks"] + s["more"])), None)
        return scenes, at

    def test_fh3(self):
        scenes, at = self.scenes("FlyHostel3_12X_2026-11-10_17-00-00", 20)
        self.assertEqual(at[1131326], 1)                           # the one that lasted 11.6 h
        self.assertGreaterEqual(sum(v is not None for v in at.values()), 12, at)       # of 14

    def test_fh4(self):
        scenes, at = self.scenes("FlyHostel4_12X_2026-11-15_17-00-00", 20)
        for k in (1027708, 1029755, 1057498, 1065196, 1135810):    # those that went on into later chunks
            self.assertLessEqual(at[k] or 99, 8, (k, at))
        self.assertGreaterEqual(sum(v is not None for v in at.values()), 11, at)


if __name__ == "__main__":
    unittest.main()
