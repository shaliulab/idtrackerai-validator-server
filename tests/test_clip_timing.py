"""Timing of the review clips (correction_clip.approach / speeds / sequence / plan, crop_clip.plan): the approach of two flies
is played slowly from LEAD_S before they first come within NEAR_BL body lengths until they part, nothing in between fast,
the change slower still, the rest fast. python -m unittest tests.test_clip_timing"""
import unittest

import numpy as np

from idtrackerai_validator_server import correction_clip as cc, crop_clip

FPS = 47.0
NEAR = 250.


def walk(n, meet, part, far=900., close=40., ramp_s=5.):
    """distance of two flies: far, closing in linearly to `close` at `meet`, staying until `part`, going away"""
    d = np.full(n, far)
    ramp = int(ramp_s * FPS)
    d[meet - ramp:meet] = np.linspace(far, close, ramp)
    d[meet:part] = close
    d[part:part + ramp] = np.linspace(close, far, ramp)
    return d


class TimingTest(unittest.TestCase):

    def test_speed_text(self):
        self.assertEqual([cc.speed_text(s) for s in (0, 1 / 8, .5, 1, 43.4)], ["paused", "1/8x", "1/2x", "1x", "43x"])

    def test_approach(self):
        d = walk(20000, 10000, 10400)
        first_near = int(np.flatnonzero(d <= NEAR)[0])
        a, b = cc.approach(d, 10200, NEAR, FPS)
        self.assertEqual(a, first_near - int(cc.LEAD_S * FPS))
        last_near = int(np.flatnonzero(d <= NEAR)[-1])
        self.assertEqual(b, last_near + int(cc.TAIL_S * FPS))
        # near stretches a second apart are one approach
        d2 = d.copy()
        d2[10100:10100 + int(FPS)] = 600
        self.assertEqual(cc.approach(d2, 10300, NEAR, FPS), (a, b))
        # capped around the change
        a, b = cc.approach(walk(20000, 2000, 18000), 10000, NEAR, FPS)
        self.assertEqual((a, b), (10000 - int(cc.MAX_BEFORE_S * FPS), 10000 + int(cc.MAX_AFTER_S * FPS)))
        # unknown distances: the change and its margins only
        a, b = cc.approach(np.full(20000, np.nan), 10000, NEAR, FPS)
        self.assertLess(b - a, (cc.LEAD_S + cc.TAIL_S + 2 * cc.CHANGE_S + .1) * FPS)

    def test_sequence(self):
        n = 14100
        sp = cc.speeds(n, [(6000, 7000)], [6500], FPS, n / FPS / 7)
        seq = cc.sequence(sp, FPS)
        frames = [f for f, _ in seq]
        self.assertEqual(frames, sorted(frames))
        self.assertEqual((frames[0], frames[-1]), (0, n - 1))
        # every frame of the approach on screen, none of it faster than SLOW
        self.assertTrue(set(range(6000, 7001)) <= set(frames))
        self.assertLessEqual(max(s for f, s in seq if 6000 <= f <= 7000), cc.SLOW)
        self.assertEqual(min(s for f, s in seq if abs(f - 6500) <= int(cc.CHANGE_S * FPS)), cc.CHANGE_SLOW)
        # fast far from it, ramping down before it
        self.assertGreater(min(s for f, s in seq if f < 5000), 30)
        before = [s for f, s in seq if 5500 <= f < 6000]
        self.assertEqual(before, sorted(before, reverse=True))
        self.assertEqual(sorted(set(before) & set(cc.RAMP)), list(cc.RAMP))
        # the video: ~7 s fast plus the approach at half speed
        approach_s = 1001 / FPS / cc.SLOW
        self.assertLess(len(seq) / cc.FPS, 7 + approach_s + 2 * cc.CHANGE_S * FPS / FPS / cc.CHANGE_SLOW + 4)

    def test_correction_plan(self):
        f, lo = 1000, 812
        d = walk(424, 120, 300, far=500., ramp_s=2)            # rows of 4 s before, 5 s after: near from about 2 s before
        seq = cc.plan(f, FPS, d, lo, NEAR)
        near0 = lo + int(np.flatnonzero(d <= NEAR)[0])
        self.assertEqual(seq[0][0], max(lo, near0 - int(cc.LEAD_S * FPS)))
        self.assertLessEqual(max(s for _, s in seq), cc.SLOW)
        near1 = lo + int(np.flatnonzero(d <= NEAR)[-1])
        self.assertEqual(seq[-1][0], max(f + int(3 * FPS), near1 + int(cc.TAIL_S * FPS)))       # until they part
        self.assertTrue(set(range(seq[0][0], seq[-1][0] + 1)) <= {g for g, _ in seq})           # every frame on screen
        # without distances: 2 s before, 3 s after
        seq = cc.plan(f, FPS)
        self.assertEqual((seq[0][0], seq[-1][0]), (f - int(2 * FPS), f + int(3 * FPS)))

    def test_crop_plan(self):
        cs, now, body = 14100, 2, 83.
        T = np.full((cs, 3, 2), np.nan)
        T[:, 0] = (100, 100)
        x = 600 + np.maximum(0, 9000 - np.arange(cs)) * .5          # fly 3 walks up to fly 2 at (600, 600), arrives at 9000
        T[:, 1] = (600, 600)
        T[:, 2] = np.c_[x, np.full(cs, 600)]
        st = np.zeros(cs, int)
        st[9000:] = 1                           # the old crop goes to fly 3 at 9000
        wo = np.where(st == 1, 3, 2)
        seq, G, merged = crop_clip.plan(st, wo, T, now, FPS, body)
        self.assertEqual(G, [[9000, 9000]])
        (u, v, others), = merged
        self.assertEqual(others, [3])
        first_near = int(np.flatnonzero(np.abs(x - 600) <= cc.NEAR_BL * body)[0])
        self.assertEqual(u, max(first_near - int(cc.LEAD_S * FPS), 9000 - int(cc.MAX_BEFORE_S * FPS)))
        self.assertEqual(v, min(cs - 1, 9000 + int(cc.MAX_AFTER_S * FPS)))
        holds = [f for f, s in seq if s == 0]
        self.assertEqual(sorted(set(holds)), [8999, 9000])
        self.assertTrue(set(range(u, v + 1)) <= {f for f, _ in seq})


if __name__ == "__main__":
    unittest.main()
