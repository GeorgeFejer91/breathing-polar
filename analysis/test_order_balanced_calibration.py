import unittest

import numpy as np
from benchmark_order_balanced_calibration import fit_anchors
from benchmark_voluntary_anchors import posture_range_samples


def capture(level, forward=0, sideways=0):
    xyz = posture_range_samples(level, 0, "curved_shift", forward, sideways)
    return np.tile(xyz, (24, 1))


class OrderBalancedSetupTest(unittest.TestCase):
    def test_correct_common_drift_before_fitting_the_depth_scale(self):
        order = (0, 0.5, 1, 1, 0.5, 0)
        times = np.arange(6.0)
        rows = [capture(depth, 0.004 * t, 0.002 * t) for t, depth in zip(times, order)]
        fits, accepted = fit_anchors(order, times, rows, 6, capture(0.5, 0.024, 0.012))
        self.assertTrue(accepted["pairs"])
        self.assertTrue(accepted["final"])
        high, low = capture(1.40, 0.024, 0.012), capture(-0.40, 0.024, 0.012)
        self.assertAlmostEqual(fits["checked"].level(high[0]), 1.40, places=2)
        self.assertAlmostEqual(fits["checked"].level(low[0]), -0.40, places=2)
        self.assertGreater(abs(fits["pooled"].level(high[0]) - 1.40), 0.25)

    def test_reversed_order_rejects_constant_second_pass_shift(self):
        time = np.arange(6.0)
        order = (0, 0.5, 1, 1, 0.5, 0)
        rows = [capture(depth, 0.014 if t >= 3 else 0) for t, depth in zip(time, order)]
        fits, accepted = fit_anchors(order, time, rows, 6, capture(0.5))
        self.assertFalse(accepted["pairs"])
        self.assertIs(fits["checked"], fits["pooled"])

    def test_middle_check_uses_first_pass_when_only_it_matches_the_final_mark(self):
        order = (0, 0.5, 1, 0, 0.5, 1)
        times = np.arange(6.0)
        rows = [
            capture(depth, 0.011 if t >= 3 else 0) for t, depth in zip(times, order)
        ]
        fits, accepted = fit_anchors(order, times, rows, 6, capture(0.5))
        self.assertTrue(accepted["pairs"])
        self.assertFalse(accepted["final"])
        self.assertEqual(accepted["fallback"], "first")
        self.assertAlmostEqual(fits["final_check"].level(capture(1.40)[0]), 1.40)

    def test_middle_check_cannot_select_when_the_passes_disagree_only_at_the_ends(self):
        order = (0, 0.5, 1, 1, 0.5, 0)
        times = np.arange(6.0)
        rows = [
            capture(depth + (0.25 * (depth - 0.5) if t >= 3 else 0))
            for t, depth in zip(times, order)
        ]
        fits, accepted = fit_anchors(order, times, rows, 6, capture(0.5))
        self.assertFalse(accepted["final"])
        self.assertEqual(accepted["fallback"], "pooled")
        self.assertIs(fits["final_check"], fits["pooled"])
