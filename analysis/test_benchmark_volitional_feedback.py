import unittest

import numpy as np
from benchmark_volitional_feedback import frozen_bank, synthetic_screen


class VolitionalFeedbackTest(unittest.TestCase):
    def test_direct_filters_are_causal_after_setup(self):
        time = np.arange(600) / 10
        x = -0.05 * np.sin(0.63 * time)
        xyz = np.column_stack((x, 0.1 * x, np.ones_like(x)))
        setup = {15: xyz[:150]}
        trials = [(1, "normal", 1.0, 0.0, 23.0), (2, "normal", 1.0, 30.0, 59.0)]
        original = frozen_bank(time, xyz, setup, trials, time)
        replaced = xyz.copy()
        replaced[370:, 0] += 0.2
        modified = frozen_bank(time, replaced, setup, trials, time)
        for recipe in original:
            np.testing.assert_array_equal(original[recipe][:370], modified[recipe][:370])

    def test_anchored_angle_retains_extrema_and_holds_in_simulation(self):
        results = synthetic_screen()
        result = next(r for r in results if r["smoothing_s"] == 0.2 and r["noise_mg"] == 2.0)
        self.assertGreater(result["peak_high_hold"], 1.0)
        self.assertLess(result["trough_low_hold"], 0.0)
        self.assertLess(abs(result["high_hold_drift"]), 0.02)
        self.assertGreater(result["signed_r"], 0.98)
