import unittest

import numpy as np
from benchmark_volitional_feedback import extrema_scores, frozen_bank, synthetic_screen
from benchmark_volitional_posture import posture_bank, posture_challenge


class VolitionalFeedbackTest(unittest.TestCase):
    def test_extrema_scoring_keeps_level_and_depth_separate(self):
        belt = 0.5 + 0.4 * np.sin(np.arange(400) / 10 * 0.2 * np.pi)
        estimates = np.column_stack((belt, 0.5 + 0.5 * (belt - 0.5), belt + 0.1))
        top, bottom, depth = extrema_scores(belt, estimates, 0.8)
        np.testing.assert_allclose(top, [0.0, 0.20, 0.10], atol=0.001)
        np.testing.assert_allclose(bottom, [0.0, 0.20, 0.10], atol=0.001)
        np.testing.assert_allclose(depth, [1.0, 0.50, 1.0], atol=0.001)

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

    def test_posture_replay_cannot_read_later_pose_samples(self):
        time = np.arange(600) / 10
        x = -0.05 * np.sin(0.2 * np.pi * time)
        xyz = np.column_stack((x, 0.1 * x, np.ones_like(x)))
        setup = {30: xyz[:300]}
        trials = [(1, "setup", 1.0, 0.0, 23.0), (2, "normal", 1.0, 30.0, 59.0)]
        original = posture_bank(time, xyz, setup, trials, time)
        replaced = xyz.copy()
        replaced[370:, 1] += 0.2
        altered = posture_bank(time, replaced, setup, trials, time)
        for recipe in original:
            np.testing.assert_array_equal(original[recipe][:370], altered[recipe][:370])

    def test_posture_correction_rejects_angle_with_distinct_lateral_component(self):
        result = posture_challenge()
        oblique = result["oblique"]["posture correction"]
        same = result["same_axis"]["posture correction"]
        self.assertLess(abs(oblique["high_hold_shift"]), 0.015)
        self.assertGreater(oblique["high_level"], 1.0)
        self.assertLess(oblique["low_level"], 0.0)
        self.assertGreater(abs(same["high_hold_shift"]), 0.45)
