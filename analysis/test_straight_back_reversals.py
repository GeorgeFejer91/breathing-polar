import unittest

import numpy as np
from benchmark_straight_back_reversals import PREPARE_TICKS, score_pair, trial_profiles
from benchmark_straight_back_drive import LINEAR
from benchmark_straight_back_support import HOLD_TICKS, estimate


class StraightBackReversalTests(unittest.TestCase):
    def test_stationary_support_resolves_both_directions_at_all_levels(self):
        for level, direction, moved, held in trial_profiles():
            with self.subTest(level=level, direction=direction):
                angle = np.zeros_like(moved)
                result = score_pair(
                    estimate(moved, angle, 5), estimate(held, angle, 5), direction
                )
                self.assertTrue(result["seen"])
                self.assertFalse(result["false_step"])
                self.assertGreater(result["gain"], 0.65)

    def test_support_tilt_can_mask_a_reversal_and_create_a_false_control_step(self):
        _, direction, moved, held = next(trial_profiles())
        angle = np.zeros_like(moved)
        angle[PREPARE_TICKS + HOLD_TICKS :] = -direction * np.radians(0.8)
        combined = score_pair(
            estimate(moved, angle, 5), estimate(held, angle, 5), direction
        )
        self.assertFalse(combined["seen"])
        self.assertTrue(combined["false_step"])
        isolated = score_pair(
            estimate(moved, angle / 4, 5), estimate(held, angle / 4, 5), direction
        )
        self.assertTrue(isolated["seen"])
        self.assertFalse(isolated["false_step"])

    def test_decoding_uses_the_installed_drive_ratio(self):
        _, direction, moved, held = next(trial_profiles())
        angle = np.zeros_like(moved)
        ratio = LINEAR["2:1"]
        result = score_pair(
            estimate(moved, angle, 5, drive=ratio),
            estimate(held, angle, 5, drive=ratio),
            direction,
        )
        self.assertAlmostEqual(result["gain"], (0.48 - 2 * 0.1) / 0.48, delta=0.035)
