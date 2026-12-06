import unittest

import numpy as np
from benchmark_lower_site_posture_budget import (
    hold_check,
    motion_profile,
    rotation_axis,
    shifted,
)
from polar_voluntary_tracker import ThreeLevelCalibration

MODEL = ThreeLevelCalibration((0, 0, 1), (0, 1, 0), -0.02, 0.02)


class LowerSitePostureBudgetTests(unittest.TestCase):
    def test_slow_profile_has_two_signs_and_returns_to_zero(self):
        t = np.array([-1, 0, 0.5, 1, 5, 7, 11, 16, 20, 24])
        np.testing.assert_array_equal(
            motion_profile(t), [0, 0, 0.5, 1, 1, 0, -1, -1, 0, 0]
        )

    def test_rotation_along_breath_tilt_is_identical_to_a_level_change(self):
        base = np.array([0, 0, 1000.0])
        budget_deg = np.rad2deg(0.10 * (MODEL.high_angle - MODEL.low_angle))
        along = shifted(base, rotation_axis(MODEL, 0), budget_deg)
        across = shifted(base, rotation_axis(MODEL, 90), budget_deg)
        self.assertAlmostEqual(MODEL.level(along), 0.60, places=12)
        self.assertAlmostEqual(MODEL.level(across), 0.50, places=12)

    def test_small_adjustments_survive_a_constant_height_error(self):
        along = hold_check(MODEL, 0, 0.50, 1.35, 0.12)
        across = hold_check(MODEL, 90, 0.50, 1.35, 0.12)
        for result in (along, across):
            self.assertTrue(result["adjustment_in_range"])
            self.assertAlmostEqual(result["adjustment_gain"], 1.0, delta=0.1)
        self.assertFalse(along["joint_hold_pass"])
        self.assertTrue(across["joint_hold_pass"])
        self.assertGreater(along["worst_height_mae"], 0.21)


if __name__ == "__main__":
    unittest.main()
