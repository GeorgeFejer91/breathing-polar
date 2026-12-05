import unittest

import numpy as np
from benchmark_linkage_headroom import (
    Drive,
    motion_limits,
    range_result,
    setup_drive,
    step_response,
)


class LinkageHeadroomTests(unittest.TestCase):
    def test_fixed_neutral_detects_between_recording_offset(self):
        normal = np.linspace(600.0, 608.0, 100)
        deep = np.linspace(622.0, 638.0, 100)
        centered = [normal - 604, deep - 604]
        limits = motion_limits(centered[0], centered)
        result = range_result(Drive(4, 4, 0, 0, 7.5), limits)
        self.assertTrue(result["visible_setup"])
        self.assertFalse(result["full_range"])
        self.assertAlmostEqual(result["upper_reserve_mm"], -1.0)
        self.assertTrue(range_result(Drive(4, 4, 0, 0, 10), limits)["full_range"])

    def test_progressive_drive_is_invertible_on_both_sides_of_the_setup_range(self):
        drive = Drive(1, 8, 3, -1, 7.5)
        distances = np.linspace(-30, 30, 181)
        positions = drive.position(distances)
        self.assertGreater(float(np.diff(positions).min()), 0)
        np.testing.assert_allclose(drive.distance(positions), distances, atol=1e-12)
        self.assertAlmostEqual(float(drive.position(15.5) - drive.position(15)), 0.0625)

    def test_small_reversal_loss_at_extrema_depends_on_play_and_outer_ratio(self):
        drive = Drive(1, 8, 3, 0, 7.5)
        ideal = step_response(drive, 0.0, 0.5)
        self.assertLess(ideal["max_hold_drift_mm"], 1e-9)
        self.assertGreater(ideal["outer_reversal_gain"], 0.7)
        with_play = step_response(drive, 0.10, 0.5)
        self.assertEqual(with_play["outer_reversal_gain"], 0.0)
        self.assertGreater(with_play["middle_reversal_gain"], 0.65)

    def test_setup_only_ratio_requires_enough_visible_motion(self):
        self.assertIsNone(setup_drive(np.linspace(-0.2, 0.2, 500), (2, 3, 4), 20, -2.5))
        selected = setup_drive(np.linspace(-3.3, 3.3, 2000), (2, 3, 4), 20, -2.5)
        self.assertEqual(selected, Drive(4, 4, 0, -2.5, 20))


if __name__ == "__main__":
    unittest.main()
