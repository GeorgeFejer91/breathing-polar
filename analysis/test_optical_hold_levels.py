import unittest

import numpy as np
from benchmark_optical_hold_levels import (
    candidate_levels,
    measure_hold,
    opposite_through_clock_sweep,
)


class OpticalHoldLevelsTests(unittest.TestCase):
    def test_smoothing_retains_a_new_level_while_the_moving_baseline_removes_it(self):
        time = np.arange(0, 30, 0.05)
        position = np.where(time < 10, 0.0, -2.0)
        levels = candidate_levels(time, position)
        for key in ("position", "smoothed_position"):
            np.testing.assert_allclose(levels[key][time >= 18], -2.0, atol=1e-8)
        np.testing.assert_allclose(levels["moving_baseline"][time >= 18], 0, atol=1e-6)
        prefix = candidate_levels(time[:380], position[:380])
        for key in levels:
            np.testing.assert_array_equal(prefix[key], levels[key][:380])

    def test_a_steady_midpoint_does_not_match_an_held_low_belt_level(self):
        time = np.arange(0, 10, 0.064)
        gauge = np.full_like(time, -0.5)
        hold = measure_hold(
            time, gauge, {"correct": gauge, "center": np.zeros_like(time)}, 3
        )
        self.assertTrue(hold["belt_quiet"])
        self.assertTrue(hold["belt_high_or_low"])
        self.assertTrue(hold["readouts"]["correct"]["steady_and_close"])
        self.assertFalse(hold["readouts"]["center"]["steady_and_close"])

    def test_clock_sweep_checks_every_offset_instead_of_one_alignment(self):
        time = np.arange(0, 15, 0.05)
        hold = time[(time >= 7) & (time < 11)]
        self.assertTrue(
            opposite_through_clock_sweep(time, np.ones_like(time), hold, -0.5, 0)
        )
        turns = np.where(time < 8, 1.0, -1.0)
        self.assertFalse(opposite_through_clock_sweep(time, turns, hold, -0.5, 0))
