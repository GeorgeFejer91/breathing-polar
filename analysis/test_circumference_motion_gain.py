import unittest

import numpy as np
from benchmark_circumference_motion_gain import (
    HZ,
    candidate_waveforms,
    independent_tape_fit,
    map_level,
    opposing_approach_gap,
    simulation,
)


class CircumferenceMotionGainTests(unittest.TestCase):
    def test_independent_tape_fit_recovers_a_positive_mixture(self):
        chest = np.array([3.0, 7.0, 8.0, 4.0, 10.0])
        waist = np.array([2.0, 3.0, 5.0, 7.0, 4.0])
        target = 1.5 * chest + 0.75 * waist - 0.5
        self.assertAlmostEqual(independent_tape_fit(chest, waist, target), 1.0)

    def test_fixed_center_extends_above_and_below_the_setup_range(self):
        x = np.array([-3.0, -2.0, -0.5, 0.0, 0.5, 2.0, 3.0])
        y = map_level(x, "fixed center", 1.5, 0.6, 0.5)
        np.testing.assert_allclose(
            np.diff(y) / np.diff(x), [0.6, 0.6, 1.5, 1.5, 0.6, 0.6]
        )

    def test_moving_center_has_bounded_positive_gain_on_every_change(self):
        x = np.array([0.0, 0.6, 0.2, 1.5, 1.45, -1.0, -1.4, -0.6, 1.6])
        y = map_level(x, "moving center", 1.5, 0.6, 0.5)
        gain = np.diff(y) / np.diff(x)
        self.assertTrue(np.all(gain >= 0.6 - 1e-12))
        self.assertTrue(np.all(gain <= 1.5 + 1e-12))

    def test_moving_center_does_not_change_previous_samples_or_fill_gaps(self):
        x = np.array([0.0, -0.8, np.nan, np.nan, 0.4, 0.4, 0.9])
        recipe = ("moving center", 1.5, 0.6, 0.5)
        result = map_level(x, *recipe)
        np.testing.assert_array_equal(result[:6], map_level(x[:6], *recipe))
        self.assertTrue(np.isnan(result[2:4]).all())
        self.assertEqual(result[4], result[5])

    def test_setup_zero_stays_fixed_when_later_levels_change(self):
        time = np.arange(600) / HZ
        x = 0.6 * np.sin(time)
        original = candidate_waveforms(time, x)
        x[470:] += 1.8
        changed = candidate_waveforms(time, x)
        for name in original:
            np.testing.assert_array_equal(original[name][:470], changed[name][:470])

    def test_still_holds_can_keep_two_different_levels_with_a_moving_center(self):
        fixed = ("fixed center", 1.5, 0.6, 0.5)
        moving = ("moving center", 1.5, 0.6, 0.5)
        for recipe in (fixed, moving):
            scores = simulation(recipe)
            self.assertEqual(scores["largest_held_drift"], 0)
            self.assertAlmostEqual(
                scores["same_level_approach_gap"], opposing_approach_gap(recipe)
            )
        sequence = np.r_[0.0, 1.2, np.full(15 * HZ, 1.18)]
        y = map_level(sequence, *moving)
        self.assertEqual(np.ptp(y[2:]), 0)


if __name__ == "__main__":
    unittest.main()
