import itertools
import unittest

import numpy as np
from benchmark_retime_levels import closest_in_order, measure_quiet, nearby_levels


class RetimeLevelsTest(unittest.TestCase):
    def test_ordered_path_matches_brute_force_optimum(self):
        y = np.array([3, 0, 3], dtype=float)
        choices = nearby_levels(np.arange(6, dtype=float), [1, 2, 3], 1, 1)
        output, path = closest_in_order(y, choices)
        alternatives = [
            np.sum((choices[np.arange(len(y)), order] - y) ** 2)
            for order in itertools.product(range(choices.shape[1]), repeat=len(y))
            if np.all(abs(np.diff(order)) <= 1)
        ]
        self.assertAlmostEqual(np.sum((output - y) ** 2), min(alternatives))
        source = path + np.arange(len(y))
        self.assertTrue(np.all((0 <= np.diff(source)) & (np.diff(source) <= 2)))
        self.assertNotEqual(np.sum((output - y) ** 2), 0)

    def test_retiming_does_not_change_an_over_range_hold(self):
        for held in (-1.6, 2.4):
            wave = np.full(50, held)
            candidates = nearby_levels(wave, np.arange(5, 45), 5, 5)
            estimate, _ = closest_in_order(np.zeros(40), candidates)
            np.testing.assert_array_equal(estimate, wave[5:45])
            self.assertFalse(
                measure_quiet(estimate, estimate, estimate, np.zeros(40))[
                    "interval_not_ruled_out"
                ]
            )

    def test_backdated_readout_has_no_future_candidates(self):
        values = np.arange(8, dtype=float)
        state = nearby_levels(values, np.array([0, 3, 5]), 2, 0)
        np.testing.assert_allclose(
            state, [[np.nan, np.nan, 0], [1, 2, 3], [3, 4, 5]], equal_nan=True
        )

    def test_mean_height_and_pointwise_height_are_different_requirements(self):
        reference = np.zeros(40)
        actual = np.zeros(40)
        actual[-1] = 0.3
        summary = measure_quiet(actual, actual, actual, reference)
        self.assertTrue(summary["score"])
        self.assertTrue(summary["interval_not_ruled_out"])
        self.assertFalse(summary["interval_pointwise_possible"])
