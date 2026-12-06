import unittest

import numpy as np
from benchmark_polar_directional_path import (
    branch_fraction,
    coupling_weight,
    fit_path,
)


class DirectionalPathTest(unittest.TestCase):
    def test_branch_depends_on_travel_not_elapsed_time(self):
        height = np.r_[np.linspace(0, 1, 21), np.ones(40), np.linspace(1, -0.5, 31)]
        weight = branch_fraction(height, 0.1)
        np.testing.assert_array_equal(weight[20:61], np.ones(41))
        np.testing.assert_array_equal(weight[:61], branch_fraction(height[:61], 0.1))
        recovered = branch_fraction(np.r_[height, np.nan, 0.8, 0.8], 0.1)
        self.assertTrue(np.isnan(recovered[-3]))
        np.testing.assert_array_equal(recovered[-2:], 0)
        self.assertAlmostEqual(weight[-1], -1)

    def test_learned_path_can_separate_the_two_directions_at_equal_height(self):
        height = np.r_[np.linspace(0, 1, 51), np.linspace(1, 0, 51)]
        branch = branch_fraction(height, 0.1)
        side = 0.2 * height + 0.15 * branch
        path = fit_path(height, branch, side, "offset", 0.1)
        rising, falling = path.expected(np.array([0.5, 0.5]), np.array([1.0, -1.0]))
        self.assertGreater(rising - falling, 0.27)

    def test_fixed_sideways_position_keeps_positive_gain_beyond_setup(self):
        setup = np.r_[np.linspace(0, 1, 51), np.linspace(1, 0, 51)]
        branch = branch_fraction(setup, 0.15)
        path = fit_path(setup, branch, 0.6 * setup + 0.2 * branch, "slope", 0.15)
        rest = np.linspace(-1, 1, 30)
        weight = coupling_weight(rest, rest, path)
        for travel in (np.linspace(-2, 2, 1001), np.linspace(2, -2, 1001)):
            path_side = path.expected(travel, branch_fraction(travel, 0.15))
            gain = np.diff(travel + weight * path_side) / np.diff(travel)
            self.assertTrue(np.all((gain >= 0.25 - 1e-9) & (gain <= 1.75 + 1e-9)))
