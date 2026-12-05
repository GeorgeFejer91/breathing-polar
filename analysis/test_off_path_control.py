import unittest

import numpy as np
from benchmark_off_path_control import correct_level, fit_weight, limited_weight


class OffPathControlTest(unittest.TestCase):
    def test_motion_on_the_setup_path_is_unchanged(self):
        path = (np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 0.5]))
        heights = np.linspace(0, 2, 101)
        points = np.column_stack((heights, np.interp(heights, *path)))
        np.testing.assert_array_equal(correct_level(points, path, 0.5), heights)

    def test_lean_separate_from_breathing_can_be_removed(self):
        path = (np.array([0.0, 2.0]), np.array([0.0, 1.0]))
        lean = np.linspace(-0.2, 0.2, 9)
        points = np.column_stack((1 + lean, 0.5 + 2.5 * lean))
        beta = fit_weight([points], path, 0.0)
        np.testing.assert_allclose(correct_level(points, path, beta), 1.0)

    def test_weight_guard_retains_positive_response_beyond_and_inside_knots(self):
        path = (np.array([0.0, 1.0, 2.0]), np.array([1.0, 0.0, -2.0]))
        beta = limited_weight(2, path)
        heights = np.linspace(-1, 3, 41)
        output = correct_level(np.column_stack((heights, np.zeros(41))), path, beta)
        self.assertTrue(np.all(np.diff(output) >= 0.0249))
        self.assertAlmostEqual(output[1] - output[0], 0.10)
        self.assertAlmostEqual(output[-1] - output[-2], 0.10)

    def test_linear_extension_preserves_deep_levels_on_the_same_path(self):
        path = (np.array([0.0, 1.0]), np.array([0.0, 0.5]))
        points = np.array([[-0.5, -0.25], [2.0, 1.0]])
        np.testing.assert_array_equal(
            correct_level(points, path, 0.5, extend=True), points[:, 0]
        )
