import unittest

import numpy as np
from benchmark_setup_source_separation import covariance_axes, guarded_axis, simulate


class SetupSourceSeparationTests(unittest.TestCase):
    def test_covariance_changes_recover_axes_in_an_exact_two_source_mixture(self):
        signs = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
        mixing = np.array([[1.0, 0.3], [0.7, 1.0]])
        groups = [signs * scale @ mixing for scale in ([1, 4], [3, 1], [1, 2])]
        inferred = mixing @ covariance_axes(groups)
        np.testing.assert_array_equal(np.sum(abs(inferred) < 1e-10, axis=0), [1, 1])
        np.testing.assert_array_equal(np.sum(abs(inferred) < 1e-10, axis=1), [1, 1])

    def test_fixed_axis_keeps_unit_calibrated_gain_and_positive_primary_gain(self):
        path = np.array([1.0, 0.5, 0.2])
        axis = guarded_axis([-2.0, 5.0, 1.0], path)
        self.assertAlmostEqual(axis @ path, 1.0)
        self.assertGreaterEqual(axis[0], 0.25)
        self.assertLessEqual(axis[0], 1.75)
        self.assertLessEqual(np.linalg.norm(axis[1:]), 1.5)
        self.assertIsNone(guarded_axis([0.0, -0.2, 0.5], path))

    def test_simulated_depth_steps_remain_visible_above_and_below_setup(self):
        result = simulate()
        for key in ("FastICA", "Changing variance"):
            self.assertLess(result[key]["hold_mae"], result["Direct"]["hold_mae"])
            self.assertAlmostEqual(result[key]["low_step"], 0.06, places=12)
            self.assertAlmostEqual(result[key]["high_step"], 0.06, places=12)
            self.assertLess(result[key]["max_plateau_width"], 1e-12)
