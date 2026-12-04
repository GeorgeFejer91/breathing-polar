import unittest

import numpy as np
from benchmark_volitional_smoothing import FILTERS, smooth_levels


class CausalSmoothingTests(unittest.TestCase):
    def test_future_changes_do_not_change_any_output(self):
        inputs = np.sin(np.arange(100) / 8)
        points = np.column_stack((inputs, inputs**2, 1 + np.cos(inputs)))
        for setting in FILTERS:
            with self.subTest(setting=setting):
                whole = smooth_levels(points, *setting, driver=inputs)
                partial = smooth_levels(points[:63], *setting, driver=inputs[:63])
                np.testing.assert_array_equal(whole[:63], partial)

    def test_all_smoothers_follow_and_retain_out_of_range_levels(self):
        source = np.repeat([0.5, 1.65, -0.5, 0.8], 100)
        for setting in FILTERS:
            with self.subTest(setting=setting):
                filtered = smooth_levels(source, *setting)
                self.assertGreaterEqual(filtered.min(), -0.5)
                self.assertLessEqual(filtered.max(), 1.65)
                np.testing.assert_allclose(
                    filtered[[99, 199, 299, 399]], [0.5, 1.65, -0.5, 0.8], atol=0.0004
                )
                self.assertTrue(np.all(np.diff(filtered[100:200]) >= 0))
                self.assertTrue(np.all(np.diff(filtered[200:300]) <= 0))
