import unittest

import numpy as np
from benchmark_polar_range_transfer import (
    depth_preserving_maps,
    fixed_maps,
    range_anchors,
)


class PolarRangeTransferTest(unittest.TestCase):
    def test_median_anchors_reject_one_setup_block_shift(self):
        basic = np.linspace(-0.2, 0.6, 100)
        expected = np.quantile(basic, [0.05, 0.95])
        actual = range_anchors([basic, basic + 1.8, basic])
        np.testing.assert_allclose(actual, expected)

    def test_mapping_preserves_held_and_over_range_changes(self):
        levels = np.repeat([-0.5, 1.5, 1.56, -0.44], 40)
        maps = fixed_maps([0.1, 0.7], 0.21, 0.4)
        for map_ in maps.values():
            y = map_(levels)
            self.assertLess(y.min(), 0)
            self.assertGreater(y.max(), 1)
            np.testing.assert_array_equal(np.ptp(y.reshape(4, 40), axis=1), 0)
            np.testing.assert_allclose((y[80] - y[40]) / 0.06, 1 / 0.84)
        self.assertAlmostEqual(maps["range gain with rest anchor"](0.21), 0.21)
        self.assertAlmostEqual(maps["range gain with normal center"](0.4), 0.5)

    def test_outer_gain_passes_full_depth_without_an_output_ceiling(self):
        mapping = depth_preserving_maps((0.2, 2.2), (0.1, 0.9))[
            "normal center with unit outer gain"
        ]
        x = np.arange(-2, 3.1, 0.05)
        y = mapping(x)
        self.assertLess(y[0], 0)
        self.assertGreater(y[-1], 1)
        self.assertAlmostEqual(mapping(1.46) - mapping(1.4), 0.06)
        self.assertAlmostEqual(mapping(-0.74) - mapping(-0.8), 0.06)
        self.assertGreaterEqual((np.diff(y) / np.diff(x)).min(), 0.8 - 1e-12)
        self.assertAlmostEqual(mapping(0.5), 0.5)
