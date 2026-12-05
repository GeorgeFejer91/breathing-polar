import unittest

import numpy as np
from benchmark_paired_local_trend import ahead_levels, observe
from benchmark_paired_rotor_geometry import setup


class PairedLocalTrendTest(unittest.TestCase):
    def test_only_agreeing_changes_above_noise_advance_the_measured_level(self):
        high = ahead_levels([1.62, 1.65, 1.70], 0.030)
        low = ahead_levels([-0.62, -0.65, -0.70], 0.030)
        self.assertAlmostEqual(high[0], 1.70)
        self.assertAlmostEqual(high[3], 1.70 + (0.03 - 0.008) * 4)
        self.assertGreater(ahead_levels([0.50, 0.504, 0.508], 0.030)[-1], 0.508)
        np.testing.assert_allclose(low, 1 - high)
        for levels in (
            [0.7, 0.699, 0.698],
            [0.85, 0.9, 0.87],
            [0.8, 0.84, 0.84],
            [np.nan, 0.84, 0.85],
        ):
            np.testing.assert_array_equal(ahead_levels(levels, 0.030), levels[-1])

    def test_no_future_samples_and_no_feedback_after_fresh_support_is_lost(self):
        travel = np.full(250, 12.0)
        apparent = np.tile([1000.0, 0.0, 0.0], (len(travel), 1))
        stopped = np.r_[np.zeros(12), np.full(32, np.nan)]
        time, original = observe(travel, apparent, 0, 0, (None, stopped), 0, setup(20))
        travel[80:] = -12.0
        _, changed = observe(travel, apparent, 0, 0, (None, stopped), 0, setup(20))
        np.testing.assert_array_equal(original[time < 1.6], changed[time < 1.6])
        visible = (time >= 0.75) & (time < 1.6)
        np.testing.assert_allclose(original[visible], 12.0, atol=0.03)
        self.assertTrue(np.isnan(changed[time >= 3]).all())
