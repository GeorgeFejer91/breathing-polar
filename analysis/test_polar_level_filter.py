import unittest

import numpy as np
from polar_level_filter import LEVEL_NOISE, level_filter, level_variance, packet_jitter


class PolarLevelFilterTests(unittest.TestCase):
    def test_jitter_does_not_count_a_linear_packet_trend_as_noise(self):
        clean = np.arange(36)[:, None] * np.array([3, -2, 1]) + [50, 0, 1000]
        noisy = clean + (-1) ** np.arange(36)[:, None] * [4, 3, 0]
        levels = packet_jitter(np.stack((clean, noisy)))
        self.assertAlmostEqual(levels[0], 0)
        self.assertGreater(levels[1], 4.9)

    def test_states_at_constant_wearer_levels_stay_beyond_setup(self):
        series = np.repeat([1.7, -2.4], 150)
        quality = level_variance(np.full(len(series), 19), 2)
        self.assertGreaterEqual(quality[0], LEVEL_NOISE**2)
        wave = level_filter(series, quality, acceleration_sd=4)
        np.testing.assert_array_equal(wave[:150], series[:150])
        np.testing.assert_allclose(wave[-10:], series[-10:], atol=1e-8, rtol=0)

    def test_causal_prefix_and_reset_after_gaps(self):
        series = np.r_[np.sin(np.arange(20) / 5), np.nan, 2.8, 2.8]
        quality = level_variance(np.arange(len(series)), 2.0)
        output = level_filter(series, quality, acceleration_sd=4)
        np.testing.assert_array_equal(
            output[:10], level_filter(series[:10], quality[:10], acceleration_sd=4)
        )
        self.assertTrue(np.isnan(output[20]))
        np.testing.assert_array_equal(output[21:], series[21:])


if __name__ == "__main__":
    unittest.main()
