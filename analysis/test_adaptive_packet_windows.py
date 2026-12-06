import unittest

import numpy as np
from benchmark_adaptive_packet_windows import (
    NAMES,
    packet_filters,
    widest_agreeing_window,
)


class AdaptivePacketWindowsTests(unittest.TestCase):
    def test_nested_fits_use_uncertainty_of_the_difference(self):
        covariance = np.array([[1.0, 0.9], [0.9, 1.0]])
        weights = np.array([[[0.0, 1.0], [0.5, 0.5]]])
        selected = widest_agreeing_window(
            np.array([[0.0, 0.4]]), weights, covariance, 1.0
        )
        # The difference has SD sqrt(0.05), so 1 SD is too small and 2 SD is enough.
        np.testing.assert_array_equal(selected, [[0, 1, 1]])

    def test_clean_hold_levels_are_uncapped_and_ramps_keep_their_height(self):
        packet_time = np.arange(60) * 0.36
        values = np.interp(
            packet_time, [0, 3.6, 6, 10, 13, 16, 23], [-2, -2, 2.4, 2.4, -2, -2, -1.94]
        )
        indices = np.arange(len(values))
        estimated, choices = packet_filters(
            values, indices, packet_time, np.eye(8), 0.0
        )
        for section in (slice(7, 10), slice(25, 28), slice(44, 45)):
            np.testing.assert_allclose(
                estimated[section] - values[section, None], 0, atol=1e-12
            )
        self.assertTrue(np.all(choices[25:28] == 8))
        line = NAMES.index("adaptive line, 2 SD")
        # A linear ramp is reproduced even after the history exceeds the minimum window.
        np.testing.assert_allclose(estimated[13:16, line], values[13:16], atol=1e-12)

    def test_prefix_is_unchanged_and_missing_packet_restarts_the_fit(self):
        packet_time = np.arange(29) * 0.36
        received = np.r_[np.arange(12), np.arange(14, 29)]
        measurement = np.sin(packet_time[received])
        packet_ids = np.repeat(received, 4)
        ticks = np.repeat(measurement, 4)
        full, _ = packet_filters(ticks, packet_ids, packet_time, np.eye(8), 0.04**2)
        cutoff = 52
        short, _ = packet_filters(
            ticks[:cutoff], packet_ids[:cutoff], packet_time[:16], np.eye(8), 0.04**2
        )
        np.testing.assert_allclose(short, full[:cutoff], rtol=0, atol=1e-12)
        np.testing.assert_allclose(full[48:56] - ticks[48:56, None], 0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
