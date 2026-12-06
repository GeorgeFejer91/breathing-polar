import unittest

import numpy as np
from benchmark_optical_depth_packet import (
    HZ,
    SETUP_END,
    SETUP_START,
    SHIFTS,
    choose_offset,
    latest,
    virtual_polar,
)


class OpticalDepthPacketTests(unittest.TestCase):
    def test_latest_uses_only_arrived_observations_and_expires(self):
        readings = latest(
            np.array([0.11, 0.17, 0.50]),
            np.array([1.0, 2.0, 3.0]),
            np.array([0.10, 0.11, 0.16, 0.17, 0.41, 0.43, 0.50]),
        )
        np.testing.assert_array_equal(readings, [np.nan, 1, 1, 2, 2, np.nan, 3])

    def test_future_signal_does_not_change_frozen_early_offset(self):
        ticks = np.arange(100 * HZ) / HZ
        setup = (ticks >= SETUP_START) & (ticks < SETUP_END)
        depth = np.sin(0.7 * ticks + 0.017 * ticks**2)
        query = ticks[None, :] + SHIFTS[:, None] - 0.8
        reference = np.sin(0.7 * query + 0.017 * query**2)
        first = choose_offset(reference, depth, setup)
        self.assertEqual(SHIFTS[first[0]], 0.8)
        np.testing.assert_allclose(first[1], 1)
        reference[:, ticks >= SETUP_END] = 99
        depth[ticks >= SETUP_END] = 0
        self.assertEqual(first, choose_offset(reference, depth, setup))

    def test_virtual_packets_preserve_a_high_hold_and_have_causal_delivery(self):
        ticks = np.arange(90 * HZ) / HZ
        setup = (ticks >= SETUP_START) & (ticks < SETUP_END)
        depth = np.where(ticks >= 60.1, 7.0, 3 * np.sin(ticks))
        take = ~((ticks >= 71) & (ticks < 72))
        output = dict(virtual_polar(ticks[take], depth[take], ticks, setup))
        prefix = ticks < 64
        future_changed = np.where(prefix, depth, -7)
        changed = dict(virtual_polar(ticks[take], future_changed[take], ticks, setup))
        for name, levels in output.items():
            np.testing.assert_array_equal(levels[prefix], changed[name][prefix])
            self.assertTrue(np.all(levels[(ticks >= 61) & (ticks <= 66)] > 1))
            self.assertEqual(np.ptp(levels[(ticks >= 61) & (ticks <= 66)]), 0)
            self.assertTrue(np.isnan(levels[(ticks >= 71.3) & (ticks < 72)]).all())
        self.assertTrue(np.isfinite(output["100 ms Polar packets"][1]))
        self.assertTrue(np.isnan(output["360 ms Polar packets"][1]))


if __name__ == "__main__":
    unittest.main()
