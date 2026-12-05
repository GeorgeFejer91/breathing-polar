import unittest

import numpy as np
from benchmark_linkage_packets import packet_outputs


class LinkagePacketsTest(unittest.TestCase):
    def test_short_trend_help_requires_consistent_motion_and_clears_on_hold(self):
        rise = np.linspace(-3, 5, 400)
        travel = np.r_[rise, np.full(400, 5.0)]
        ticks, levels = packet_outputs(travel, (-2, 0, 2), 200, 36, 0)
        moving = (ticks >= 1) & (ticks < 4)
        self.assertTrue(np.all(levels[moving, 3] > levels[moving, 2]))
        hold = ticks >= 4.5
        np.testing.assert_array_equal(levels[hold, 3], levels[hold, 2])

    def test_200_hz_readouts_wait_for_complete_packets_and_ignore_future_samples(self):
        travel = np.linspace(-2, 2, 300)
        ticks, levels = packet_outputs(travel, (-2, 0, 2), 200, 36, 0)
        self.assertTrue(np.isnan(levels[ticks < 0.355]).all())
        self.assertTrue(np.isfinite(levels[ticks >= 0.4]).all())
        altered = travel.copy()
        altered[150:] -= 7
        _, changed = packet_outputs(altered, (-2, 0, 2), 200, 36, 0)
        np.testing.assert_array_equal(levels[ticks < 1.5], changed[ticks < 1.5])

    def test_static_over_range_levels_settle_for_every_packet_phase(self):
        travel = np.repeat([-4.0, 4.0, 4.25, -4.5], 400)
        for offset in (0, 12, 24):
            ticks, levels = packet_outputs(travel, (-2, 0, 2), 200, 36, offset)
            for i, position in enumerate((-4.0, 4.0, 4.25, -4.5)):
                last = levels[(ticks >= 4 * i + 3) & (ticks < 4 * (i + 1))]
                expected = 0.5 + position / 4
                np.testing.assert_allclose(last, expected, atol=0.005)
                self.assertLess(float(np.ptp(last, axis=0).max()), 1e-6)


if __name__ == "__main__":
    unittest.main()
