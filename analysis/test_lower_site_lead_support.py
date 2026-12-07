import unittest

import numpy as np
from benchmark_lower_site_lead_support import (
    array_bank,
    confirmed_corrections,
    hold_challenge,
)
from polar_voluntary_tracker import ThreeLevelCalibration


class LeadSupportTests(unittest.TestCase):
    def test_disagreeing_stationary_and_unavailable_packets_do_not_predict(self):
        lead = np.array([0.2, 0.2, -0.2, 0.2, np.nan, -0.2])
        step = np.array([0.02, -0.02, -0.03, 0.0, 0.06, 0.0])
        direction, bounded = confirmed_corrections(lead, step, np.full(len(lead), 0.3))
        np.testing.assert_allclose(direction, [0.2, 0, -0.2, 0, np.nan, 0])
        np.testing.assert_allclose(bounded, [0.1, 0, -0.15, 0, np.nan, 0])

    def test_over_range_levels_keep_their_height_and_small_adjustments(self):
        scores = hold_challenge()
        for result in scores.values():
            self.assertLess(result["fourth_second_p95"], 0.03)
            self.assertGreater(result["minimum_adjustment_gain"], 0.85)
            self.assertGreater(result["high_settled"], 1.0)
            self.assertLess(result["low_settled"], 0.0)

    def test_future_packet_motion_cannot_change_earlier_output(self):
        model = ThreeLevelCalibration((1, 0, 0), (0, 1, 0), -0.02, 0.02)
        stamps = np.arange(10) * 0.18
        ticks = np.arange(17) * 0.1
        angle = np.linspace(-0.02, 0.03, len(stamps))
        mean = np.column_stack((np.cos(angle), np.sin(angle), np.zeros_like(angle)))
        half = mean + [0, 0.002, 0]
        prefix = stamps < 0.9
        prior_ticks = ticks < stamps[~prefix][0]
        expected = array_bank(
            model, ticks[prior_ticks], stamps[prefix], mean[prefix], half[prefix]
        )
        mean[~prefix, 1] = -0.1
        half[~prefix, 1] = -0.11
        actual = array_bank(model, ticks, stamps, mean, half)
        np.testing.assert_array_equal(actual[prior_ticks], expected)


if __name__ == "__main__":
    unittest.main()
