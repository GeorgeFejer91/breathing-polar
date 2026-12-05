import unittest

import numpy as np
from benchmark_vibration_lead_only import (
    decompose,
    fit_lead,
    lead_adjustment,
    packet_velocity,
)


class VibrationLeadOnlyTest(unittest.TestCase):
    def test_vibration_cannot_move_a_constant_level_and_range_stays_open(self):
        level = np.array([-1.8, -1.6, 2.4, 2.6])
        lead = np.array([-9.0, 0.06, 0.3, 10.0])
        np.testing.assert_array_equal(level + lead_adjustment(np.zeros(4), lead), level)
        np.testing.assert_allclose(
            lead_adjustment(np.array([2.0, -2.0, 0.4, -2.0]), lead),
            [0, -0.12, 0.12, -0.25],
        )

    def test_velocity_uses_only_the_previous_packet_and_resets_after_a_gap(self):
        time = np.array([0, 0.36, 0.72, 1.8, 2.16])
        levels = np.array([0.3, 0.48, 0.43, 1.41, 1.77])
        expected = [0, 0.5, -0.05 / 0.36, 0, 1]
        np.testing.assert_allclose(packet_velocity(time, levels), expected, atol=1e-12)
        np.testing.assert_array_equal(
            packet_velocity(time[:4], levels[:4]), packet_velocity(time, levels)[:4]
        )

    def test_fit_with_no_vibration_covariates_recovers_a_constant_lead(self):
        clock = np.arange(200) / 10
        x = clock * 0.3
        base, weights = fit_lead(x, np.full(200, 0.3), np.zeros((200, 6)))
        self.assertAlmostEqual(base, 0.3)
        self.assertAlmostEqual(weights[0], 0.3)
        np.testing.assert_array_equal(weights[1:], np.zeros(6))

    def test_error_partition_recovers_approximate_lag_and_accounts_for_all_error(self):
        t = np.arange(401) / 10
        truth = 0.5 + 0.4 * np.sin(2 * np.pi * t / 10)
        late = 0.12 + 0.8 * (0.5 + 0.4 * np.sin(2 * np.pi * (t - 0.3) / 10))
        scores = decompose(truth, late[:, None])
        self.assertAlmostEqual(scores["bias_spans"][0], 0.02, places=2)
        self.assertAlmostEqual(scores["delay_like_s"][0], 0.24, places=2)
        self.assertAlmostEqual(
            sum(
                scores[k][0]
                for k in ("offset", "level_gain", "delay_like", "remaining")
            ),
            scores["mse"][0],
        )
