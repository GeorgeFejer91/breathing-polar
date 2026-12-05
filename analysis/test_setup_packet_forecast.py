import unittest

import numpy as np
from benchmark_setup_packet_forecast import (
    HORIZONS,
    forecast,
    learn,
    packet_features,
    training_rows,
)


class SetupPacketForecastTest(unittest.TestCase):
    def test_training_cannot_see_samples_after_calibration(self):
        receipts = np.arange(60) * 0.36
        rows = np.arange(2160, dtype=float).reshape(60, 36) / 1000
        clean = packet_features(rows, receipts)
        changed = rows.copy()
        changed[45:] *= 10
        original = learn(rows, receipts, clean, 0, receipts[45], holds=False)
        revised = learn(
            changed,
            receipts,
            packet_features(changed, receipts),
            0,
            receipts[45],
            holds=False,
        )
        np.testing.assert_array_equal(original, revised)

    def test_training_omits_a_gap_across_any_packet_used_in_a_pair(self):
        receipts = np.arange(60) * 0.36
        receipts[25:] += 0.14
        valid = training_rows(receipts, 0, 100)
        self.assertIn(23, valid)
        self.assertIn(27, valid)
        self.assertFalse(np.isin(valid, [24, 25, 26]).any())

    def test_prediction_consumes_only_released_packets_and_preserves_static_headroom(
        self,
    ):
        receipts = np.arange(10) * 0.36
        packets = np.repeat(
            np.r_[np.full(5, 2.4), np.full(5, -1.6)][:, None], 36, axis=1
        )
        ticks = np.r_[0.8, 1.1, 1.5, 2.6, 3.0, 3.2, 4.1]
        weights = np.ones((8, len(HORIZONS)))
        result = forecast(packet_features(packets, receipts), receipts, ticks, weights)
        np.testing.assert_allclose(result[:3], 2.4)
        np.testing.assert_allclose(result[3:6], -1.6)
        self.assertTrue(np.isnan(result[-1]))
        replacement = packets.copy()
        replacement[5:] += 8.0
        altered = forecast(
            packet_features(replacement, receipts), receipts, ticks, weights
        )
        np.testing.assert_array_equal(result[:3], altered[:3])

    def test_interpolates_by_packet_age_and_limits_only_the_adjustment(self):
        features = np.array([[2.0, 0.10], [-3.0, -0.10]])
        receipts = np.array([0, 0.50])
        ticks = np.array([0, 0.06, 0.18, 0.40, 0.50, 0.56])
        weights = np.array([[0, 1, 2, 3]], dtype=float)
        np.testing.assert_allclose(
            forecast(features, receipts, ticks, weights),
            [2.0, 2.05, 2.15, 2.25, -3.0, -3.05],
        )
