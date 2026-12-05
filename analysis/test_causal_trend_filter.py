import unittest

import numpy as np
from benchmark_causal_trend_filter import packet_endpoint, trend_endpoint


class CausalTrendFilterTest(unittest.TestCase):
    def test_slope_penalty_preserves_steady_levels_and_linear_ramps(self):
        for values in (np.full(30, 2.4), np.full(30, -0.8), np.arange(30) / 8 - 1):
            for robust in (False, True):
                np.testing.assert_allclose(
                    trend_endpoint(values, 9, 2, 16, robust), values, atol=1e-12
                )

    def test_filter_cannot_see_a_future_step(self):
        prefix = np.linspace(-1, 1, 30)
        result = trend_endpoint(np.r_[prefix, np.full(30, 3.0)], 9, 2, 16, True)
        np.testing.assert_allclose(result[:30], trend_endpoint(prefix, 9, 2, 16, True))

    def test_filter_restarts_on_missing_values(self):
        values = np.r_[np.ones(16), np.nan, np.full(16, 2.0)]
        result = trend_endpoint(values, 9, 2, 16, True)
        np.testing.assert_array_equal(result, values)

    def test_packet_fit_counts_each_received_value_once(self):
        levels = np.array([0.0, 0.3, 0.4, 0.25, 1.4])
        copies = [3, 4, 3, 4, 3]
        updated = np.r_[True, np.diff(np.repeat(np.arange(len(levels)), copies)) != 0]

        def filter_observed(values):
            return trend_endpoint(values, 3, 2, 2)

        expected = np.repeat(filter_observed(levels), copies)
        actual = packet_endpoint(np.repeat(levels, copies), updated, filter_observed)
        np.testing.assert_allclose(actual, expected)
