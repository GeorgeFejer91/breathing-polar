import unittest

import numpy as np
from benchmark_trailing_trend_filter import SETTINGS, trailing_filter


class TrailingTrendFilterTest(unittest.TestCase):
    def test_constant_and_linear_inputs_keep_their_height(self):
        for order, count, penalty in SETTINGS:
            for value in (-1.5, 2.4):
                level = np.full(24, value)
                np.testing.assert_array_equal(
                    trailing_filter(level, order, count, penalty), level
                )
            if order == 2:
                ramp = -1.5 + 0.25 * np.arange(24)
                np.testing.assert_allclose(
                    trailing_filter(ramp, order, count, penalty), ramp, atol=1e-12
                )

    def test_causal_endpoint_correction_remains_bounded_and_restarts_after_a_gap(self):
        values = np.r_[np.linspace(-1, 2, 15), 2.3, 1.7, 2.0, np.nan, np.full(14, -2.0)]
        for order, count, penalty in SETTINGS:
            measured = trailing_filter(values, order, count, penalty)
            prefix = trailing_filter(values[:16], order, count, penalty)
            np.testing.assert_array_equal(prefix, measured[:16])
            self.assertLessEqual(np.nanmax(abs(measured - values)), penalty + 1e-12)
            self.assertTrue(np.isnan(measured[18]))
            np.testing.assert_array_equal(measured[19:], values[19:])
