import unittest

import numpy as np
from benchmark_bounded_timing_filter import LAGS, SETTINGS, apply_filter, design


class BoundedTimingFilterTest(unittest.TestCase):
    def test_step_allowance_and_steady_levels_outside_setup(self):
        holds = 20
        for delay, limit in SETTINGS:
            weights = design(delay, limit)
            for low, high in ((-1.4, 3.0), (3.0, -1.4)):
                with self.subTest(delay=delay, limit=limit, initial=low):
                    x = np.r_[np.full(holds, low), np.full(holds, high)]
                    y = apply_filter(x, weights)
                    normalized = (y[holds:] - low) / (high - low)
                    self.assertTrue(np.all(normalized >= 1 - 1e-12))
                    self.assertLessEqual(normalized.max(), 1 + limit + 1e-12)
                    np.testing.assert_array_equal(y[:holds], x[:holds])
                    np.testing.assert_array_equal(
                        y[holds + max(LAGS) :], x[holds + max(LAGS) :]
                    )

    def test_uses_only_arrived_levels_and_resets_history_at_a_blank(self):
        weights = design(*SETTINGS[-1])
        first = np.array([0.0, 0.25, 0.50, 0.75, 1.0, np.nan, -2.0])
        two_runs = np.r_[first, -2.0, -2.0, -2.0, -2.0]
        short = apply_filter(first, weights)
        longer = apply_filter(two_runs, weights)
        np.testing.assert_array_equal(short, longer[: len(first)])
        self.assertTrue(np.isnan(longer[5]))
        np.testing.assert_array_equal(longer[6:], -2.0)
