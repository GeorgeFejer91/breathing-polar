import unittest

import numpy as np
from benchmark_irregular_linkage_limits import breath_scores, shifted_static_bound


class IrregularLinkageLimitsTest(unittest.TestCase):
    def test_timing_bound_recovers_a_shift_without_changing_the_runtime_signal(self):
        rng = np.random.default_rng(42)
        reference = rng.uniform(-1, 1, 120)
        estimate = np.roll(reference, 3) ** 3
        result = shifted_static_bound(reference, estimate)
        self.assertLess(result["same_time_r"], 0.5)
        self.assertAlmostEqual(result["shifted_r"], 1.0)
        self.assertEqual(result["shift_s"], 0.3)

    def test_breath_scores_keep_missing_and_flat_predictions_in_the_denominator(self):
        clock = np.arange(11) / 10
        reference = np.array([0, 0.1, 0.2, 0.4, 0.5, 0, 0.3, 0.5, 0.8, 0.4, 0])
        estimate = np.r_[np.zeros(6), np.full(5, np.nan)]
        rows = breath_scores(clock, reference, estimate, ((0, 4, 5), (5, 8, 10)))
        self.assertEqual(len(rows), 2)
        self.assertTrue(rows[0]["covered"])
        self.assertEqual(rows[0]["rise_gain"], 0)
        self.assertIsNone(rows[0]["r"])
        self.assertFalse(rows[1]["covered"])
        self.assertIsNone(rows[1]["rise_gain"])
