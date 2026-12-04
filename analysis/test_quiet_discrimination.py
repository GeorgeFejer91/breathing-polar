import unittest

import numpy as np
from benchmark_quiet_discrimination import (
    METHODS,
    classify_reference,
    decision_threshold,
    features,
    oracle_mixture,
)
from benchmark_quiet_packet_band import minimum_width_trace, quantile_width


class QuietDiscriminationTest(unittest.TestCase):
    def test_feature_clock_and_height_invariance(self):
        x = np.arange(120, dtype=float).reshape(1, 40, 3) / 30
        expected = features(x, 20)
        changed_earlier = x.copy()
        changed_earlier[:, :20] = -9
        shifted = x + np.array([4.0, -0.5, 0.3])
        for name in METHODS:
            np.testing.assert_array_equal(
                features(changed_earlier, 20)[name], expected[name]
            )
            np.testing.assert_allclose(
                features(shifted, 20)[name], expected[name], atol=1e-14
            )

    def test_labels_and_donor_threshold_preserve_small_moves(self):
        t = np.linspace(0, 1, 40)
        belt = np.array([np.repeat(0.7, 40), 0.2 + 0.12 * t, 0.3 - 0.18 * t, 0.4 + t])
        valid, quiet = classify_reference(belt)
        np.testing.assert_array_equal(valid, [True, True, True, False])
        np.testing.assert_array_equal(quiet, [True, False, False, False])
        pred = np.r_[np.arange(20), [25, 30]]
        quiet = pred > 20
        threshold = decision_threshold(pred, quiet)
        self.assertEqual(((pred >= threshold) & ~quiet).sum(), 2)

    def test_flexible_mix_cannot_escape_its_output_intervals(self):
        static = np.linspace(0, 1, 40)
        full = -static
        # A constant mixture cannot follow the stable center if the distance
        # between the positive and negative endpoint varies across the block.
        full[20:] *= 2
        lo, hi = np.minimum(static, full), np.maximum(static, full)
        trace, _ = minimum_width_trace(lo, hi)
        self.assertTrue(((trace >= lo) & (trace <= hi)).all())
        self.assertEqual(quantile_width(trace), 0.0)
        result = oracle_mixture(
            [
                {
                    "quiet_samples": np.column_stack((full, static))[None],
                    "quiet_reference": np.ones((1, 40)),
                }
            ]
        )
        self.assertEqual(result["current_pass"], 0)
        self.assertEqual(result["direct_pass"], 0)
        self.assertEqual(result["best_per_tick_pass"], 1)
        self.assertAlmostEqual(result["best_per_tick_median_height_mae"], 0.5)


if __name__ == "__main__":
    unittest.main()
