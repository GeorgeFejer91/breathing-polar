import unittest

import numpy as np
from benchmark_cue_control import pace_basis
from benchmark_feedback_span import (
    AFFINE_SUBSTITUTES,
    BANK,
    ROUNDING,
    affine_check,
    spectrum,
    summarize,
)


class FeedbackSpanTest(unittest.TestCase):
    def test_polar_only_substitutes_use_one_affine_map_for_every_sample(self):
        x = np.random.default_rng(42).normal(size=(100, len(BANK)))
        for name, sources in AFFINE_SUBSTITUTES.items():
            idx = [BANK.index(s) for s in sources]
            x[:, BANK.index(name)] = x[:, idx] @ np.arange(1.0, len(idx) + 1) + 0.23
        self.assertLess(max(affine_check(x).values()), 1e-12)
        x[0, BANK.index("control_stage_cue")] += 0.2
        self.assertGreater(affine_check(x)["control_stage_cue"], 0.1)

    def test_exact_projection_and_signed_weights_with_free_intercept(self):
        rng = np.random.default_rng(42)
        q, _ = np.linalg.qr(np.column_stack((np.ones(100), rng.normal(size=(100, 3)))))
        a, b, noise = q[:, 1:].T
        x = np.column_stack((a, b, 2 * b - 4))
        y = 8 - 0.6 * a + 0.8 * noise
        score, _, weights = spectrum(x, y)
        self.assertEqual(score[ROUNDING]["rank"], 2)
        self.assertAlmostEqual(score[ROUNDING]["r"], 0.6)
        self.assertAlmostEqual(np.corrcoef(x @ weights, y)[0, 1], 0.6)
        self.assertLess(weights[0], 0)

    def test_quantization_can_add_a_spurious_direction_and_a_perfect_loose_fit(self):
        x = np.linspace(-1, 1, 400) + np.random.default_rng(52).normal(0, 0.01, 400)
        exact = np.column_stack((x, 0.8147 * x + 0.17))
        rounded = exact.round(6)
        u, _, _ = np.linalg.svd(rounded - rounded.mean(0), full_matrices=False)
        # An adversarial reference aligned exactly with a direction created by rounding.
        y = u[:, 1]
        a, _, _ = spectrum(exact, y)
        b, _, _ = spectrum(rounded, y)
        self.assertEqual(a[ROUNDING]["rank"], 1)
        self.assertEqual(b[ROUNDING]["rank"], 1)
        self.assertLess(b[ROUNDING]["r"], 1e-8)
        self.assertAlmostEqual(b["1e-12"]["r"], 1.0)
        self.assertEqual(b["1e-12"]["rank"], 2)

    def test_residual_keeps_only_information_beyond_paced_sine_and_cosine(self):
        t = np.arange(400) / 10
        design = pace_basis(t)
        q, _ = np.linalg.qr(
            np.column_stack((design, np.random.default_rng(41).normal(size=(400, 2))))
        )
        a, b = q[:, 3:].T
        signals = np.column_stack((3 * design[:, 1] + a, design[:, 2]))
        y = 2 * design[:, 1] + 0.5 * a + np.sqrt(0.75) * b
        raw, _, _ = spectrum(signals, y)
        residual, _, _ = spectrum(signals, y, seconds=t)
        self.assertGreater(raw[ROUNDING]["r"], 0.99)
        self.assertAlmostEqual(residual[ROUNDING]["r"], 0.5)
        self.assertEqual(residual[ROUNDING]["rank"], 1)
        with self.assertRaisesRegex(ValueError, "matching chronological"):
            spectrum(signals, y, seconds=t[::-1])

    def test_scores_weight_conditions_equally_and_do_not_count_rounded_up_hits(self):
        rows = [
            {
                "pilot": 1,
                "condition": condition,
                "test": {ROUNDING: {"r": r, "rank": 2}},
            }
            for condition, r in (
                ("normal", 0.8999),
                ("normal", 0.901),
                ("shallow", 0.6),
            )
        ]
        group = summarize(rows, "test")
        self.assertEqual(group["at_090"], 1)
        self.assertAlmostEqual(group["r"], (0.90045 + 0.6) / 2)


if __name__ == "__main__":
    unittest.main()
