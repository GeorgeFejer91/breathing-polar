import unittest

import numpy as np
from benchmark_emowear_nonlinear_transfer import (
    STATIC_COUNT,
    design,
    evaluate,
    fit,
)


class NonlinearTransferTests(unittest.TestCase):
    def setUp(self):
        high = np.linspace(-0.2, 1.2, 200)
        self.setup = np.column_stack((high, 0.4 + high * 0.8, 0.2 - high * 0.5))

    def test_on_path_levels_are_unclipped_and_gain_one_after_settling(self):
        height = np.repeat([-0.5, -0.44, 1.4, 1.46], 40)
        row = np.column_stack((height, 0.4 + height * 0.8, 0.2 - height * 0.5))
        fields = design(row, self.setup)
        weights = np.full(fields[0].shape[1], 1.5)
        scored, _guard = evaluate(height, fields, weights)
        np.testing.assert_allclose(
            scored.reshape(4, 40)[:, 5:], height.reshape(4, 40)[:, 5:]
        )

    def test_static_gain_is_positive_even_with_large_nonlinear_weights(self):
        height = np.linspace(-2, 3, 250)
        row = np.column_stack((height, np.ones(len(height)), np.full(len(height), 0.2)))
        fields = design(row, self.setup)
        weights = np.zeros(fields[0].shape[1])
        weights[:STATIC_COUNT] = np.linspace(-8, 13, STATIC_COUNT)
        estimate, guard = evaluate(height, fields, weights)
        self.assertLess(guard, 1.0)
        self.assertTrue(np.all(np.diff(estimate) >= 0.25 * np.diff(height) - 1e-12))

    def test_prefix_does_not_change_with_future_samples(self):
        rng = np.random.default_rng(42)
        rows = np.cumsum(rng.normal(0, 0.08, size=(240, 3)), axis=0)
        small = design(rows[:130], self.setup)
        large = design(rows, self.setup)
        weights = rng.normal(size=large[0].shape[1])
        a = evaluate(rows[:130, 0], small, weights)[0]
        b = evaluate(rows[:, 0], large, weights)[0]
        np.testing.assert_allclose(a, b[:130], atol=1e-12)

    def test_blanked_feedback_cannot_supply_the_setup_path(self):
        missing = self.setup.copy()
        missing[:, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "setup path needs finite"):
            design(self.setup, missing)

    def test_training_enforces_static_derivative_budget_without_limiting_motion_weights(
        self,
    ):
        target = np.r_[np.linspace(-2, 1, STATIC_COUNT), 5.0]
        weights = fit((np.eye(len(target)), target), "joint", 0.1)
        self.assertAlmostEqual(abs(weights[:STATIC_COUNT]).sum(), 0.75)
        self.assertLess(weights[0], 0)
        self.assertAlmostEqual(weights[-1], 5.0 / 1.1, places=6)
