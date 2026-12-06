import unittest

import numpy as np
from benchmark_polar_step_bounds import (
    best_correlation,
    closest_height,
    height_margin_needed,
    observed_constraints,
    quiet_bounds,
)
from scipy.sparse import csr_matrix


class PolarStepBoundsTest(unittest.TestCase):
    def test_positive_affine_shape_can_be_exact_even_with_height_error(self):
        belt = np.array([0.0, 0.4, 1.0, 0.2, -0.5, 0.1])
        center = 1.4 + 0.3 * belt
        bounds = observed_constraints(center[:, None] + [-0.05, 0.05])
        wave, bound = best_correlation(belt, *bounds)
        self.assertAlmostEqual(bound, 1, places=6)
        np.testing.assert_allclose(np.diff(wave), np.diff(center), atol=1e-7)
        self.assertGreater(np.mean(abs(closest_height(belt, *bounds) - belt)), 1.0)

    def test_a_constant_bank_cannot_follow_a_sloping_reference(self):
        belt = np.linspace(0.0, 1.0, 40)
        bank = np.tile([0.0, 1.0], (len(belt), 1))
        bounds = observed_constraints(bank)
        wave, bound = best_correlation(belt, *bounds)
        self.assertIsNone(wave)
        self.assertLess(bound, 1e-6)
        height = closest_height(belt, *bounds)
        np.testing.assert_allclose(height, 0.5, atol=1e-7)
        self.assertFalse(quiet_bounds(bank, belt)["possibly_close_and_steady"])

    def test_step_expansion_cannot_invent_motion_at_an_exact_hold(self):
        bank = np.tile([1.35, 1.45], (40, 1))
        belt = np.full(len(bank), 1.41)
        movement = observed_constraints(bank, expansion=2)
        np.testing.assert_allclose(closest_height(belt, *movement), belt, atol=1e-7)
        result = quiet_bounds(bank, belt)
        self.assertTrue(result["verified_close_and_steady"])
        self.assertLess(result["min_mae_with_full_width_limit"], 1e-8)

    def test_quiet_check_preserves_percentile_trimming_and_interpolation(self):
        belt = np.full(40, 0.5)
        observed = belt.copy()
        observed[-3:] = [0.58, 0.9, 0.94]
        result = quiet_bounds(observed[:, None], belt)
        self.assertFalse(result["verified_close_and_steady"])
        self.assertTrue(result["passes_percentile_check"])
        observed[-3] = 0.60
        result = quiet_bounds(observed[:, None], belt)
        self.assertFalse(result["passes_percentile_check"])

    def test_expanded_height_range_does_not_relax_changes(self):
        bounds = observed_constraints(np.tile([0.4, 0.6], (2, 1)))
        lower = csr_matrix([[-1.0, 0.0], [0.0, -1.0]])
        self.assertAlmostEqual(height_margin_needed(*bounds, lower, [-1.0, -1.0]), 0.4)
        change = csr_matrix([[1.0, -1.0]])
        self.assertIsNone(height_margin_needed(*bounds, change, [-0.1]))
