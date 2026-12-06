import unittest

import numpy as np
from benchmark_polar_directional_path import LateralPath, branch_fraction
from benchmark_polar_inverse_path import recover_height


class PolarInversePathTest(unittest.TestCase):
    def test_inverts_known_oblique_motion_with_sustained_small_reversals(self):
        path = LateralPath(0.5, 0.4, 0.12, -0.02, 0.25, 0.096, 0)
        h = np.r_[
            np.linspace(0.5, 1.4, 30),
            np.full(40, 1.4),
            np.full(40, 1.34),
            np.full(40, -0.3),
        ]
        nuisance = 0.25 * np.sin(np.arange(len(h)) / 9)
        coupling = 0.5
        measured_side = path.expected(h, branch_fraction(h, path.width)) + nuisance
        measured_height = h + coupling * nuisance
        observed = recover_height(measured_height, measured_side, path, coupling)
        np.testing.assert_allclose(observed, h, atol=1e-12)
        np.testing.assert_allclose(observed[70:110], 1.34, atol=1e-12)

    def test_future_and_prior_gap_values_cannot_change_existing_recovery(self):
        rng = np.random.default_rng(42)
        h, side = rng.normal(size=(2, 101))
        h[50] = np.nan
        path = LateralPath(0.5, 0.4, 0.24, 0.04, -0.18, 0.08, 0)
        result = recover_height(h, side, path, -0.4)
        np.testing.assert_array_equal(
            result[:50], recover_height(h[:50], side[:50], path, -0.4)
        )
        self.assertTrue(np.isnan(result[50]))
        np.testing.assert_array_equal(
            result[51:], recover_height(h[51:], side[51:], path, -0.4)
        )

    def test_rejects_noninvertible_settings(self):
        path = LateralPath(0.5, 0.4, 0.1, 0.0, 0.5, 0.7, 0)
        with self.assertRaises(ValueError):
            recover_height(np.array([0.0]), np.array([0.0]), path, 1.0)
