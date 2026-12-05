import unittest

import numpy as np
from benchmark_monotone_control import monotone_fit, polar_setup_curve, positive_r_bound


class MonotoneControlTest(unittest.TestCase):
    def test_equal_input_has_one_fitted_height(self):
        measured = np.array([0.0, 0.0, 1.0, 1.0])
        reference = np.array([0.0, 2.0, 2.0, 4.0])
        fitted = monotone_fit(measured, reference)
        np.testing.assert_array_equal(fitted, [1, 1, 3, 3])
        self.assertAlmostEqual(positive_r_bound(reference, fitted), np.sqrt(0.5))

    def test_minimum_slope_keeps_input_steps_visible(self):
        measured = np.array([0.0, 0.1, 0.2])
        fitted = monotone_fit(measured, np.array([3, 2, 1]), minimum_slope=0.25)
        np.testing.assert_allclose(np.diff(fitted), 0.025)

    def test_setup_curve_stays_increasing_and_extends_outside_setup(self):
        setup = np.linspace(0, 1, 100) ** 2
        values = np.linspace(-2, 3, 501)
        shaped = polar_setup_curve(setup, values, 1)
        self.assertTrue(np.all(np.diff(shaped) > 0))
        np.testing.assert_array_equal(shaped[[0, -1]], values[[0, -1]])
        self.assertTrue(np.any(shaped != values))
