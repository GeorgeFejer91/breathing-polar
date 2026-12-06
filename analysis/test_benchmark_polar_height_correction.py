import unittest

import numpy as np
from benchmark_polar_height_correction import (
    fit_nuisance,
    path_residual,
    simulation,
    trailing_features,
)


class HeightCorrectionTests(unittest.TestCase):
    def test_setup_path_extrapolates_to_held_levels_beyond_setup(self):
        height = np.linspace(0.0, 1.0, 30)
        weights = np.array([0.6, -0.5])
        setup = np.column_stack((height, height[:, None] * weights + [0.2, 1.0]))
        high, low = np.array([1.4, -0.4])
        held = np.repeat([high, low], 40)
        scan = np.column_stack((held, held[:, None] * weights + [0.2, 1.0]))
        residual, slope = path_residual(setup, scan)
        np.testing.assert_allclose(residual, 0, atol=1e-12)
        np.testing.assert_allclose(slope, weights)

    def test_joint_fit_removes_both_disturbances_and_limits_height_slope(self):
        disturbance = np.random.default_rng(42).normal(size=(200, 2))
        weights = np.array([0.65, -0.3])
        measured = disturbance @ weights
        records = [np.column_stack((measured, disturbance))]
        fitted = fit_nuisance(records, np.zeros(2), 0.0)
        np.testing.assert_allclose(fitted, weights, atol=1e-12)
        fitted = fit_nuisance(records, np.array([-4.0, 4.0]), 0.0)
        self.assertAlmostEqual(1.0 + fitted @ [-4.0, 4.0], 0.25)

    def test_history_is_causal_and_does_not_cross_missing_packets(self):
        values = np.array([[1.0], [3.0], [5.0], [np.nan], [11.0], [13.0]])
        np.testing.assert_allclose(
            trailing_features(values, 2)[:, 0], [1, 2, 4, np.nan, 11, 12]
        )
        future = values.copy()
        future[2:] = 400
        np.testing.assert_allclose(
            trailing_features(values, 3)[:2], trailing_features(future, 3)[:2]
        )

    def test_synthetic_four_second_holds_keep_small_steps_at_both_ends(self):
        result = simulation()
        self.assertGreater(result["measured_mae"], 0.05)
        self.assertLess(result["settled_max_error"], 1e-12)
        self.assertLess(result["settled_max_drift"], 1e-12)
        np.testing.assert_allclose(
            np.asarray(result["settled_height"])[[1, 4]]
            - np.asarray(result["settled_height"])[[0, 3]],
            [0.06, -0.06],
        )


if __name__ == "__main__":
    unittest.main()
