import unittest

import numpy as np
from benchmark_geometric_vibration import (
    ambiguity_example,
    estimate_tail,
    principal_axis,
    recover_samples,
    simulate,
)


class GeometricVibrationTest(unittest.TestCase):
    def test_exact_intersection_on_either_radial_side(self):
        angles = np.radians([-11, 12])
        gravity = np.column_stack((np.sin(angles), np.zeros(2), np.cos(angles)))
        direction = np.array([[0.6, 0, 0.8], [-0.6, 0, -0.8]])
        samples = (
            gravity[:, None, :]
            + np.array([-0.025, 0.03])[None, :, None] * direction[:, None, :]
        )
        result = recover_samples(samples, direction, np.ones(2), 1.0, radial_floor=0)
        np.testing.assert_allclose(
            result, np.repeat(gravity[:, None], 2, axis=1), atol=1e-12
        )

    def test_tangent_and_isotropic_noise_keep_the_measured_samples(self):
        tangent = np.array([[1.0, 0, 0]])
        measured = np.array([[[0.02, 0, 1.0], [-0.02, 0, 1.0]]])
        np.testing.assert_array_equal(
            recover_samples(measured, tangent, np.ones(1), 1.0), measured
        )
        _, confidence = principal_axis(np.eye(3)[None] * 0.002)
        self.assertEqual(confidence[0], 0)

    def test_missing_vibration_preserves_an_over_range_level(self):
        xyz = np.repeat([[[0.1, 0, np.sqrt(0.99)]]], 36, axis=1)
        result = estimate_tail(xyz, np.zeros((1, 3, 3)), 1.0, "individual samples")
        np.testing.assert_allclose(result, xyz[:, 0], atol=1e-14)
        self.assertEqual(simulate(None)["individual samples"]["worst_hold_width"], 0)

    def test_full_packets_can_be_identical_at_different_true_levels(self):
        result = ambiguity_example()
        self.assertEqual(result["max_native_difference_mg"], 0)
        self.assertGreater(result["true_level_difference"], 0.7)


if __name__ == "__main__":
    unittest.main()
