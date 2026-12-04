import unittest

import numpy as np
from benchmark_polar_only import unit
from benchmark_volitional_gravity import nuisance_direction, remove_direction


class GravityConstraintTest(unittest.TestCase):
    def test_removes_acceleration_along_a_known_direction(self):
        direction = unit(np.array([0.60, 0.30, 1.0]))
        angle = np.repeat([-0.10, 0.02, 0.14, -0.07], [40, 80, 120, 45])
        truth = np.column_stack((np.sin(angle), np.zeros_like(angle), np.cos(angle)))
        shake = 0.22 * np.sin(np.arange(len(angle)) / 9)
        measured = truth + shake[:, None] * direction
        recovered = remove_direction(measured, direction, 1.0, 1.0)
        np.testing.assert_allclose(recovered, truth, atol=1e-12)
        np.testing.assert_array_equal(
            remove_direction(measured[:200], direction, 1.0, 1.0), recovered[:200]
        )

    def test_constant_magnitude_tilt_keeps_its_original_scale(self):
        phase = np.repeat([0, 0.2, -0.3, 0.5], 50)
        stable = np.column_stack((np.sin(phase), np.zeros_like(phase), np.cos(phase)))
        direction = unit(np.array([0.40, 0.30, 1.0]))
        recovered = remove_direction(stable, direction, 1.0, 1.0)
        np.testing.assert_allclose(recovered, stable, atol=1e-12)
        out_of_plane = np.array([[1.1, 0.0, 0.1]])
        np.testing.assert_array_equal(
            remove_direction(out_of_plane, np.array([0.0, 0.0, 1.0]), 1.0, 1.0),
            out_of_plane,
        )

    def test_direction_fit_uses_measured_radial_coupling(self):
        direction = unit(np.array([0.75, -0.25, 1.0]))
        samples = np.linspace(-0.2, 0.2, 60)[:, None] * direction
        fitted = nuisance_direction(samples, np.array([0, 0, 1]))
        np.testing.assert_allclose(fitted, direction, atol=1e-12)
