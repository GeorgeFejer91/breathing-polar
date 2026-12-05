import unittest

import numpy as np
from benchmark_rotor_sensor_offset import (
    correct_packets,
    modeled_acceleration,
    rotation_acceleration,
)


class RotorSensorOffsetTest(unittest.TestCase):
    def test_fixed_axis_acceleration_has_the_correct_components(self):
        measured = rotation_acceleration(
            np.array([2.0, 0.0]), np.array([3.0, 0.0]), (20.0, 0.0)
        )
        np.testing.assert_allclose(
            measured, [[-80 / 9.80665, -60 / 9.80665, 0], [0, 0, 0]]
        )
        no_offset = rotation_acceleration(np.array([2.0]), np.array([3.0]), (0.0, 0.0))
        np.testing.assert_array_equal(no_offset, np.zeros((1, 3)))

    def test_correction_removes_most_of_a_known_constant_speed_bias(self):
        rate = 200
        theta = 0.25 + 2.5 * np.arange(36) / rate
        offset = (20.0, 0.0)
        axes = modeled_acceleration(theta, np.full(36, 2.5), np.zeros(36), offset)
        corrected = correct_packets(axes[None, :, :], offset, rate)[0]
        observed = np.arctan2(axes[:, 1], axes[:, 0])
        recovered = np.arctan2(corrected[:, 1], corrected[:, 0])
        self.assertLess(
            np.max(abs(recovered - theta)), 0.2 * np.max(abs(observed - theta))
        )

    def test_noiseless_steady_height_remains_fixed_even_beyond_setup(self):
        packet = np.repeat([[300.0, 953.9392014, 0.0]], 36, axis=0)[None, :, :]
        correction = correct_packets(packet, (-20.0, 0.0), 200)
        np.testing.assert_allclose(correction, packet, rtol=0, atol=1e-10)

    def test_motion_fit_can_separate_known_acceleration_from_tilt(self):
        time = np.arange(36) / 200
        theta = 1.1 + 1.4 * time - 4.5 * time**2
        offset = (20.0, 0.0)
        xyz = modeled_acceleration(theta, 1.4 - 9 * time, np.full(36, -9.0), offset)
        corrected = correct_packets(xyz[None, :, :], offset, 200, fit_motion=True)[0]
        recovered = np.arctan2(corrected[:, 1], corrected[:, 0])
        np.testing.assert_allclose(recovered, theta, atol=1e-6)
