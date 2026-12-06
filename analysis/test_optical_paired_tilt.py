import unittest

import numpy as np
from benchmark_optical_paired_tilt import (
    calibrated_map,
    packets,
    settled_level,
    signed_angle,
)
from scipy.spatial.transform import Rotation


class OpticalPairedTiltTests(unittest.TestCase):
    def test_signed_angle_rejects_shared_tilt_at_both_held_levels(self):
        axis = np.array([1.0, 0.0, 0.0])
        body = Rotation.from_euler(
            "xy", [[0, 0], [17, 26], [-4, 17], [17, -30]], degrees=True
        )
        support = body.apply([0.0, 0.0, 1.0])
        expected = np.deg2rad([12, 12, -9, -9])
        sensor = Rotation.from_rotvec(expected[:, None] * axis).apply(support)
        np.testing.assert_allclose(
            signed_angle(sensor, support, axis), expected, atol=1e-14
        )
        self.assertTrue(np.isnan(signed_angle(axis, axis, axis)))

    def test_packet_prefix_uses_only_delivered_rows(self):
        time = np.arange(30) / 10
        angles = np.sin(np.arange(300) / 25) * 0.12
        vectors = Rotation.from_euler("x", angles[:, None]).apply([0.0, 0.0, 1.0])
        complete = packets(time, vectors, delay=0.12)
        self.assertTrue(np.isnan(complete[:5]).all())
        self.assertTrue(np.isnan(packets(time[:2], vectors[:20], delay=0.12)).all())
        np.testing.assert_array_equal(
            complete[:19], packets(time[:19], vectors[:181], delay=0.12)
        )

    def test_frozen_angle_preserves_amplitude_beyond_setup(self):
        support = np.repeat([[0.0, 0.0, 1.0]], 4, axis=0)
        angles = np.array([0, 3, 10, -6])
        first = Rotation.from_euler("x", angles[:, None], degrees=True).apply(support)
        calibration = calibrated_map(
            "paired_angle",
            (first[:2], support[:2]),
            np.eye(3),
            slice(0, 1),
            slice(1, 2),
        )
        self.assertIsNotNone(calibration)
        np.testing.assert_allclose(calibration(first, support), [0, 1, 10 / 3, -2])

    def test_hold_needs_correct_height_and_steadiness(self):
        low = np.full(40, -0.5)
        self.assertEqual(settled_level(low, low), ("low", True, 0.0))
        offset = low + 0.2
        self.assertEqual(settled_level(low, offset)[:2], ("low", False))
        self.assertIsNone(settled_level(np.linspace(0, 0.3, 40), low)[0])


if __name__ == "__main__":
    unittest.main()
