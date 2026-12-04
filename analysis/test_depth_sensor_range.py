import unittest

import numpy as np
from benchmark_depth_sensor_range import (
    angular_range_degrees,
    native_motion,
    setup_axes,
    trial_slots,
)


class DepthSensorRangeTests(unittest.TestCase):
    def test_native_magnitude_and_motion_have_distinct_physical_controls(self):
        pitch = np.deg2rad(np.tile([-4.0, 4.0], 18))
        rotation = 1000 * np.column_stack(
            (np.sin(pitch), np.zeros_like(pitch), np.cos(pitch))
        )
        # Rotating gravity within the packet creates residual XYZ motion at constant |a|.
        radial, dynamic, pooled, center_range = native_motion(
            np.stack([rotation, rotation])
        )
        self.assertAlmostEqual(radial, 0)
        self.assertAlmostEqual(center_range, 0)
        self.assertAlmostEqual(dynamic, 1000 * np.sin(np.deg2rad(4)))
        self.assertAlmostEqual(dynamic, pooled)
        # Pure vertical changes at fixed orientation have raw radial range in mg;
        # steady changes between packets cannot yield within-packet dynamic RMS.
        xyz = np.zeros((24, 36, 3))
        xyz[:, :, 2] = np.tile([997, 1003], 12)[:, None]
        np.testing.assert_array_equal(native_motion(xyz), (6, 0, 0, 6))
        # Identical additive sensor noise at a fixed level produces motion but no
        # depth contrast. The metrics are invariant to a fixed device rotation.
        noisy = xyz[:1] + np.random.default_rng(180).normal(0, 2, (20, 36, 3))
        self.assertGreater(native_motion(noisy)[1], 0)
        rotated = noisy[:, :, [2, 0, 1]] * np.array([-1, 1, -1])
        np.testing.assert_allclose(
            native_motion(noisy), native_motion(rotated), atol=1e-10
        )

    def test_angles_ignore_fixed_mount_rotation_and_positive_magnitude(self):
        pitch = np.deg2rad([0, 0, 0, 20, 20, 20])
        xyz = np.column_stack((np.sin(pitch), np.zeros_like(pitch), np.cos(pitch)))
        rotated = xyz[:, [2, 0, 1]] * np.array([-1, 1, -1])
        for points in (xyz, rotated * np.arange(1, 7)[:, None]):
            self.assertAlmostEqual(angular_range_degrees(points), 20)
        with self.assertRaisesRegex(ValueError, "nonzero"):
            angular_range_degrees(np.vstack((xyz, np.zeros(3))))

    def test_native_clock_bounds_gaps_and_common_slot_coverage(self):
        packet = np.arange(0.1, 40, 0.35)
        pitch = np.where(packet % 10 < 5, 0, 0.2)
        xyz = np.column_stack((np.sin(pitch), np.zeros_like(pitch), np.cos(pitch)))
        t = np.arange(0.05, 40, 0.1)
        force = np.where(t % 10 < 5, 0.3, 1.8)
        # A packet gap invalidates the first slot and a Vernier gap the second.
        continuous = (packet < 3) | (packet > 5)
        good_force = (t < 13) | (t > 15)
        elapsed = np.arange(0, 39_700, 100)
        depth, counts = trial_slots(
            packet[continuous],
            xyz[continuous],
            t[good_force],
            force[good_force],
            0,
            40,
            elapsed,
        )
        self.assertTrue(np.isnan(depth[:2]).all())
        self.assertEqual(counts[:2], [None, None])
        self.assertEqual(counts[-1][-1], 97)
        np.testing.assert_allclose(depth[2:, 0], np.rad2deg(0.2))
        np.testing.assert_allclose(depth[2:, 1], 1.5)

    def test_setup_plane_and_directional_spans_use_angular_degrees(self):
        axes = setup_axes(np.array([[0, 0, 1], [0, 0, 2]]))
        np.testing.assert_allclose(axes[[0, 90]], [[1, 0, 0], [0, 1, 0]], atol=1e-14)
        np.testing.assert_allclose(np.linalg.norm(axes, axis=1), 1)
        fallback = setup_axes(np.array([[1, 0, 0], [2, 0, 0]]))
        np.testing.assert_array_equal(fallback[:, 0], 0)
        with self.assertRaisesRegex(ValueError, "mean acceleration"):
            setup_axes(np.array([[1, 0, 0], [-1, 0, 0]]))
        packet = np.arange(0.1, 40, 0.35)
        # A true 20-degree forward swing has zero excursion on the sideways axis.
        pitch = np.deg2rad(np.where(packet % 10 < 5, -12, 8))
        xyz = np.column_stack((np.sin(pitch), np.zeros_like(pitch), np.cos(pitch)))
        t = np.arange(0.05, 40, 0.1)
        depth, _ = trial_slots(packet, xyz, t, t, 0, 40, np.arange(0, 40000, 100), axes)
        np.testing.assert_allclose(depth[:, 2], 20)
        np.testing.assert_allclose(depth[:, 2 + 90], 0, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
