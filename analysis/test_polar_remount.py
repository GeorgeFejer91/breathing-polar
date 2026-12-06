import unittest

import numpy as np
from benchmark_polar_remount import known_holds, registration
from scipy.spatial.transform import Rotation


class PolarRemountTest(unittest.TestCase):
    def test_second_pose_reveals_rotation_that_preserves_gravity(self):
        primary = np.array([0.0, 0.0, 1.0])
        secondary = Rotation.from_euler("x", 30, degrees=True).apply(primary)
        reference = np.array([primary, secondary])
        remount = Rotation.from_euler("z", 50, degrees=True)
        observed = remount.apply(reference)
        one, two, anchored = registration(reference, observed)
        self.assertAlmostEqual(one.magnitude(), 0.0)
        for fit in (two, anchored):
            np.testing.assert_allclose(fit.apply(observed), reference, atol=1e-12)
            self.assertAlmostEqual((fit * remount).magnitude(), 0.0)

    def test_rejects_near_collinear_poses(self):
        first = np.array([0.0, 0.0, 1.0])
        for angle in (0, 10, 170, 180):
            second = Rotation.from_euler("y", angle, degrees=True).apply(first)
            poses = np.array([first, second])
            self.assertIsNone(registration(poses, poses))

    def test_anchored_rotation_keeps_imposed_four_second_levels_and_reversals(self):
        example = next(
            r
            for r in known_holds()
            if r["pose_separation_degrees"] == 30 and r["pose_mismatch_degrees"] == 3
        )
        self.assertEqual(example["accepted"], 4)
        self.assertEqual(example["max_hold_width"], [0, 0, 0])
        self.assertLess(example["max_hold_error"][-1], 0.01)
        self.assertGreater(example["minimum_small_step_gain"][-1], 0.99)
