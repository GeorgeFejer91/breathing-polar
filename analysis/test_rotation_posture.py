import unittest

import numpy as np
from benchmark_rotation_posture import (
    freeze_scale,
    posture_angles,
    preserve_setup_gain,
    rotation_angle,
)
from scipy.spatial.transform import Rotation


class RotationPostureTest(unittest.TestCase):
    def setUp(self):
        self.neutral = np.array([0.0, 0.0, 1.0])
        self.axis = np.array([0.0, 1.0, 0.0])
        self.pose = np.array([0.8, 0.6, 0.0])

    def test_inverse_recovers_box_levels_at_unseen_lean_angles(self):
        breath = np.r_[
            np.linspace(-0.15, 0.19, 41),
            np.full(40, 0.19),
            np.linspace(0.19, -0.15, 31),
            np.full(40, -0.15),
        ]
        lean = np.linspace(-0.36, 0.36, len(breath))
        moved = Rotation.from_rotvec(lean[:, None] * self.pose).apply(self.neutral)
        observed = Rotation.from_rotvec(breath[:, None] * self.axis).apply(moved)
        direct, _, inverted = posture_angles(
            observed, self.neutral, self.axis, self.pose
        )
        np.testing.assert_allclose(inverted, breath, atol=1e-12)
        self.assertGreater(np.max(np.abs(direct - breath)), 0.1)
        np.testing.assert_array_equal(
            inverted[:30],
            posture_angles(observed[:30], self.neutral, self.axis, self.pose)[-1],
        )

    def test_motion_in_breathing_direction_has_no_independent_pose_signal(self):
        with self.assertRaisesRegex(ValueError, "indistinguishable"):
            rotation_angle(
                self.neutral.reshape(1, 3), self.neutral, self.axis, self.axis
            )

    def test_setup_limits_correction_that_would_remove_or_reverse_breaths(self):
        direct = np.sin(np.arange(300) * np.pi / 50)
        altered = -0.5 * direct + np.repeat([2, -3, 10], 100)
        fixed, signed, weight = preserve_setup_gain(direct, altered, slice(0, 200))
        self.assertAlmostEqual(signed, -0.5)
        self.assertAlmostEqual(weight, 1 / 6)
        np.testing.assert_allclose(fixed[200:], 0.75 * direct[200:] + 10 / 6)

    def test_timing_settles_without_erasing_high_or_low_output(self):
        time = np.arange(200) / 10
        setup = np.sin(time * np.pi / 5)
        angle = np.r_[setup, np.full(40, 4), np.full(40, -4)]
        cue = 0.25 * setup
        selected = freeze_scale(angle, cue, slice(0, 200), timing=True)
        self.assertGreater(selected[220], 1)
        self.assertLess(selected[260], 0)
        np.testing.assert_allclose(selected[220:240], selected[220], atol=1e-12)
        np.testing.assert_allclose(selected[260:], selected[260], atol=1e-12)
        changed = angle.copy()
        changed[240:] = -12
        np.testing.assert_array_equal(
            selected[:240], freeze_scale(changed, cue, slice(0, 200), timing=True)[:240]
        )

    def test_impossible_geometry_returns_missing_inversion(self):
        pitch_and_roll = np.array([[0.16, 0.95, 0.266]])
        pitch_and_roll /= np.linalg.norm(pitch_and_roll)
        near_collinear = np.array([0.2, np.sqrt(0.96), 0])
        inverse = rotation_angle(
            pitch_and_roll, self.neutral, self.axis, near_collinear
        )
        self.assertTrue(np.isnan(inverse[0]))
