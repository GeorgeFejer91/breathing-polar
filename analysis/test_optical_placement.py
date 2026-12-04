import unittest

import numpy as np
from benchmark_optical_placement import (
    SOURCE_HZ,
    held_readout,
    quiet_holds,
    shape_frame,
)
from polar_lean_projection import minimax_weights
from scipy.spatial.transform import Rotation


class OpticalPlacementTest(unittest.TestCase):
    def test_minimax_balances_lean_errors_at_unit_breath_gain(self):
        breath = np.array([1.0, 0.0])
        leans = np.array([[0.8, 1.0], [0.2, -1.0]])
        weights = minimax_weights(breath, leans, 1.5)
        self.assertAlmostEqual(weights @ breath, 1)
        np.testing.assert_allclose(leans @ weights, [0.5, 0.5], atol=1e-9)

    def test_minimax_respects_gain_bound_and_leaves_same_axis_ambiguity(self):
        breath = np.array([1.0, 0.0])
        aligned = np.array([[1.0, 0.0], [0.0, 0.8]])
        answer = minimax_weights(breath, aligned, 1.5)
        self.assertAlmostEqual(max(abs(aligned @ answer)), 1)
        oblique = np.array([[1.0, 0.2], [-1.0, -0.2]])
        limited = minimax_weights(breath, oblique, 1.5)
        self.assertAlmostEqual(np.linalg.norm(limited), 1.5)
        self.assertAlmostEqual(limited @ breath, 1)

    def test_patch_frame_is_proper_rotation_and_ignores_rigid_translation(self):
        patch = np.array([[[0.0, 0, 0], [1, 0, 0]], [[0, 1, 0], [1, 1, 0]]])
        first = shape_frame(patch[None, ...])[0]
        translated = shape_frame((patch + [10, 20, 30])[None, ...])[0]
        np.testing.assert_array_equal(first, translated)
        np.testing.assert_allclose(first @ first.T, np.eye(3))
        self.assertAlmostEqual(np.linalg.det(first), 1)

    def test_lean_subtraction_retains_scale_and_does_not_depend_on_future_frames(self):
        gravity = np.array([0.0, 0.0, 1.0])
        forward = np.deg2rad(2)
        test_poses = Rotation.from_rotvec(
            [
                [forward, 0, 0],
                [0, forward, 0],
                [-forward, 0, 0],
                [0, -forward, 0],
            ]
        ).apply(gravity)
        angle = np.repeat([0, 0.01, 0.02], [20, 40, 40])
        frames = Rotation.from_rotvec(
            np.column_stack((angle, angle, angle * 0))
        ).as_matrix()
        neutral, setup_hold = slice(0, 20), slice(20, 60)
        contrast = test_poses[0] - test_poses[2]
        for reduction in (0.0, 0.5, 1.0):
            output, error, _ = held_readout(
                frames, gravity, test_poses, neutral, setup_hold, contrast, reduction
            )
            np.testing.assert_allclose(output[setup_hold], 1, atol=1e-12)
            self.assertGreater(output[-1], 1.9)
            short, _, _ = held_readout(
                frames[:90],
                gravity,
                test_poses,
                neutral,
                setup_hold,
                contrast,
                reduction,
            )
            np.testing.assert_allclose(short, output[:90], atol=1e-12)
        self.assertLess(float(np.max(error[:, 0])), 0.002)
        self.assertGreater(float(np.max(error[:, 1])), 1.0)

    def test_candidate_holds_require_a_quiet_nasal_interval_between_button_presses(
        self,
    ):
        time = np.arange(6000) / SOURCE_HZ
        nasal = np.sin(time * 2 * np.pi * 0.3)
        nasal[(time >= 25) & (time < 35)] = 0
        button = np.zeros(len(time))
        for stamp in (10, 25, 35, 50):
            button[(time >= stamp) & (time < stamp + 0.1)] = 5
        self.assertEqual(quiet_holds(button, nasal), [(25.0, 35.0)])
