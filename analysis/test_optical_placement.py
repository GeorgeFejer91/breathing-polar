import unittest

import numpy as np
from benchmark_optical_linkage import (
    candidates,
    linkage_angles,
    path_lengths,
    small_reversals,
    transmitted_travel,
    undo_relaxation,
)
from benchmark_optical_placement import (
    SOURCE_HZ,
    held_readout,
    quiet_holds,
    shape_frame,
)
from polar_lean_projection import minimax_weights
from scipy.spatial.transform import Rotation


class OpticalPlacementTest(unittest.TestCase):
    def test_exact_causal_relaxation_inverse_recovers_long_and_over_range_holds(self):
        length = np.repeat([2.0, 5.0, -4.0, 0.1], [20, 200, 101, 46])
        sensed = transmitted_travel(length, 0.0, 0.2)
        self.assertGreater(sensed[20] - sensed[219], 0.5)
        np.testing.assert_allclose(undo_relaxation(sensed, 0.2), length, atol=1e-12)
        np.testing.assert_allclose(
            undo_relaxation(sensed[:130], 0.2), length[:130], atol=1e-12
        )
        self.assertGreater(
            undo_relaxation(length, 0.2)[219] - undo_relaxation(length, 0.2)[20], 0.65
        )

    def test_play_erases_small_reversals_even_with_perfect_relaxation_inverse(self):
        fixed = np.r_[np.zeros(20), np.full(120, 4.0), np.full(40, 4.0)]
        reversal = fixed.copy()
        reversal[-40:] -= 0.25
        fixed_sensor = transmitted_travel(fixed, 0.5, 0.2)
        reversed_sensor = transmitted_travel(reversal, 0.5, 0.2)
        np.testing.assert_array_equal(fixed_sensor, reversed_sensor)
        gains = small_reversals()["play_0.5_relax_0.2_inverse"]
        self.assertAlmostEqual(gains["0.25"], 0)
        self.assertAlmostEqual(gains["1.0"], 0.5)
        self.assertAlmostEqual(gains["2.0"], 0.75)

    def test_expansion_length_ignores_rigid_translation_and_rotation(self):
        x, y = np.meshgrid(np.arange(4), np.arange(4))
        grid = np.stack((x, y, x * 0), axis=-1)[None, ...]
        rotation = Rotation.from_euler("xz", [30, 40], degrees=True)
        displaced = rotation.apply(grid.reshape(-1, 3)).reshape(grid.shape) + 10
        for label, length in path_lengths(grid).items():
            np.testing.assert_allclose(path_lengths(displaced)[label], length)

    def test_linkage_keeps_fixed_gain_and_sustains_out_of_setup_levels(self):
        # Reach levels beyond both anchors, in irregular order and without a cue.
        lengths = np.repeat([0.0, 3.0, 6.0, -4.5, 1.5], [20, 20, 43, 61, 40])
        frames = np.broadcast_to(np.eye(3), (len(lengths), 3, 3))
        gravity = np.array([0, 1, 0])
        for axis in (0, 2):
            measured = linkage_angles(frames, gravity, lengths, 15, axis)[:, 0]
            level = (measured - measured[0]) / (measured[20] - measured[0])
            np.testing.assert_allclose(level, lengths / 3, atol=1e-12)
        leans = Rotation.from_euler("xz", [[2, 0], [0, 2]], degrees=True).apply(gravity)
        in_plane = linkage_angles(frames, leans, lengths, 15, 0)
        np.testing.assert_allclose(in_plane[:, 0], lengths / 15)
        np.testing.assert_allclose(in_plane[:, 1], lengths / 15 - np.deg2rad(2))

    def test_linkage_uses_only_completed_setup_and_available_geometry(self):
        x, y = np.meshgrid(np.arange(4) * 50, np.arange(4) * -60)
        motion = np.repeat([0.0, 4.0, -2.0], 40)[:, None, None] / 180
        grid = np.stack((x + 0 * motion, y * (1 + motion), x * 0 + 0 * motion), axis=-1)
        neutral, setup_hold = slice(0, 40), slice(40, 80)
        name = "along_1/in_plane_15mm"
        complete = next(
            row for row in candidates(grid, neutral, setup_hold) if row[0] == name
        )
        prefix = next(
            row for row in candidates(grid[:100], neutral, setup_hold) if row[0] == name
        )
        np.testing.assert_array_equal(prefix[1], complete[1][:100])
        np.testing.assert_array_equal(prefix[2], complete[2][:100])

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
