import unittest

import numpy as np
from benchmark_polar_pose_steps import NAMES, pose_steps, synthetic
from polar_pose_step import ConfirmedPoseStep, fit_sideways_coupling


class PolarPoseStepsTest(unittest.TestCase):
    def test_completed_polar_rests_center_each_group_and_bound_coupling(self):
        within_group = np.repeat(np.linspace(-1, 1, 30), 10)
        side = np.r_[within_group, within_group + 6]
        height = 0.8 * side + np.repeat([12, -6], 300)
        self.assertAlmostEqual(fit_sideways_coupling(height, side), 0.8 / 1.1)
        self.assertAlmostEqual(fit_sideways_coupling(height * 10, side), 3)
        self.assertAlmostEqual(
            fit_sideways_coupling(np.r_[height, 99], np.r_[side, -8]), 0.8 / 1.1
        )
        with self.assertRaises(ValueError):
            fit_sideways_coupling(height[:299], side[:299])

    def test_streaming_half_correction_matches_replay_and_reanchors(self):
        sides = np.repeat([0.0, 1.2, 1.2, 0.0], 40)
        height = 0.8 * sides + np.repeat([1.4, 1.4, 1.52, -0.5], 40)
        poses, _ = pose_steps(sides, 0.0, 0.90, height=height, coupling=0.8)
        stream = ConfirmedPoseStep(coupling=0.8)
        stream.reset(0.0)
        levels = [
            stream.step(i / 10, side, level)
            for i, (side, level) in enumerate(zip(sides, height, strict=True))
        ]
        np.testing.assert_array_equal(levels, height - 0.5 * 0.8 * poses)
        self.assertAlmostEqual(levels[100] - levels[75], 0.12)
        stream.reset(1.2)
        self.assertEqual(stream.step(16.0, 1.2, -0.65), -0.65)

    def test_streaming_gap_clears_evidence_without_treating_it_as_movement(self):
        stream = ConfirmedPoseStep(coupling=0.8)
        self.assertTrue(np.isnan(stream.step(0.0, 0.0, 0.25)))
        stream.reset(0.0)
        for i in range(10):
            stream.step(i / 10, 0.0, 0.25)
        for i in range(13, 36):
            self.assertEqual(stream.step(i / 10, 1.2, 1.21), 1.21)
        self.assertTrue(np.isnan(stream.step(3.6, np.nan, np.nan)))
        self.assertEqual(stream.step(3.7, 1.2, 1.21), 1.21)
        with self.assertRaises(ValueError):
            stream.step(3.7, 1.2, 1.21)

    def test_waits_for_completed_samples_and_leaves_prior_output_unchanged(self):
        transverse = np.repeat([0.0, 1.2, 0.0], 40)
        output, steps = pose_steps(transverse, 0, 0.90)
        self.assertEqual(len(steps), 2)
        self.assertGreater(steps[0], 40)
        self.assertGreater(steps[1], 80)
        self.assertEqual(output[steps[0]], 1.2)
        self.assertEqual(output[steps[1]], 0)
        for end in (15, 41, 47, 60, 85):
            cropped, _ = pose_steps(transverse[:end], 0, 0.90)
            np.testing.assert_array_equal(cropped, output[:end])

    def test_packet_gap_cannot_stand_in_for_posture_repositioning(self):
        transverse = np.repeat([0.0, 1.2, 0.0], 40)
        transverse[36:46] = np.nan
        output, steps = pose_steps(transverse, 0.0, 0.90)
        self.assertTrue(all(t > 80 for t in steps))
        np.testing.assert_array_equal(output[:80], 0)

    def test_height_confirmation_rejects_an_uncoupled_side_step(self):
        results = synthetic()
        confirmed = NAMES.index("confirmed pose step 0.90")
        step = NAMES.index("pose step 0.90")
        clean = results["isolated_side_step"]
        self.assertAlmostEqual(clean["last_second_error"][confirmed], 0)
        self.assertAlmostEqual(clean["last_second_width"][confirmed], 0)
        held = np.asarray(clean["held_levels"])
        self.assertAlmostEqual(held[1, confirmed] - held[0, confirmed], 0.12)
        self.assertAlmostEqual(held[4, confirmed] - held[3, confirmed], -0.12)
        uncoupled = results["side_step_without_height_bias"]["last_second_error"]
        self.assertAlmostEqual(uncoupled[confirmed], 0)
        self.assertAlmostEqual(uncoupled[step], 0.96)
        ambiguous = results["voluntary_change_matches_pose_model"]["last_second_error"]
        self.assertAlmostEqual(ambiguous[confirmed], 0.96)

    def test_path_check_distinguishes_the_same_endpoints_at_different_times(self):
        side = np.repeat([0.0, 1.2], 40)
        together = 0.8 * side
        earlier = np.repeat([0.0, 0.96], [38, 42])
        for signal in (together, earlier):
            _, endpoint_steps = pose_steps(side, 0, 0.90, height=signal, coupling=0.8)
            self.assertEqual(len(endpoint_steps), 1)

        def guarded(side, height):
            return pose_steps(
                side, 0, 0.90, height=height, coupling=0.8, path_fraction=0.25
            )

        pose, steps = guarded(side, together)
        self.assertEqual(len(steps), 1)
        self.assertAlmostEqual(together[-1] - 0.8 * pose[-1], 0)
        held, steps = guarded(side, earlier)
        self.assertEqual(steps, [])
        self.assertAlmostEqual(earlier[-1] - 0.8 * held[-1], 0.96)
        for end in (39, 43, 48, 74):
            previous, _ = guarded(side[:end], together[:end])
            np.testing.assert_array_equal(previous, pose[:end])
