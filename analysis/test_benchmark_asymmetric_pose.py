import unittest

import numpy as np
from benchmark_asymmetric_pose import (
    NAMES,
    PENALTIES,
    fit_profile,
    gate_slopes,
    pose_bias,
    readouts,
    simulations,
)


class AsymmetricPoseTest(unittest.TestCase):
    def test_profile_is_continuous_and_extrapolates_its_two_slopes(self):
        trial = np.linspace(-1, 1, 30)
        side = np.repeat(np.tile(trial, 3), 10)
        expected = pose_bias(side, (0.0, np.array([0.3, 0.8])))
        fit = fit_profile(expected, side, baseline=0.55, penalty=PENALTIES[0])
        center, slopes = fit
        self.assertAlmostEqual(center, 0)
        self.assertGreater(slopes[1] - slopes[0], 0.20)
        self.assertEqual(pose_bias(center, fit), 0)
        self.assertAlmostEqual(pose_bias(8, fit) - pose_bias(7, fit), slopes[1])
        self.assertAlmostEqual(pose_bias(-7, fit) - pose_bias(-8, fit), slopes[0])

    def test_direction_specific_detector_uses_only_completed_windows(self):
        profiles = dict.fromkeys(PENALTIES, (0.0, np.array([0.3, 0.8])))
        side = np.repeat([0.0, 1.4, -1.4], 40)
        level = 1.4 + pose_bias(side, profiles[PENALTIES[0]])
        full, _ = readouts(side, level, 0, 0.5, profiles)
        prefix, _ = readouts(side[:70], level[:70], 0, 0.5, profiles)
        np.testing.assert_array_equal(full[:70], prefix)
        column = NAMES.index(
            "bend penalty 0.03 · direction-specific detector · strength 1"
        )
        self.assertAlmostEqual(full[75, column], 1.4)
        self.assertGreater(full[75, 1], 2.0)
        self.assertEqual(len(gate_slopes(side[:8], profiles[PENALTIES[0]])), 0)

    def test_small_continuations_survive_both_holds_in_simulation(self):
        results = simulations()
        chosen = results["bend penalty 0.03 · direction-specific detector · strength 1"]
        self.assertEqual(chosen["detected_steps"], 2)
        self.assertLess(chosen["settled_mae"], 0.15)
        self.assertEqual(chosen["maximum_settled_width"], 0)
        self.assertAlmostEqual(chosen["high_continuation"], 0.06)
        self.assertAlmostEqual(chosen["low_continuation"], -0.06)
