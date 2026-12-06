import unittest

import numpy as np
from benchmark_polar_pose_recalibration import (
    HZ,
    METHODS,
    Profile,
    select_profiles,
    simulation,
    update_levels,
)


class PoseRecalibrationTest(unittest.TestCase):
    def test_selects_only_completed_profiles(self):
        target = np.array([0.0, 0.0, 1.0])
        axis = np.array([1.0, 0.0, 0.0])
        earlier = Profile(1, 10.0, target, axis, 0.05, 0.5)
        recent = Profile(2, 20.0, np.array([0.0, 0.6, 0.8]), axis, 0.05, 0.5)
        future = Profile(3, 30.1, target, axis, 0.05, 0.5)
        available, latest, nearest = select_profiles(
            [future, recent, earlier], target, 30
        )
        self.assertEqual([p.trial for p in available], [2, 1])
        self.assertIs(latest, recent)
        self.assertIs(nearest, earlier)
        self.assertIsNone(select_profiles([future], target, 30))

    def test_recalibrations_preserve_distinct_levels_during_clean_holds(self):
        target = np.array([0.0, 0.0, 1.0])
        axis = np.array([1.0, 0.0, 0.0])
        first = Profile(1, 10, target, axis, 0.05, 0.5)
        later = Profile(2, 30, target, axis, 0.05, 0.6)
        selection = select_profiles([first, later], target, 40)
        levels = np.repeat([-0.6, -0.5, 1.5, 1.6], 4 * HZ)
        x = (levels - 0.5) * 0.05
        gravity = np.column_stack((x, np.zeros_like(x), np.sqrt(1 - x**2)))
        waves = update_levels(
            levels, gravity, target[None], 0.5, first, selection, target
        )
        np.testing.assert_array_equal(np.ptp(waves.reshape(4, 4 * HZ, -1), axis=1), 0)
        for variant in ("median_span", "consensus_direction"):
            holds = waves[:: 4 * HZ, METHODS.index(variant)]
            self.assertLess(holds[0], 0)
            self.assertGreater(holds[-1], 1)
            self.assertTrue((np.diff(holds) > 0).all())

    def test_pose_transport_does_not_infer_a_remount_about_gravity(self):
        result = simulation()
        for readout in ("transport_under_shared_lean", "refit_under_same_pose_remount"):
            np.testing.assert_allclose(
                result[readout], result["imposed_levels"], atol=1e-12
            )
        np.testing.assert_allclose(
            result["fixed_under_same_pose_remount"],
            np.asarray(result["imposed_levels"]) * np.cos(np.deg2rad(50)),
        )
        self.assertEqual(result["max_four_second_drift"], 0)
