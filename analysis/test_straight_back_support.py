import unittest

import numpy as np
from benchmark_straight_back_support import (
    AXLES,
    HOLD_TICKS,
    estimate,
    gravity_angles,
    replay_holds,
    select_axis,
)
from scipy.spatial.transform import Rotation


class StraightBackSupportTests(unittest.TestCase):
    def test_support_rotation_affects_the_parallel_axle(self):
        axes = Rotation.from_euler("x", 15, degrees=True).apply(np.eye(3))
        front, _, up = axes
        angles = gravity_angles(up[None], front[None], np.array([0, 0, 1]), (0, 90))
        np.testing.assert_allclose(np.degrees(angles[0]), [15, 0], atol=1e-10)

    def test_steady_support_rotation_biases_both_held_heights(self):
        for held in (-4.0, 4.0):
            position = np.full(2 * HOLD_TICKS, held)
            support = np.full_like(position, np.radians(2))
            measured = estimate(position, support, 5)
            np.testing.assert_allclose(
                measured[-25:] - held, 22.5 * np.radians(2), atol=0.025
            )
            np.testing.assert_array_equal(
                measured[:210], estimate(position[:210], support[:210], 5)
            )

    def test_selection_and_hold_scoring_favor_the_uncoupled_axis(self):
        angle = np.full((HOLD_TICKS, len(AXLES)), 0.06)
        angle[:, 4] = 0
        track = {"span": 5, "trials": [(None, None, angle, None, HOLD_TICKS, None)]}
        people = {"test": track}
        self.assertEqual(select_axis(people), 4)
        self.assertEqual(replay_holds(people, 0)["1.0"]["passed"], 0)
        self.assertEqual(replay_holds(people, 4)["1.0"]["passed"], 2)
