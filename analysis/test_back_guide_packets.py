import unittest

import numpy as np
from benchmark_back_guide_packets import guide_perturbation, route_mix


class BackGuidePacketTests(unittest.TestCase):
    def test_guide_motion_does_not_change_the_straight_route(self):
        left = np.array([-50.0, 0, 0])
        middle = np.array([0.0, 10, 0])
        right = np.array([50.0, 0, 0])
        motion = guide_perturbation(left, middle, right, np.array([0.0, 1, 0]), 2.0)
        self.assertAlmostEqual(motion["straight"], 0)
        self.assertAlmostEqual(
            motion["guided"], 2 * (np.hypot(50, 12) - np.hypot(50, 10))
        )
        self.assertAlmostEqual(motion["half guided"], 0.5 * motion["guided"])

    def test_route_mix_keeps_fixed_weights_and_gaps(self):
        actual = route_mix(np.array([2.0, np.nan, 3.0]), np.array([4.0, 1.0, 6.0]))
        np.testing.assert_array_equal(actual["half guided"], [3, np.nan, 4.5])


if __name__ == "__main__":
    unittest.main()
