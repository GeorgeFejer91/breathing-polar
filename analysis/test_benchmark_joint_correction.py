import unittest

import numpy as np
from benchmark_joint_correction import quiet_bounds, turn_fit


class JointCorrectionTests(unittest.TestCase):
    def test_constant_offset_can_match_turns_with_no_change_in_rate(self):
        reference = np.array([0.0, 0.9, -0.5, 0.9, 0.0])
        base = reference + 0.3
        turns = ([1, 3], [2])
        radius, _ = turn_fit(base, reference, turns)
        self.assertAlmostEqual(radius, 0.2)
        rate, wave = turn_fit(base, reference, turns, radius=radius)
        self.assertAlmostEqual(rate, 0.0)
        np.testing.assert_allclose(wave - base, -0.2)

    def test_excursion_constraint_limits_changes_between_peaks_and_troughs(self):
        reference = np.array([0.0, 0.4, 0.0, 0.4, 0.0])
        base = np.full(5, 0.2)
        turns = ([1, 3], [2])
        radius, _ = turn_fit(base, reference, turns)
        self.assertAlmostEqual(radius, 0.16)
        rate, wave = turn_fit(base, reference, turns, radius=radius)
        self.assertAlmostEqual(rate, 0.32)
        np.testing.assert_allclose(np.diff(wave[1:4]), [-0.32, 0.32])

    def test_quiet_bounds_agree_when_motion_dominates(self):
        base = np.tile([0.0, 0.6], 20)
        lower, upper = quiet_bounds(base, np.full(40, 0.3))
        self.assertAlmostEqual(lower, 0.25)
        self.assertAlmostEqual(upper, 0.25)

    def test_quiet_bounds_agree_when_height_dominates(self):
        lower, upper = quiet_bounds(np.full(40, 0.6), np.full(40, 0.1))
        self.assertAlmostEqual(lower, 0.4)
        self.assertAlmostEqual(upper, 0.4)
