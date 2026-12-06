import unittest

import numpy as np
from benchmark_standing_chest_depth import DT
from benchmark_straight_back_reversals import trial_profiles
from benchmark_weighted_support import (
    GRAVITY_STIFFNESS,
    SPRING_SHARE,
    combined_stress,
    loaded_reversals,
    pivot_angle,
    pivot_angle_with_starting_torque,
)


class WeightedSupportTest(unittest.TestCase):
    def test_constant_tilt_and_force_have_the_expected_static_equilibrium(self):
        chassis = np.repeat(0.12, 100)
        torque = 0.00015
        expected = 0.12 * SPRING_SHARE + torque * (1 - SPRING_SHARE) / GRAVITY_STIFFNESS
        np.testing.assert_allclose(
            pivot_angle(chassis, 0.5, applied_torque=torque), expected
        )

    def test_slow_translation_cancels_for_a_settled_free_pivot(self):
        chassis = np.zeros(150)
        estimate = pivot_angle(chassis, 0.5, lateral_g=0.03, spring_share=0)
        np.testing.assert_allclose(estimate, 0, atol=1e-12)

    def test_larger_offset_increases_static_restoring_torque_with_same_spring(self):
        chassis = np.repeat(0.10, 100)
        torque_nm = 0.00015
        chassis_stiffness = GRAVITY_STIFFNESS * SPRING_SHARE / (1 - SPRING_SHARE)
        loaded = pivot_angle(
            chassis,
            0.2,
            applied_torque=torque_nm,
            center_of_mass_m=0.050,
        )
        expected = (0.10 * chassis_stiffness + torque_nm) / (
            2 * GRAVITY_STIFFNESS + chassis_stiffness
        )
        np.testing.assert_allclose(loaded, expected)

    def test_later_support_motion_cannot_change_earlier_outputs(self):
        time = np.arange(600) * DT
        chassis = 0.12 * np.sin(time * 2)
        alternative = chassis.copy()
        alternative[300:] += 0.15
        quiet = pivot_angle(chassis, 0.5)
        changed = pivot_angle(alternative, 0.5)
        np.testing.assert_array_equal(quiet[:300], changed[:300])
        self.assertGreater(abs(quiet[-1] - changed[-1]), 0.01)

    def test_small_load_can_hide_a_true_reversal_before_it_creates_a_false_one(self):
        unloaded = loaded_reversals(0.5, 0)
        loaded = loaded_reversals(0.5, 0.10)
        self.assertEqual(unloaded["reversals_above_threshold"], 6)
        self.assertLess(loaded["reversals_above_threshold"], 6)
        self.assertLess(loaded["largest_false_change_mm"], 0.24)

    def test_combined_recording_applies_equal_load_to_reversal_and_control(self):
        _, _, moved, _ = next(trial_profiles())
        result = combined_stress([np.zeros_like(moved)])
        self.assertEqual(result["0.05"]["settled_steps"], 6)
        self.assertEqual(result["0.1"]["settled_steps"], 0)
        self.assertEqual(result["0.1"]["false_settled_steps"], 0)

    def test_bearing_sticks_below_its_starting_torque_and_releases_above_it(self):
        chassis = np.zeros(400)
        load = np.zeros_like(chassis)
        load[50:] = 0.00004
        load[200:] = 0.00015
        positive = pivot_angle_with_starting_torque(
            chassis, 1.0, starting_torque_mnm=0.05, applied_torque=load
        )
        negative = pivot_angle_with_starting_torque(
            chassis, 1.0, starting_torque_mnm=0.05, applied_torque=-load
        )
        np.testing.assert_array_equal(positive[:200], 0)
        np.testing.assert_allclose(positive, -negative, atol=1e-12)
        self.assertAlmostEqual(
            positive[-1], 0.00010 * (1 - SPRING_SHARE) / GRAVITY_STIFFNESS, places=6
        )

    def test_stuck_carrier_moves_with_the_chassis_and_has_no_lookahead(self):
        chassis = np.linspace(0, 0.006, 160)
        theta = pivot_angle_with_starting_torque(chassis, 0.5, starting_torque_mnm=0.8)
        np.testing.assert_allclose(theta, chassis, atol=1e-12)
        short = pivot_angle_with_starting_torque(
            chassis[:81], 0.5, starting_torque_mnm=0.8
        )
        np.testing.assert_array_equal(short, theta[:81])


if __name__ == "__main__":
    unittest.main()
