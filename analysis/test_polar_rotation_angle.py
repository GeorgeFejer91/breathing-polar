import unittest

import numpy as np
from benchmark_polar_rotation_angle import (
    angle_coordinate,
    angle_differences,
    fit_axis,
    simulation,
)


class PolarRotationAngleTests(unittest.TestCase):
    def test_exact_rotation_fit_recovers_inclined_axis(self):
        origin, tangent, side = np.eye(3)
        lean = np.radians(24)
        axis = np.cos(lean) * side + np.sin(lean) * origin
        radial = np.cos(lean) * origin - np.sin(lean) * side
        angles = np.radians(np.linspace(-28, 35, 101))
        tilt = 0.3 * axis + np.sqrt(1 - 0.3**2) * (
            np.cos(angles[:, None]) * radial + np.sin(angles[:, None]) * tangent
        )
        guess, degrees = fit_axis(tilt, origin, side, limit=45)
        self.assertEqual(degrees, 24)
        np.testing.assert_allclose(guess, axis, atol=1e-12)
        np.testing.assert_allclose(
            angle_coordinate(tilt, guess, origin, tangent), angles, atol=1e-12
        )

    def test_angles_unwrap_causally_and_do_not_fill_missing_ticks(self):
        origin, tangent, side = np.eye(3)
        turns = np.radians([130, 170, 190, 210, 230, np.nan, 40, 35])
        tilt = np.column_stack((np.cos(turns), np.sin(turns), np.zeros_like(turns)))
        actual = angle_coordinate(tilt, side, origin, tangent)
        prefix = angle_coordinate(tilt[:4], side, origin, tangent)
        np.testing.assert_array_equal(actual[:4], prefix)
        np.testing.assert_allclose(actual, turns, atol=1e-12, equal_nan=True)

    def test_later_tilt_cannot_change_the_frozen_fit_or_previous_correction(self):
        origin, tangent, _ = np.eye(3)
        motion = np.sin(np.arange(16) * np.pi / 4) * 0.1
        tilt = np.column_stack((np.cos(motion), np.sin(motion), np.zeros_like(motion)))
        wider = 3 * motion
        range_tilt = np.column_stack(
            (np.cos(wider), np.sin(wider), np.zeros_like(wider))
        )
        changed = tilt.copy()
        changed[12:] = [0, 0, 1]
        original, original_fit = angle_differences(
            tilt, tangent, origin, 1, slice(0, 8), range_tilt
        )
        modified, modified_fit = angle_differences(
            changed, tangent, origin, 1, slice(0, 8), range_tilt
        )
        self.assertEqual(original_fit, modified_fit)
        np.testing.assert_array_equal(original[:12], modified[:12])

    def test_along_axis_motion_preserves_held_angle_and_deliberate_movement(self):
        scores = simulation()
        self.assertLess(scores["angle_hold_width_deg"], 1e-10)
        self.assertLess(scores["angle_same_high_disagreement_deg"], 1e-10)
        self.assertLess(scores["angle_same_low_disagreement_deg"], 1e-10)
        self.assertGreater(scores["chord_same_high_disagreement_deg"], 3)
        np.testing.assert_allclose(scores["voluntary_low_and_high_change_deg"], [2, -2])


if __name__ == "__main__":
    unittest.main()
