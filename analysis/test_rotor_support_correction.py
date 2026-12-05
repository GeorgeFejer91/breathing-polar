import unittest

import numpy as np
from benchmark_rotor_axis_setup import gravity
from benchmark_rotor_support_correction import learn_support, remove_support
from check_polar_linkage import level_to_mm
from polar_voluntary_tracker import ThreeLevelCalibration


class RotorSupportTest(unittest.TestCase):
    def setUp(self):
        self.anchors = np.array([-4, 0, 4])
        self.calibration = ThreeLevelCalibration.fit(
            *(np.repeat(row[None, :], 12, axis=0) for row in gravity(self.anchors, 20)),
            rotor_axis=True,
        )

    def test_locked_setup_preserves_held_and_over_range_drum_travel(self):
        pitch = np.linspace(-12, 12, 100)
        locked = gravity(15 * np.deg2rad(1.2 * pitch), 20 + pitch)
        fit = learn_support(self.calibration, locked, 0)
        self.assertAlmostEqual(fit[1], 1.2)

        truth = np.array([-17.0, -17.0, 3.0, 15.0, 15.0])
        change = np.array([4.0, -7.0, 8.0, -11.0, 9.0])
        measured = gravity(truth + 15 * np.deg2rad(1.2 * change), 20 + change)
        corrected = remove_support(self.calibration, measured, fit)
        np.testing.assert_allclose(
            level_to_mm(self.calibration.levels(corrected), self.anchors), truth
        )
        np.testing.assert_allclose(np.linalg.norm(corrected, axis=1), 1000)

    def test_a_lean_around_the_shaft_leaves_no_independent_signal(self):
        rows = gravity(np.linspace(-4, 4, 100), 20)
        fit = learn_support(self.calibration, rows, 0)
        self.assertEqual(fit[1], 0)
        np.testing.assert_array_equal(remove_support(self.calibration, rows, fit), rows)
