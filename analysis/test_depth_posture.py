import unittest

import numpy as np
from benchmark_voluntary_anchors import synthetic_posture_report
from polar_depth_posture import fit_depth_dependent_posture
from polar_voluntary_tracker import ThreeLevelCalibration, upright_level_variation


def orientations(tilt, cross):
    a, b = np.broadcast_arrays(tilt, cross)
    return np.stack((np.tan(a), np.tan(b), np.ones_like(a)), axis=-1)


def captures(tilt, cross):
    jitter = np.linspace(-0.0004, 0.0004, 30)
    return orientations(tilt + jitter, cross)


class DepthDependentPostureTests(unittest.TestCase):
    def setUp(self):
        self.levels = [captures(x, 0) for x in (-0.025, 0, 0.025)]
        self.middle = {
            "forward": captures(0.018, 0.030),
            "back": captures(-0.018, -0.030),
        }
        self.outer = {
            0: {"low_forward": captures(-0.028, 0.030)},
            1: {"high_forward": captures(0.052, 0.030)},
        }

    def test_gain_stays_positive_beyond_both_sets_of_anchors(self):
        model = fit_depth_dependent_posture(self.levels, self.middle, self.outer)
        tilt = np.linspace(-0.15, 0.15, 401)
        for cross in np.linspace(-0.12, 0.12, 25):
            with self.subTest(cross=cross):
                result = model.levels(orientations(tilt, cross))
                self.assertTrue(np.all(np.diff(result) > 0))
                self.assertLess(result[0], 0)
                self.assertGreater(result[-1], 1)
        fixed = orientations(0.077, 0.019)
        np.testing.assert_array_equal(
            model.levels(np.tile(fixed, (40, 1))), np.full(40, model.level(fixed))
        )

    def test_fitted_medians_respect_the_direct_error_allowance(self):
        model = fit_depth_dependent_posture(self.levels, self.middle, self.outer)
        direct = ThreeLevelCalibration.fit(*self.levels)
        variation = upright_level_variation(direct, self.levels)
        for index, poses in enumerate((self.outer[0], self.middle, self.outer[1])):
            target = index / 2
            for name, rows in poses.items():
                with self.subTest(pose=name):
                    position = np.median(rows, axis=0)
                    self.assertLessEqual(
                        abs(model.level(position) - target),
                        abs(direct.level(position) - target) + variation[index] + 1e-8,
                    )

    def test_geometry_can_correct_conflicting_depths_but_needs_cross_tilt(self):
        report = synthetic_posture_report(depth_check=True)
        mixed = report["incompatible_depths"]
        curve = mixed["posture_dependent_anchors"]
        direct = mixed["direct"]
        self.assertLess(
            abs(curve["upper_hold_level_error"]),
            abs(direct["upper_hold_level_error"]) / 2,
        )
        self.assertLess(
            abs(curve["lower_hold_level_error"]), abs(direct["lower_hold_level_error"])
        )
        self.assertFalse(report["same_as_breath"]["posture_dependent_anchors_fit"])
