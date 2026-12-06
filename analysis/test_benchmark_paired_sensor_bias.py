import unittest

import numpy as np
from benchmark_paired_sensor_bias import (
    CALIBRATION_POSES,
    OFFSET_FIXTURE,
    POSE_NAMES,
    fit_setups,
    validation_error,
)
from polar_paired_rotor import fit_bias_mg


class PairedSensorBiasTest(unittest.TestCase):
    def test_sphere_recovers_bias_when_fixture_poses_are_not_antipodal(self):
        measured = CALIBRATION_POSES + [23.4, -10.2, 8.7]
        self.assertGreater(np.linalg.norm(CALIBRATION_POSES.mean(axis=0)), 1.0)
        np.testing.assert_allclose(
            fit_bias_mg(measured), [23.4, -10.2, 8.7], atol=1e-10
        )

    def test_sphere_rejects_gravity_directions_that_are_all_in_one_plane(self):
        theta = np.linspace(0, 2 * np.pi, 6, endpoint=False)
        poses = 1000 * np.column_stack(
            (np.cos(theta), np.sin(theta), np.zeros_like(theta))
        )
        with self.assertRaisesRegex(ValueError, "widely spread"):
            fit_bias_mg(poses)

    def test_corrected_setup_transfers_to_reserved_poses_and_flags_remount(self):
        models = fit_setups(OFFSET_FIXTURE)
        result = validation_error(models, OFFSET_FIXTURE)
        corrected = result[POSE_NAMES[-1]]
        self.assertLess(corrected["max_locked_error_mm"], 0.02)
        self.assertGreater(result[POSE_NAMES[0]]["max_locked_error_mm"], 0.2)
        self.assertGreater(corrected["max_error_after_support_shift_mm"], 0.2)
