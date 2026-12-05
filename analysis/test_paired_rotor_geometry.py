import unittest

import numpy as np
from benchmark_paired_rotor_geometry import simulated_drums
from polar_paired_rotor import PairedRotorCalibration
from polar_voluntary_tracker import ThreeLevelCalibration
from scipy.spatial.transform import Rotation


class PairedRotorGeometryTest(unittest.TestCase):
    def setUp(self):
        self.rotor_axes = Rotation.from_euler(
            "zyx", [38, 15, -12], degrees=True
        ).as_matrix()
        self.support_axes = Rotation.from_euler(
            "zyx", [8, -20, 33], degrees=True
        ).as_matrix()
        poses = 1000 * np.array([[1, 0, 0], [0.866, 0.5, 0], [0.866, 0, 0.5]])
        self.support_locked = poses @ self.support_axes
        self.rotor_locked = poses @ self.rotor_axes
        angles = np.array([-0.3, 0.0, 0.3])
        setup = 1000 * np.column_stack((np.cos(angles), np.sin(angles), np.zeros(3)))
        self.rotor = ThreeLevelCalibration.fit(
            *[np.tile(row, (20, 1)) for row in setup @ self.rotor_axes], rotor_axis=True
        )
        self.pair = PairedRotorCalibration.fit(
            self.rotor, self.support_locked, self.rotor_locked
        )

    def test_registered_axes_recover_signed_travel_under_common_motion(self):
        angle = np.array([-1.4, -0.8, 0, 0.6, 1.4])
        support = np.array(
            [
                [800, 400, 500],
                [900, -450, 160],
                [1000, 0, 0],
                [-800, 415, 500],
                [650, -570, -490],
            ]
        )
        x, y, z = support.T
        rotor = np.column_stack(
            (
                x * np.cos(angle) - y * np.sin(angle),
                x * np.sin(angle) + y * np.cos(angle),
                z,
            )
        )
        estimates = self.pair.levels(
            rotor @ self.rotor_axes, support @ self.support_axes
        )
        np.testing.assert_allclose(estimates, 0.5 + angle / 0.6, atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(self.pair.support_to_rotor), 1.0)

    def test_degenerate_setup_and_unobservable_runtime_are_explicit(self):
        with self.assertRaisesRegex(ValueError, "distinct.*poses"):
            PairedRotorCalibration.fit(
                self.rotor,
                np.repeat(self.support_locked[:1], 3, axis=0),
                np.repeat(self.rotor_locked[:1], 3, axis=0),
            )
        # A missing input, gravity along the shaft, or too little in-plane signal.
        base = np.array(
            [[1000, 0, 0], [0, 0, 1000], [100, 0, 1000], [1000, 0, 0]], dtype=float
        )
        rotor = base.copy()
        rotor[0] = np.nan
        estimates = self.pair.levels(rotor @ self.rotor_axes, base @ self.support_axes)
        np.testing.assert_allclose(estimates, [np.nan, np.nan, np.nan, 0.5], atol=1e-12)

    def test_registration_rejects_an_unlocked_pose(self):
        moved = self.rotor_locked.copy()
        moved[2] = self.rotor_locked[1]
        with self.assertRaisesRegex(ValueError, "disagree with a locked drum"):
            PairedRotorCalibration.fit(self.rotor, self.support_locked, moved)

    def test_packet_replay_preserves_wide_holds_and_blanks_unobservable_periods(self):
        result = simulated_drums()
        shared = result["case_results"]["shared motion"]
        registered = shared["paired registered axes"]
        self.assertLess(registered["endpoint_hold_p95_absolute_error_mm"], 0.05)
        self.assertLess(registered["worst_endpoint_hold_range_mm"], 0.05)
        self.assertAlmostEqual(
            registered["minimum_retained_reversal_mm"], 0.48, delta=0.01
        )
        nominal = shared["paired nominal axes"]
        self.assertLess(nominal["minimum_retained_reversal_mm"], 0)
        visibility = result["fit_in_plane_blanking"]
        self.assertEqual(visibility["available_fraction_after_settling_near_shaft"], 0)
        self.assertEqual(visibility["available_fraction_after_recovery"], 1)
        self.assertGreater(visibility["unavailable_ticks_after_support_packet_loss"], 0)
