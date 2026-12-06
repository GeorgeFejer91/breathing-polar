import unittest

import numpy as np
from benchmark_emowear_back_reference import (
    back_gravity,
    back_projection,
    chest_adjustment,
    trailing_rows,
)
from polar_posture_correction import PostureCorrection


class BackReferenceTests(unittest.TestCase):
    def test_completed_tick_mean_never_uses_future_rows(self):
        time = np.arange(0.01, 0.21, 0.01)
        values = np.column_stack((time, np.zeros(len(time)), np.ones(len(time))))
        mean = trailing_rows(time, values, np.array([0.10, 0.20, 0.40]))
        np.testing.assert_allclose(mean[:2, 0], [0.055, 0.155])
        self.assertTrue(np.isnan(mean[2]).all())

    def test_back_gyro_tracks_rotation_and_restarts_at_an_acceleration_gap(self):
        pitch = np.deg2rad(np.arange(45) * 0.2)
        expected = np.column_stack(
            (np.zeros(len(pitch)), -np.sin(pitch), np.cos(pitch))
        )
        rate = np.tile([-2.0, 0.0, 0.0], (len(expected), 1))
        measured = expected.copy()
        measured[20] = np.nan
        measured[21:] = expected[21:]
        actual = back_gravity(measured, rate)
        self.assertTrue(np.isnan(actual[20]).all())
        np.testing.assert_allclose(actual[:20], expected[:20], atol=1e-12)
        np.testing.assert_allclose(actual[21:], expected[21:], atol=1e-12)

    def test_independent_back_sensor_can_remove_a_shared_lean_during_a_hold(self):
        time = np.arange(600) / 10
        setup_tilt = 0.04 * np.sin(2 * np.pi * 0.4 * time)
        tilt = np.r_[setup_tilt, np.repeat([0.06, -0.06], 40)]
        attitude = np.column_stack((np.zeros(len(tilt)), np.sin(tilt), np.cos(tilt)))
        truth = np.r_[
            0.5 + 0.2 * np.sin(2 * np.pi * 0.1 * time), np.repeat([1.2, -0.2], 40)
        ]
        observed = truth + 3.0 * attitude[:, 1]
        correction, _, retention = back_projection(observed, attitude, slice(0, 600))
        self.assertGreaterEqual(retention, 0.75)
        np.testing.assert_allclose(
            observed[600:] - correction[600:], truth[600:], atol=0.07
        )

    def test_chest_only_map_keeps_settled_voluntary_gain_and_has_no_ceiling(self):
        height = np.linspace(0.1, 0.9, 100)
        setup = np.column_stack((height, height * 2, -height))
        target = np.tile([-0.45, -0.39, 1.40, 1.46], (40, 1)).T.ravel()
        rows = np.column_stack((target, target * 2 + 0.3, -target - 0.1))
        weights = np.array([9.0, -6.0])
        held = (target - chest_adjustment(rows, setup, weights)).reshape(4, 40)
        np.testing.assert_allclose(np.ptp(held, axis=1), 0.0)
        np.testing.assert_allclose(held[[1, 3], 0] - held[[0, 2], 0], 0.06)
        grid = np.column_stack((height, np.ones((len(height), 2))))
        wave = height - chest_adjustment(grid, setup, weights)
        self.assertTrue(np.all(np.diff(wave) >= 0.25 * np.diff(height) - 1e-12))

    def test_live_holds_keep_unclipped_levels_after_reacquiring_input(self):
        angles = np.linspace(-0.15, 0.15, 200)
        xyz = np.column_stack((np.sin(angles), 0.01 * angles**2, np.cos(angles)))
        model = PostureCorrection()
        model.fit(xyz, np.linspace(0, 1, len(xyz)), [1, 0, 0])
        reading = np.array([0.03, -0.003, 1.0])
        target = np.array([-0.50, -0.44, 1.60, 1.66])
        waves = []
        for level in target:
            self.assertTrue(np.isnan(model.step(None, np.nan)))
            waves.append([level - model.step(reading, level) for _ in range(40)])
        levels = np.array(waves)
        np.testing.assert_array_equal(np.ptp(levels, axis=1), 0)
        self.assertLess(levels[0, 0], 0)
        self.assertGreater(levels[-1, 0], 1)
        self.assertTrue(np.all(levels[[1, 3], 0] - levels[[0, 2], 0] >= 0.015 - 1e-12))
