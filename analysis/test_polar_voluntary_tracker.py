import unittest

import numpy as np
from polar_voluntary_tracker import CausalReadout, ThreeLevelCalibration


def axes(angle):
    a = np.asarray(angle)
    return 1000 * np.column_stack((np.sin(a), np.zeros_like(a), np.cos(a)))


def anchor(angle):
    return axes(np.full(20, angle))


class VoluntaryPolarTrackerTest(unittest.TestCase):
    def setUp(self):
        self.calibration = ThreeLevelCalibration.fit(
            anchor(-0.02), anchor(0.005), anchor(0.035)
        )

    def test_setup_sets_sign_and_both_depth_scales_without_a_ceiling(self):
        input_vectors = axes(np.array([-0.07, -0.02, 0.005, 0.035, 0.08]))
        levels = [self.calibration.level(vector) for vector in input_vectors]
        np.testing.assert_allclose(levels[1:4], [0, 0.5, 1], atol=1e-12)
        self.assertLess(levels[0], 0)
        self.assertGreater(levels[-1], 1)
        self.assertTrue(np.all(np.diff(levels) > 0))

    def test_degenerate_or_reversed_setup_is_rejected(self):
        with self.assertRaises(ValueError):
            ThreeLevelCalibration.fit(anchor(-0.02), anchor(0.035), anchor(0.035))
        with self.assertRaises(ValueError):
            ThreeLevelCalibration.fit(anchor(-0.001), anchor(0.0), anchor(0.001))

    def test_setup_fails_when_noise_makes_the_three_levels_overlap(self):
        noise = np.linspace(-0.04, 0.04, 45)
        with self.assertRaisesRegex(ValueError, "overlap"):
            ThreeLevelCalibration.fit(axes(-0.02 + noise), axes(noise), axes(0.03 + noise))

    def test_dropouts_never_move_the_anchor_or_hold_a_stale_level(self):
        reader = CausalReadout(self.calibration, 100)
        reader.observe(1.0, np.linspace(0.81, 1.0, 20), anchor(0.035))
        self.assertIsNone(reader.step(0.99))
        self.assertAlmostEqual(reader.step(1.0), 1)
        self.assertIsNone(reader.step(1.8))
        reader.observe(2.0, np.linspace(1.81, 2.0, 20), anchor(-0.02))
        self.assertAlmostEqual(reader.step(2.0), 0)
        reader.observe(3.0, np.linspace(2.01, 2.20, 20), anchor(0.035))
        self.assertIsNone(reader.step(3.0))
        self.assertIs(reader.calibration, self.calibration)

    def test_real_time_uses_received_rows_and_tracks_varied_holds(self):
        reader = CausalReadout(self.calibration, 100)
        time = np.arange(600) / 10
        angles = np.interp(
            time,
            [0, 4, 8, 12, 16, 18, 22, 23, 27, 35, 40, 45, 50, 60],
            [
                -0.02,
                0.055,
                0.055,
                -0.04,
                -0.04,
                0.005,
                0.005,
                0.035,
                0.035,
                -0.025,
                -0.025,
                0.048,
                0.048,
                0.048,
            ],
        )
        available = np.arange(0, len(time), 3)
        measured = []
        for i, t in enumerate(time):
            if i in available:
                # Sources can backdate rows within a received chunk.
                stamps = t + np.arange(-35, 1) / 100
                reader.observe(t, stamps, axes(np.interp(stamps, time, angles)))
            measured.append(reader.step(t))
        level = np.array(measured)
        self.assertGreater(np.corrcoef(angles, level)[0, 1], 0.98)
        for start, end, angle in [
            (4.8, 8, 0.055),
            (12.8, 16, -0.04),
            (18.8, 22, 0.005),
            (45.8, 58, 0.048),
        ]:
            target = self.calibration.level(axes(angle)[0])
            self.assertLess(
                np.max(np.abs(level[(time >= start) & (time < end)] - target)), 0.02
            )
