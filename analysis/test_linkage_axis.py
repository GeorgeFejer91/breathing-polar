import unittest

import numpy as np
from benchmark_linkage_axis import RADIUS_MM, on_clock, raw_linkage, read_linkage


class LinkageAxisTests(unittest.TestCase):
    def test_perpendicular_axle_loses_gravity_contrast_when_supine(self):
        frame = np.repeat(np.eye(3)[None], 4, axis=0)
        travel = np.array([0.0, 3.0, 6.0, -6.0])
        g = np.array([0.0, 0.0, 1.0])
        _, blind = read_linkage(raw_linkage(frame, g, travel, 90), 90)
        self.assertLess(float(blind.max()), 1e-12)
        for axis in (0, 30, 60):
            angle, visible = read_linkage(raw_linkage(frame, g, travel, axis), axis)
            np.testing.assert_allclose(angle - angle[0], travel / RADIUS_MM)
            np.testing.assert_allclose(visible, np.cos(np.deg2rad(axis)))

    def test_upright_motion_retains_direction_and_level_past_setup(self):
        travel = np.repeat([-6.0, -2.0, 0.0, 2.0, 7.0], 108)
        frame = np.repeat(np.eye(3)[None], len(travel), axis=0)
        g = np.array([0.0, 1.0, 0.0])
        raw = raw_linkage(frame, g, travel, 60)
        angles, visible = read_linkage(on_clock(raw, 50, quantized=True), 60)
        means = np.asarray(
            [
                np.mean(angles[a:b])
                for a, b in ((1, 5), (12, 17), (23, 28), (34, 39), (45, 50))
            ]
        )
        self.assertTrue(np.all(np.diff(means) > 0))
        self.assertAlmostEqual(means[-1] * RADIUS_MM, 7.0, places=1)
        self.assertGreater(float(visible.min()), 0.999)
        np.testing.assert_array_equal(angles[45:50], angles[45])

    def test_incomplete_packet_cannot_change_earlier_ticks(self):
        rng = np.random.default_rng(42)
        raw = rng.normal(size=(144, 3))
        for tail_samples in (1, 12):
            np.testing.assert_array_equal(
                on_clock(raw[:111], 8, quantized=True, tail_samples=tail_samples),
                on_clock(raw, 8, quantized=True, tail_samples=tail_samples),
            )

    def test_latest_sample_comes_from_the_last_completed_packet(self):
        raw = np.arange(100, dtype=float)[:, None]
        actual = on_clock(raw, 4, quantized=True, bundle=10, tail_samples=1)
        np.testing.assert_array_equal(actual[:, 0], [29, 39, 49, 59])


if __name__ == "__main__":
    unittest.main()
