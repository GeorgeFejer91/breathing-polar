import unittest

import numpy as np
from benchmark_setup_arc import (
    ARC,
    CHORD,
    PARENT,
    path_coordinate,
    readouts,
    setup_knots,
)
from benchmark_setup_tempo import simulated
from test_stage_centers import fixture


class SetupArcTests(unittest.TestCase):
    def test_terminal_rays_extend_but_corner_can_hide_real_motion(self):
        knots = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0]], dtype=float)
        points = np.array(
            [[-2, 0, 0], [0.5, 0.1, 0], [2, -1, 0], [2, -2, 0], [1, 4, 0]]
        )
        np.testing.assert_allclose(path_coordinate(points, knots), [-2, 0.5, 1, 1, 5])
        np.testing.assert_allclose(
            path_coordinate(points[[0, -1]], knots[[0, -1]]),
            [-np.sqrt(2), 5 / np.sqrt(2)],
        )
        with self.assertRaisesRegex(ValueError, "collapsed"):
            path_coordinate(points, np.repeat(knots[:1], 2, axis=0))

    def test_setup_requires_both_breaths_and_each_height_bin(self):
        cue = 0.25 * np.sin(np.arange(200) * np.pi / 50)
        orientation = np.column_stack((np.sin(cue), 0 * cue, np.cos(cue)))
        knots = setup_knots(orientation, cue)
        self.assertEqual(knots.shape, (5, 3))
        self.assertTrue((np.diff(knots[:, 0]) > 0).all())
        np.testing.assert_allclose(np.linalg.norm(knots, axis=1), 1)
        with self.assertRaisesRegex(ValueError, "Every instruction bin"):
            setup_knots(orientation, np.r_[cue[:100], np.zeros(100)])
        with self.assertRaisesRegex(ValueError, "finite"):
            setup_knots(orientation[:-1], cue)

    def test_synthetic_hold_and_small_commands(self):
        results = simulated(lambda *args: readouts(*args, 0.0, 20.0)[0])
        for name in (CHORD, ARC, PARENT):
            levels = results[name]
            self.assertGreater(levels["high"]["last_level"], 1.5)
            self.assertLess(levels["low"]["last_level"], -0.5)
            self.assertAlmostEqual(levels["middle"]["last_level"], 0.5, places=5)
            self.assertAlmostEqual(levels["small_up"]["last_level"], 0.560, places=3)
            self.assertAlmostEqual(levels["small_down"]["last_level"], 0.440, places=3)
            self.assertLess(max(v["last_second_spread"] for v in levels.values()), 7e-6)

    def test_prefix_and_stale_ticks(self):
        packet, xyz, setup, clock, rest, start = fixture()
        keep = (packet < 40) | (packet >= 44)
        packet, xyz = packet[keep], xyz[keep]

        def run(x):
            return readouts(packet, x, setup, clock, rest, start, start, 40)[0]

        before = run(xyz)
        changed = xyz.copy()
        changed[packet >= 48] *= [1, -1, -1]
        after = run(changed)
        for name in before:
            self.assertTrue(np.isnan(before[name][clock < 40]).all())
            self.assertTrue(np.isnan(before[name][(clock >= 41) & (clock < 44)]).all())
            self.assertTrue(
                np.isfinite(before[name][(clock >= 44) & (clock < 48)]).all()
            )
            np.testing.assert_array_equal(
                before[name][clock < 48], after[name][clock < 48]
            )
            self.assertFalse(
                np.allclose(before[name][clock >= 49], after[name][clock >= 49])
            )
