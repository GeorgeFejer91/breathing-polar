import unittest

import numpy as np
from benchmark_overrange_posture_setup import fit_overrange_checks
from polar_depth_posture import PostureAnchorTable
from polar_voluntary_tracker import ThreeLevelCalibration


def pose(level, side, count=24):
    vector = [np.tan((level - 0.5) * 0.05), np.tan(side), 1.0]
    return np.tile(vector, (count, 1))


class OverrangeSetupTest(unittest.TestCase):
    def setUp(self):
        scale = ThreeLevelCalibration.fit(*(pose(level, 0) for level in (0, 0.5, 1)))
        self.table = PostureAnchorTable(
            scale, (-0.06, 0.06), ((-0.025, -0.025), (0.0, 0.0), (0.025, 0.025))
        )
        self.probes = (
            (pose(-0.20, -0.05, 29), pose(-0.30, 0), pose(-0.30, 0.05, 27)),
            (pose(1.30, -0.05), pose(1.30, 0), pose(1.30, 0.05)),
        )

    def test_tail_gain_preserves_the_setup_levels_and_restores_a_change(self):
        readout, accepted = fit_overrange_checks(self.table, self.probes, self.probes)
        self.assertEqual(accepted, (True, False))
        inside = np.vstack([pose(x, -0.05, 1) for x in (0, 0.25, 0.5, 0.75, 1)])
        np.testing.assert_array_equal(readout.levels(inside), self.table.levels(inside))
        below = np.vstack([pose(x, -0.05, 1) for x in (-0.40, -0.20, -0.10)])
        np.testing.assert_allclose(readout.levels(below), [-0.60, -0.30, -0.15])

    def test_an_independent_disagreement_keeps_the_existing_tail(self):
        repeat = (
            (pose(-0.38, -0.05), pose(-0.30, 0), pose(-0.30, 0.05)),
            self.probes[1],
        )
        readout, accepted = fit_overrange_checks(self.table, self.probes, repeat)
        self.assertEqual(accepted, (False, False))
        np.testing.assert_array_equal(
            readout.levels(pose(-0.40, -0.05)), self.table.levels(pose(-0.40, -0.05))
        )
