import unittest

import numpy as np
from benchmark_chest_array import LOWER_MIDLINE
from benchmark_chest_array_setup_placement import (
    choose_site,
    placement_ranking,
    setup_quality,
)
from polar_voluntary_tracker import ThreeLevelCalibration


class SetupPlacementTests(unittest.TestCase):
    def test_quality_requires_clear_motion_in_both_halves(self):
        time = np.arange(300) / 10
        steady = 0.02 * np.sin(2 * np.pi * 0.2 * time)
        fading = steady.copy()
        fading[150:] *= 0.1
        off_axis = 0.02 * np.sin(2 * np.pi * 0.4 * time)
        quiet = np.zeros_like(steady)
        self.assertGreater(setup_quality(steady, quiet), setup_quality(fading, quiet))
        self.assertGreater(
            setup_quality(steady, quiet), setup_quality(steady, off_axis)
        )
        self.assertEqual(setup_quality(quiet, quiet), 0)

    def test_ties_keep_the_planned_site_and_other_sites_can_win(self):
        nearby = LOWER_MIDLINE + 1
        self.assertEqual(choose_site({nearby: 1.0, LOWER_MIDLINE: 1.0}), LOWER_MIDLINE)
        self.assertEqual(choose_site({nearby: 1.5, LOWER_MIDLINE: 1.0}), nearby)

    def test_motion_after_calibration_cannot_change_site_rank(self):
        time = np.arange(600) / 10
        angle = 0.02 * np.sin(2 * np.pi * 0.2 * time)
        xyz = np.column_stack((np.cos(angle), np.sin(angle), np.zeros_like(angle)))
        model = ThreeLevelCalibration((1, 0, 0), (0, 1, 0), -0.02, 0.02)
        expected = placement_ranking(model, time, time, xyz)
        xyz[time >= 35, 1] = 0.1
        self.assertEqual(placement_ranking(model, time, time, xyz), expected)


if __name__ == "__main__":
    unittest.main()
