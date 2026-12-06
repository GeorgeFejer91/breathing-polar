import unittest

from benchmark_chest_array_posture_placement import (
    choose_fixed_site,
    choose_setup_site,
    expected_hold_error,
)
from polar_voluntary_tracker import ThreeLevelCalibration


class ChestArrayPosturePlacementTests(unittest.TestCase):
    def test_setup_only_selection_favors_the_smaller_predicted_height_error(self):
        narrow = ThreeLevelCalibration((0, 0, 1), (0, 1, 0), -0.02, 0.02)
        wide = ThreeLevelCalibration((0, 0, 1), (0, 1, 0), -0.04, 0.04)
        self.assertAlmostEqual(
            expected_hold_error(narrow), 2 * expected_hold_error(wide)
        )
        self.assertEqual(choose_setup_site({9: narrow, 14: wide}), 14)
        self.assertIsNone(choose_setup_site({}))

    def test_fixed_selection_does_not_trade_away_development_hold_passes(self):
        scores = {
            13: {"wearers": 4, "worst_axis_r": 0.83, "joint_passes": 20},
            12: {"wearers": 4, "worst_axis_r": 0.95, "joint_passes": 19},
            14: {"wearers": 4, "worst_axis_r": 0.9, "joint_passes": 20},
            15: {"wearers": 3, "worst_axis_r": 0.99, "joint_passes": 21},
        }
        self.assertEqual(choose_fixed_site(scores), 14)


if __name__ == "__main__":
    unittest.main()
