import unittest

import numpy as np
from benchmark_turn_levels import assess_trial, decompose, paired_errors
from benchmark_volitional_feedback import OUTCOMES, vernier_scores


class TurnLevelTests(unittest.TestCase):
    def test_midpoint_separates_common_displacement_from_depth_with_signed_errors(self):
        belt = np.array([-0.4, 0.8, -0.2, 0.5])
        hi, lo = np.array([1, 3]), np.array([0, 2])
        err = np.array([[0.3, 0.3, -0.3, -0.3], [-0.3, 0.3, -0.3, 0.3]])
        wave = np.column_stack((belt, belt[:, None] + err.T))
        exact, common, depth = (decompose(v) for v in paired_errors(belt, wave, hi, lo))
        self.assertIsNone(exact["midpoint_share"])
        self.assertAlmostEqual(common["midpoint_share"], 1.0)
        self.assertAlmostEqual(common["endpoint_rmse"], 0.3)
        self.assertAlmostEqual(common["signed_midpoint"], 0.0)
        self.assertAlmostEqual(depth["midpoint_share"], 0.0)
        self.assertAlmostEqual(depth["signed_half_depth"], 0.3)
        self.assertAlmostEqual(depth["half_depth_rmse"], 0.3)

    def test_all_turn_mae_preserves_vernier_scorer_and_counts_directions_independently(
        self,
    ):
        time = np.arange(400) / 10
        belt = np.sin(2 * np.pi * time / 10)
        wave = np.column_stack((0.8 * belt + 0.6, 1.2 * belt + 0.1))
        direct, pairs, counts = assess_trial(belt, wave)
        np.testing.assert_array_equal(counts, [4, 4, 3, 4])
        expected = vernier_scores(belt, wave)
        np.testing.assert_allclose(
            direct[:, 4:],
            expected[
                :,
                [
                    OUTCOMES.index("upper_mae_at_vernier_peak"),
                    OUTCOMES.index("lower_mae_at_vernier_trough"),
                ],
            ],
        )
        np.testing.assert_allclose(pairs[2], (3 * pairs[0] + 4 * pairs[1]) / 7)
        self.assertLess(decompose(pairs[2, 0])["signed_half_depth"], 0.0)
        self.assertGreater(decompose(pairs[2, 1])["signed_half_depth"], 0.0)


if __name__ == "__main__":
    unittest.main()
