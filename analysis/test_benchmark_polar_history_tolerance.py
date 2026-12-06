import unittest

import numpy as np
from benchmark_polar_history_tolerance import (
    disjoint_failures,
    mismatch,
    pair_distance,
    required_sensitivity,
)


class HistoryToleranceTests(unittest.TestCase):
    def test_reference_gap_gives_exact_floor_and_attaining_fit(self):
        distance = pair_distance(np.array([0, 5, 15], dtype=float)[:, None, None])
        reference = np.array([0.0, 0.40, 0.65])
        result = mismatch(reference, distance, 0.02)
        self.assertAlmostEqual(result["minimum_max_error"], 0.175)
        self.assertAlmostEqual(np.max(abs(result["witness"] - reference)), 0.175)
        self.assertTrue(
            np.all(
                pair_distance(result["witness"][:, None, None])
                <= 0.02 * distance + 1e-12
            )
        )
        self.assertAlmostEqual(required_sensitivity(reference, distance, 0.1), 0.04)

    def test_same_history_may_be_resolved_by_different_marked_rest_input(self):
        reference = np.array([0.0, 0.4])
        distance = np.zeros((2, 2))
        self.assertIsNone(required_sensitivity(reference, distance, 0.1))
        # A separately available, fixed setup feature allows a bounded change.
        anchor_distance = np.array([[0, 0.3], [0.3, 0]])
        self.assertEqual(
            required_sensitivity(reference, distance, 0.1, anchor_distance), 0.0
        )
        self.assertAlmostEqual(
            mismatch(reference, distance, 0.02, anchor_distance)["minimum_max_error"],
            0.05,
        )

    def test_rms_distance_compares_vectors_at_corresponding_times(self):
        vectors = np.array([[[0.0, 0.0], [3.0, 4.0]], [[3.0, 4.0], [0.0, 0.0]]])
        self.assertAlmostEqual(pair_distance(vectors)[0, 1], 5.0)

    def test_disjoint_pairs_each_require_a_different_failed_endpoint(self):
        reference = np.array([0.0, 0.05, 0.55, 0.60])
        self.assertEqual(disjoint_failures(reference, np.zeros((4, 4)), 0.1), 2)
        self.assertEqual(disjoint_failures(reference, np.ones((4, 4)), 0.1), 0)


if __name__ == "__main__":
    unittest.main()
