import unittest

import numpy as np
from benchmark_tilt_neighbors import (
    BLOCK,
    closest_trajectory,
    covered_blocks,
    level_change,
    nearest_histories,
    summary,
)


def tilt(deg):
    radians = np.deg2rad(deg)
    return np.stack((np.sin(radians), np.zeros_like(radians), np.cos(radians)), axis=-1)


class TiltNeighborTests(unittest.TestCase):
    def test_history_in_physical_degrees_and_distinct_context(self):
        # The second window is identical but comes from the same trial.
        # The third is close only at the last tick, the fourth across the full history.
        directions = tilt(np.array([[0, 0], [0, 0], [4, 0], [2, 2]]))
        labels = np.array(["A", "A", "B", "C"])
        instant, distances = nearest_histories(directions, labels, 1)
        self.assertEqual(instant[0], 2)
        self.assertEqual(distances[0], 0)
        other, distances = nearest_histories(directions, labels, 2)
        self.assertEqual(other[0], 3)
        self.assertAlmostEqual(distances[0], 2)
        tied, tie_distances = nearest_histories(directions[:3], labels[:3], 2)
        self.assertEqual(tied[2], 0)  # tie with another eligible query; earliest wins
        self.assertAlmostEqual(tie_distances[2], np.sqrt(8))
        with self.assertRaises(ValueError):
            nearest_histories(directions, labels, 3)
        with self.assertRaises(ValueError):
            nearest_histories(directions, np.array(["A"] * 4), 2)

    def test_excludes_stale_and_pre_marker_samples_without_refilling_gaps(self):
        ticks = np.arange(3 * BLOCK + 4)
        fresh = np.ones(len(ticks), dtype=bool)
        fresh[BLOCK + 2] = False
        first_raw = ticks / 10 - 0.1
        accepted, before = covered_blocks(ticks, fresh, first_raw, 0)
        self.assertEqual(before, 3)
        np.testing.assert_array_equal(accepted, [ticks[2 * BLOCK : 3 * BLOCK]])
        with self.assertRaises(ValueError):
            covered_blocks(np.delete(ticks, 3), fresh, first_raw, 0)

    def test_endpoint_and_change_do_not_bridge_missing_signal(self):
        values = np.tile(np.arange(BLOCK, dtype=float), (3, 1))
        values[1, 25] = np.nan
        values[2, -1] = np.nan
        level, movement = level_change(values)
        np.testing.assert_allclose(level, [37, 37, np.nan], equal_nan=True)
        np.testing.assert_allclose(movement, [15, np.nan, np.nan], equal_nan=True)
        labels = np.array(["A", "B", "C"])
        other = np.array([2, 2, 0])
        scored = summary(
            [True, True, True],
            other,
            np.zeros(3),
            labels,
            labels,
            level,
            movement,
            level,
        )
        self.assertEqual(scored["queries"], 3)
        self.assertEqual(scored["scored_level_pairs"], 0)
        self.assertIsNone(scored["abs_belt_level_difference"])
        self.assertEqual(scored["unique_pairs"], 2)

    def test_trace_uses_exact_two_seconds_of_the_chosen_pair(self):
        t = np.tile(np.arange(BLOCK, dtype=float) / 10, (2, 1)) + [[10], [50]]
        degrees = np.zeros_like(t)
        degrees[1, :-1] = 4
        data = (
            np.array(["A", "B"]),
            np.array(["paced", "uncued"]),
            t,
            tilt(degrees),
            t + 5,
            t / 2,
            {},
            3,
        )
        trace = closest_trajectory(data, 1, 0)
        np.testing.assert_allclose(trace["relative_s"], np.arange(-19, 1) / 10)
        np.testing.assert_allclose(trace["angle_deg"], [4] * 19 + [0], atol=1e-8)
        self.assertAlmostEqual(trace["rms_deg"], np.sqrt(19 * 16 / 20))
        self.assertEqual([s["context"] for s in trace["pair"]], ["A", "B"])
        for i, row in enumerate(trace["pair"]):
            np.testing.assert_array_equal(row["vernier"], t[i, -20:] + 5)
            np.testing.assert_array_equal(row["matched"], t[i, -20:] / 2)
            self.assertEqual(row["start_s"], t[i, -20])
            self.assertEqual(row["end_s"], t[i, -1])


if __name__ == "__main__":
    unittest.main()
