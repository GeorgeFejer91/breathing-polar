import unittest

import numpy as np
from benchmark_emowear_transfer import (
    METHODS,
    OUTCOMES,
    native_projection,
    release_packets,
    scale_levels,
    score_group,
    simulated_holds,
)


class EmoWearTransferTests(unittest.TestCase):
    def test_packet_values_only_appear_after_the_last_sample(self):
        time = np.arange(72) / 100
        data = np.column_stack((np.arange(72), np.ones(72), np.zeros(72)))
        ended, averages = release_packets(time, data)
        np.testing.assert_allclose(ended, [0.35, 0.71])
        np.testing.assert_allclose(averages[:, 0], [29.5, 65.5])
        grid = native_projection(ended, averages, np.array([0.3, 0.4, 0.7, 0.8]))
        self.assertTrue(np.isnan(grid[0]).all())
        self.assertTrue(np.array_equal(grid[1], grid[2]))
        self.assertGreater(grid[3, 0], grid[2, 0])

    def test_static_scale_preserves_high_and_low_holds(self):
        setup = np.linspace(0, 1, 21)
        held = np.repeat([-0.5, -0.44, 1.5, 1.44], 40)
        score = scale_levels(held, setup)
        self.assertLess(score[0], 0)
        self.assertGreater(score[80], 1)
        self.assertTrue(np.all(np.ptp(score.reshape(4, 40), axis=1) == 0))
        self.assertAlmostEqual(score[40] - score[0], 0.06 / 0.9)
        self.assertAlmostEqual(score[120] - score[80], -0.06 / 0.9)

    def test_quiet_window_is_scored_even_without_full_breath_turns(self):
        clock = np.arange(140) / 10
        belt = np.linspace(0.35, 0.42, len(clock))
        scores, eligible, quiet = score_group(
            clock, belt, np.tile(belt[:, None], (1, len(METHODS))), [(0, 14)]
        )
        self.assertEqual(eligible, 1)
        np.testing.assert_allclose(scores[0, :, OUTCOMES.index("r")], 1)
        self.assertTrue(np.isnan(scores[0, :, OUTCOMES.index("rise_gain")]).all())
        self.assertTrue(quiet.all())

    def test_simulation_keeps_small_changes_after_a_second_at_both_extremes(self):
        for readout in simulated_holds().values():
            self.assertLess(readout["max_error_after_1_s"], 0.02)
            low, higher, high, lower = readout["settled_levels"]
            self.assertLess(low, 0)
            self.assertGreater(high, 1)
            self.assertGreater(higher - low, 0.05)
            self.assertGreater(high - lower, 0.05)


if __name__ == "__main__":
    unittest.main()
