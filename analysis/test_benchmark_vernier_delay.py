import unittest

import numpy as np
from benchmark_vernier_delay import (
    ADVANCE_TICKS,
    DELAY_TICKS,
    common_trial,
    modeled_holds,
    replay_packets,
)


class VernierDelayTest(unittest.TestCase):
    def test_packets_only_expose_arrived_samples_and_blank_stale_levels(self):
        clock = np.array([0.06, 0.16, 0.44, 0.46, 1.12])
        capture = np.array([0.05, 0.35])
        value = np.array([1.25, -0.5])
        output = replay_packets(clock, capture, value, 0.10)
        np.testing.assert_array_equal(output, [np.nan, 1.25, 1.25, -0.5, np.nan])
        np.testing.assert_array_equal(
            output[:3], replay_packets(clock[:3], capture[:1], value[:1], 0.10)
        )

    def test_all_shifts_use_the_same_trial_interior(self):
        belt = np.arange(460, dtype=float)
        polar = -belt
        take = np.arange(20, 430)
        target, attempts = common_trial(take, (20, 430), belt, polar, belt[:, None])
        np.testing.assert_array_equal(target, np.arange(35, 415))
        np.testing.assert_array_equal(attempts[:, :16], target[:, None] - DELAY_TICKS)
        np.testing.assert_array_equal(
            attempts[:, -31:], -(target[:, None] + ADVANCE_TICKS)
        )

    def test_delay_changes_entry_and_preserves_a_small_settled_continuation(self):
        result = modeled_holds()
        self.assertEqual(result["0.0"]["worst_first_second_mae"], 0)
        self.assertGreater(result["0.5"]["worst_first_second_mae"], 0.10)
        self.assertEqual(result["1.5"]["worst_fourth_second_mae"], 0)
        self.assertAlmostEqual(result["1.5"]["small_low_change_gain"], 1)
