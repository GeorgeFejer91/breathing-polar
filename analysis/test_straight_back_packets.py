import unittest

import numpy as np
from benchmark_straight_back_packets import (
    ARRIVAL,
    box,
    delivery_clock,
    score_transport,
)


class StraightBackPacketsTest(unittest.TestCase):
    def test_loss_omits_whole_packets_and_delay_preserves_order(self):
        endpoints = np.arange(20) * 180_000_000
        for schedule in ARRIVAL:
            kept, receipts = delivery_clock(endpoints, schedule, transition=1.5)
            source = endpoints[kept] / 1e9
            self.assertTrue(np.all(np.diff(receipts) > 0))
            self.assertTrue(np.all(receipts >= source))
            self.assertTrue(np.all(receipts - source <= 0.161))
            self.assertEqual(
                len(receipts), len(endpoints) if schedule != "loss" else 14
            )
            if schedule == "loss":
                self.assertFalse(np.any((source >= 1.4) & (source < 2.35)))

    def test_blanking_counts_as_missing_and_brief_overshoot_is_not_detection(self):
        clock = np.arange(90) / 10
        output = np.zeros(90)
        output[51] = 0.40
        output[54:61] = np.nan
        output[63:] = 0.32
        row = score_transport(clock, output, np.zeros(90), 1)
        self.assertAlmostEqual(row["response_s"], 1.5)
        self.assertAlmostEqual(row["available_first_2s"], 0.65)
        self.assertTrue(row["seen"])
        self.assertFalse(row["false_step"])
        self.assertFalse(row["early"])

    def test_control_excursion_counts_even_if_it_returns_to_baseline(self):
        clock = np.arange(90) / 10
        held = np.zeros(90)
        held[52:55] = -0.5
        row = score_transport(clock, np.zeros(90), held, 1)
        self.assertTrue(row["false_early"])
        self.assertFalse(row["false_step"])

    def test_loss_leaves_a_visible_gap_then_recovers_both_over_range_hold_levels(self):
        holds = box(200, "loss")
        self.assertEqual([hold["command_mm"] for hold in holds], [12, -12])
        for hold in holds:
            short = hold["readouts"]["last 30 ms"]
            self.assertGreater(short["missing_first_2s_ticks"][0], 0)
            self.assertLessEqual(short["worst_last_2s_error_mm"], 0.1)
            self.assertAlmostEqual(short["worst_last_2s_range_mm"], 0)


if __name__ == "__main__":
    unittest.main()
