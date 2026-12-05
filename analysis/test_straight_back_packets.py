import unittest

import numpy as np
from benchmark_straight_back_packets import (
    ANCHORS,
    ARRIVAL,
    box,
    delivery_clock,
    measure_travel,
    score_transport,
    select_standing_readout,
    standing_readouts,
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

    def test_paired_score_checks_the_full_hold_and_requires_coverage(self):
        clock = np.arange(90) / 10
        moved = np.where(clock >= 5.3, 0.4, 0.0)
        held = np.zeros(90)
        clean = score_transport(clock, moved, held, 1, assess_full_hold=True)
        self.assertTrue(clean["paired_pass"])
        self.assertAlmostEqual(clean["settled_signed_mm"], 0.4)

        held[65:69] = -0.5
        disturbed = score_transport(clock, moved, held, 1, assess_full_hold=True)
        self.assertTrue(disturbed["early"])
        self.assertFalse(disturbed["false_early"])
        self.assertFalse(disturbed["false_step"])
        self.assertTrue(disturbed["false_during_hold"])
        self.assertFalse(disturbed["paired_pass"])

        held[65:69] = np.nan
        missing = score_transport(clock, moved, held, 1, assess_full_hold=True)
        self.assertFalse(missing["full_hold_coverage"])
        self.assertFalse(missing["paired_pass"])

    def test_loss_leaves_a_visible_gap_then_recovers_both_over_range_hold_levels(self):
        holds = box(200, "loss")
        self.assertEqual([hold["command_mm"] for hold in holds], [12, -12])
        for hold in holds:
            short = hold["readouts"]["last 30 ms"]
            self.assertGreater(short["missing_first_2s_ticks"][0], 0)
            self.assertLessEqual(short["worst_last_2s_error_mm"], 0.1)
            self.assertAlmostEqual(short["worst_last_2s_range_mm"], 0)

    def test_missing_camera_interval_omits_complete_packets(self):
        travel = np.repeat([ANCHORS[1], np.nan, ANCHORS[2]], 100)
        clock, output = measure_travel(travel, ANCHORS, 200, 0, "regular")
        self.assertTrue(np.isfinite(output[clock == 1.8]).all())
        self.assertTrue(np.isnan(output[(clock >= 3.0) & (clock <= 4.1)]).all())
        np.testing.assert_allclose(output[clock >= 5.3], 4, atol=1e-4)

    def test_standing_selection_uses_the_worse_development_delivery(self):
        scores = {
            "200 Hz regular live direct": {"control_score": 0.95},
            "200 Hz jitter live direct": {"control_score": 0.70},
            "200 Hz regular last 30 ms": {"control_score": 0.88},
            "200 Hz jitter last 30 ms": {"control_score": 0.84},
            "100 Hz regular live direct": {"control_score": 0.99},
            "100 Hz jitter live direct": {"control_score": 0.98},
        }
        self.assertEqual(select_standing_readout(scores), "last 30 ms")

    def test_partial_lead_preserves_steady_levels_and_missing_ticks(self):
        outputs = np.array([[-8, -8, -8, -8], [np.nan] * 4, [1, 5, 2, 4], [8, 8, 8, 8]])
        readouts = standing_readouts(outputs)
        np.testing.assert_array_equal(readouts["live lead 25%"], [-8, np.nan, 2, 8])
        np.testing.assert_array_equal(readouts["live lead 50%"], [-8, np.nan, 3, 8])


if __name__ == "__main__":
    unittest.main()
