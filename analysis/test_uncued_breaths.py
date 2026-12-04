import json
import unittest

import numpy as np
from benchmark_uncued_breaths import ROOT, analyze, ordered_pairs, score
from reconstruct_pilot_feedback import read_recording


def graded_trace():
    time = np.arange(302) / 10
    lows = np.arange(0.5, 31, 4)
    highs = lows + 2
    knots = np.column_stack((lows, highs)).ravel()
    values = np.column_stack(
        (np.zeros(len(lows)), [0.8, 0.45, 1, 0.7, 0.35, 0.9, 0.55, 0.65])
    ).ravel()
    return time, np.interp(time, knots, values, left=0.2)


class UncuedBreathTests(unittest.TestCase):
    def test_native_baselines_reproduce_each_wearers_counts_and_depth_rank(self):
        files = sorted((ROOT / "data/xdf-csv").glob("*/metadata.json"))
        if not files:
            self.skipTest("Original native pilots unavailable")
        # In fast / gain / matched order, cover the fit and the independent event audit.
        original = [
            (27, (0.650, 0.815, 0.817), (29, 26, 27)),
            (17, (0.659, 0.608, 0.642), (16, 16, 15)),
        ]
        for f, (count, ranks, matches) in zip(files, original, strict=True):
            methods = analyze(read_recording(f.parent))["methods"]
            for name, rank, matched in zip(
                ("fast", "gain", "matched"), ranks, matches, strict=True
            ):
                group = methods[name]["primary"]
                self.assertEqual(len(group["cycles"]), count)
                self.assertEqual(group["peaks"]["matched"], matched)
                self.assertAlmostEqual(
                    group["at_belt_turns"]["rise"]["spearman"], rank, places=3
                )
                self.assertEqual(
                    group["at_belt_turns"]["fall"]["correct_direction"], count
                )

    def test_signed_lag_and_independent_depth_are_measured_separately(self):
        time, belt = graded_trace()
        polar = 1.5 * np.interp(time - 0.4, time, belt) + 0.25
        out = score(time, belt, polar, smooth_s=0, include_cycles=True)
        self.assertAlmostEqual(out["peaks"]["median_signed_s"], 0.4)
        self.assertEqual(out["peaks"]["missed_belt"], 0)
        self.assertEqual(out["peaks"]["extra_polar"], 0)
        for phase in ("rise", "fall"):
            free = out["at_matched_turns"][phase]
            self.assertGreaterEqual(free["n"], 5)
            self.assertAlmostEqual(free["spearman"], 1.0)
            self.assertAlmostEqual(free["median_signed_gain"], 1.5)
            self.assertLess(out["at_belt_turns"][phase]["median_signed_gain"], 1.5)
        self.assertEqual(len(out["cycles"]), out["covered_belt_cycles"])
        for cycle in out["cycles"]:
            self.assertLess(cycle["start_s"], cycle["peak_s"])
            self.assertLess(cycle["peak_s"], cycle["end_s"])

    def test_missing_segment_counts_unmatched_events_without_crossing_the_gap(self):
        time = np.arange(61) / 10
        belt, polar = np.zeros(61), np.zeros(61)
        belt[[10, 34]] = 1
        polar[[15, 35]] = 1
        polar[12:14] = np.nan
        out = score(time, belt, polar, smooth_s=0, include_cycles=True)
        self.assertEqual(out["common_ticks"], 59)
        self.assertEqual(
            (out["peaks"]["belt"], out["peaks"]["polar"], out["peaks"]["matched"]),
            (2, 2, 1),
        )
        self.assertAlmostEqual(out["peaks"]["median_signed_s"], 0.1)
        time, belt = graded_trace()
        polar = belt.copy()
        polar[(time > 9.5) & (time < 10)] = np.nan
        report = score(time, belt, polar, include_cycles=True)
        self.assertGreater(report["belt_cycles"], report["covered_belt_cycles"])
        self.assertTrue(
            all(c["end_s"] <= 9.5 or c["start_s"] >= 10 for c in report["cycles"])
        )
        keep = (time <= 9.5) | (time >= 10)
        jumped = score(time[keep], belt[keep], belt[keep], include_cycles=True)
        self.assertTrue(
            all(c["end_s"] <= 9.5 or c["start_s"] >= 10 for c in jumped["cycles"])
        )

    def test_flat_output_and_incomplete_cycles_remain_visible(self):
        time, belt = graded_trace()
        quiet = score(time, belt, np.zeros_like(belt), include_cycles=True)
        self.assertEqual(quiet["peaks"]["polar"], 0)
        self.assertEqual(quiet["peaks"]["matched"], 0)
        self.assertEqual(quiet["peaks"]["f1"], 0)
        self.assertIsNone(quiet["peaks"]["median_signed_s"])
        for phase in ("rise", "fall"):
            row = quiet["at_belt_turns"][phase]
            self.assertIsNone(row["spearman"])
            self.assertEqual(row["correct_direction"], 0)
            self.assertEqual(row["median_signed_gain"], 0)
        # The first full rise begins outside this crop; its visible peak must
        # count as an event without being reported as a complete breath.
        cropped = time > 1
        partial = score(time[cropped], belt[cropped], belt[cropped], smooth_s=0)
        self.assertLess(partial["belt_cycles"], partial["peaks"]["belt"])
        missing = score(time, belt, np.full_like(belt, np.nan))
        self.assertGreater(missing["belt_cycles"], 0)
        self.assertEqual(missing["covered_belt_cycles"], 0)
        self.assertEqual(missing["peaks"]["missed_belt"], quiet["peaks"]["belt"])
        json.dumps(missing, allow_nan=False)

    def test_one_to_one_matching_takes_best_ordered_maximum_and_never_reuses_a_turn(
        self,
    ):
        t = np.arange(100) / 10
        result = ordered_pairs([10, 17], [4, 13], t, 0.6)
        self.assertEqual(result, {10: 4, 17: 13})
        result = ordered_pairs([10, 14], [13], t, 0.6)
        self.assertEqual(result, {14: 13})


if __name__ == "__main__":
    unittest.main()
