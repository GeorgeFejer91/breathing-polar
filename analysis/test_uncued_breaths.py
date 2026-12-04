import json
import unittest

import numpy as np
from benchmark_uncued_breaths import ROOT, analyze, ordered_pairs, pace_changes, score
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

    def test_pace_changes_require_consecutive_breaths_and_keep_misses_in_denominator(
        self,
    ):
        time = np.arange(302) / 10
        lows = np.array([0.5, 3.5, 8.5, 11.5, 17.5, 20.5, 25.5, 28.5])
        knots = np.sort(np.r_[lows, (lows[1:] + lows[:-1]) / 2])
        levels = np.arange(len(knots)) % 2
        belt = np.interp(time, knots, levels, left=0.25, right=0.25)

        def summarize(wave):
            return score(time, belt, wave, smooth_s=0)["pace_changes"]

        perfect = summarize(belt)
        self.assertGreaterEqual(perfect["eligible"], 5)
        self.assertEqual(perfect["full_cycles"]["recovered"], perfect["eligible"])
        for wave in (np.zeros_like(belt), np.full_like(belt, np.nan)):
            report = summarize(wave)
            self.assertEqual(report["eligible"], perfect["eligible"])
            self.assertEqual(report["troughs_only"]["measurable"], 0)
        # A 4 s clock supplies no period changes, even when some events align.
        fixed = summarize(-np.cos(2 * np.pi * (time - 0.5) / 4))
        self.assertEqual(fixed["eligible"], perfect["eligible"])
        self.assertEqual(fixed["troughs_only"]["recovered"], 0)
        gap = belt.copy()
        gap[(time >= 9) & (time <= 10)] = np.nan
        partial = summarize(gap)
        self.assertEqual(partial["eligible"], perfect["eligible"])
        self.assertLess(partial["full_cycles"]["measurable"], perfect["eligible"])

    def test_pace_changes_distinguish_an_extra_turn_from_a_small_duration_change(self):
        time = np.arange(120) / 10
        ref = np.array([(10, 30, 50), (50, 80, 110)])  # four then six seconds
        common = [slice(0, len(time))]
        paired = {10: 12, 50: 55, 110: 105}  # four-point-three then five
        out = pace_changes(time, ref, ref, paired, [12, 55, 105], common)
        self.assertEqual(out["eligible"], 1)
        self.assertEqual(out["full_cycles"], {"measurable": 1, "recovered": 0})
        self.assertAlmostEqual(out["changes"][0]["polar_period_change_s"], 0.7)
        out = pace_changes(time, ref, [], paired, [12, 30, 55, 105], common)
        self.assertEqual(out["troughs_only"], {"measurable": 0, "recovered": 0})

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
