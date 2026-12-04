import unittest
from types import SimpleNamespace

import numpy as np
from benchmark_paired_deviations import (
    LAG_TICKS,
    best_lag,
    evaluate,
    lag_profile,
    larger_breaths,
    matched_indices,
    pair_scores,
    sustained_level_gains,
    timing_diagnostic,
)


class PairedDeviationTests(unittest.TestCase):
    def test_native_clock_half_step_ties_match_one_to_one_without_extending_coverage(
        self,
    ):
        def trial(stamps, use):
            return SimpleNamespace(elapsed_ms=np.asarray(stamps), score_span=use)

        a = trial(np.arange(0, 1000, 100), slice(1, 10))
        b = trial(np.arange(50, 1050, 100), slice(1, 8))
        ia, ib = matched_indices(a, b)
        np.testing.assert_array_equal(ia, np.arange(2, 9))
        np.testing.assert_array_equal(ib, np.arange(1, 8))
        self.assertTrue(np.all(a.elapsed_ms[ia] - b.elapsed_ms[ib] == 50))
        with self.assertRaisesRegex(ValueError, "10 Hz"):
            matched_indices(a, trial([0, 100, 201], slice(None)))

    def test_separates_same_cue_correlation_gain_level_offset_and_swapping(self):
        t = np.arange(400) * 100.0
        cue = 0.5 + 0.2 * np.sin(t * (2 * np.pi / 10000))
        cues = np.column_stack((cue, cue))
        first = cue + 0.2 * np.sin(t * 0.00131)
        second = cue + 0.1 * np.cos(t * 0.00094)
        belts = np.column_stack((first, second))
        close = pair_scores(t, t, cues, belts, belts)
        self.assertAlmostEqual(close["delta_r"], 1.0)
        self.assertAlmostEqual(close["delta_slope"], 1.0)
        self.assertAlmostEqual(close["cue_adjusted_delta_r"], 1.0)
        self.assertGreater(close["swap_rmse_advantage"], 0)
        flipped = pair_scores(t, t, cues, belts, belts[:, ::-1])
        self.assertAlmostEqual(flipped["delta_r"], -1.0)
        self.assertLess(flipped["swap_rmse_advantage"], 0)
        scaled = pair_scores(t, t, cues, belts, 2 * belts + np.array([0.5, -0.5]))
        self.assertAlmostEqual(scaled["delta_r"], 1.0)
        self.assertAlmostEqual(scaled["delta_slope"], 2.0)
        self.assertAlmostEqual(
            scaled["signed_mean_level_difference_error"], 1 + np.mean(first - second)
        )
        template = pair_scores(t, t, cues, belts, cues)
        self.assertIsNone(template["delta_r"])
        self.assertEqual(template["delta_slope"], 0)
        self.assertAlmostEqual(template["swap_rmse_advantage"], 0)

    def test_partial_score_removes_recorded_cue_mismatch_without_fitting_predictions(
        self,
    ):
        t = np.arange(400) * 100.0
        dcue = np.cos(np.arange(400) * 0.03)
        body = np.sin(np.arange(400) * 0.09)
        cues = np.column_stack((dcue, np.zeros(len(t))))
        belts = np.column_stack((body + 0.7 * dcue, np.zeros(len(t))))
        attempts = np.column_stack((1.3 * body + 2 * dcue, np.zeros(len(t))))
        score = pair_scores(t, t, cues, belts, attempts)
        self.assertAlmostEqual(score["cue_adjusted_delta_slope"], 1.3)
        self.assertAlmostEqual(score["cue_adjusted_delta_r"], 1.0)
        self.assertIsNone(pair_scores(t, t, cues, belts, cues)["cue_adjusted_delta_r"])

    def test_depth_and_level_windows_need_actual_reference_evidence(self):
        t = np.arange(400) * 100.0
        x = np.sin(t * 2 * np.pi / 10000)
        # Changes in level alone must not count as changes in depth.
        b = np.column_stack((x + 0.4, x))
        self.assertEqual(larger_breaths(t, t, b, b), ([], []))
        b[:100, 0] += 0.4 * x[:100]
        reference, gains = larger_breaths(t, t, b, 2 * b)
        self.assertEqual(len(reference), 1)
        self.assertAlmostEqual(gains[0], 2)
        d = np.zeros(len(t))
        d[:20] = 0.1
        d[20:30] = 0.1
        d[40:50] = -0.12
        d[50:60] = 0.12
        np.testing.assert_allclose(sustained_level_gains(t, t, d, 0.5 * d), [0.5])
        mask = t >= 300
        self.assertEqual(sustained_level_gains(t[mask], t[mask], d[mask], d[mask]), [])

    def test_coverage_and_original_attempt_identity_are_maintained(self):
        t = np.arange(400) * 100.0
        cue = 0.5 + 0.2 * np.sin(t * 2 * np.pi / 10000)
        a, b = [
            SimpleNamespace(
                pilot=1,
                number=n,
                condition="normal",
                repeat=r,
                elapsed_ms=t,
                score_span=slice(None),
                references=np.column_stack(
                    (cue, cue + np.sin(t * (0.001 + n * 0.00002)))
                ),
            )
            for n, r in ((12, 5), (21, 6))
        ]
        estimates = {(1, k.number): k.references[:, 1, None].copy() for k in (a, b)}
        estimates[1, 21][100] = np.nan
        report = evaluate([b, a], estimates, ["sensor"])
        self.assertEqual(report["pairs"][0]["numbers"], [12, 21])
        self.assertEqual(report["balanced"]["native_matched_ticks"], 400)
        self.assertEqual(report["balanced"]["scored_ticks"], 399)
        self.assertAlmostEqual(report["pilots"]["1"]["methods"]["sensor"]["delta_r"], 1)
        with self.assertRaisesRegex(ValueError, "both repeats"):
            evaluate([a], estimates, ["sensor"])

    def test_timing_keeps_identical_interior_support_for_all_shifts_and_methods(self):
        rng = np.random.default_rng(42)
        t = np.arange(400) * 100
        trials, estimates = [], {}
        for num in (1, 2):
            belt = rng.normal(size=len(t))
            trials.append(
                SimpleNamespace(
                    pilot=1,
                    number=num,
                    elapsed_ms=t,
                    score_span=slice(None),
                    references=np.column_stack((belt, belt)),
                )
            )
            estimates[1, num] = np.column_stack((np.roll(belt, 7), np.zeros(len(t))))
        # A hole in the control removes 31 possible centers from all 31 shifts in both methods.
        estimates[1, 2][100, 1] = np.nan
        ticks, profiles = lag_profile(*trials, estimates)
        self.assertEqual(ticks, 400 - 30 - 31)
        i = best_lag(profiles[:, 0])
        self.assertEqual(LAG_TICKS[i], 7)
        np.testing.assert_allclose(profiles[i, 0], [1, 1])
        self.assertIsNone(best_lag(profiles[:, 1]))
        np.testing.assert_array_equal(profiles[:, 1, 1], np.zeros(len(LAG_TICKS)))
        self.assertEqual(LAG_TICKS[best_lag(np.ones_like(profiles[:, 0]))], 0)
        estimates[1, 2][100:200, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "30 shared seconds"):
            lag_profile(*trials, estimates)

    def test_common_lag_uses_earlier_trials_and_marks_per_pair_test_maxima(self):
        rng = np.random.default_rng(17)
        t = np.arange(400) * 100
        trials, estimates = [], {}
        for c, condition in enumerate(("deep", "shallow")):
            for repeat in (2, 3, 5, 6):
                number = 10 * repeat + c
                belt = rng.normal(size=len(t))
                shift = -4 if repeat in (2, 3) else (9, -2)[c]
                trial = SimpleNamespace(
                    pilot=1,
                    number=number,
                    condition=condition,
                    repeat=repeat,
                    elapsed_ms=t,
                    score_span=slice(None),
                    references=np.column_stack((belt, belt)),
                )
                trials.append(trial)
                estimates[1, number] = 2 * np.roll(belt, shift)[:, None]
        result = timing_diagnostic(trials, estimates, ["polar"])
        self.assertEqual((result["selection_ticks"], result["test_ticks"]), (740, 740))
        method = result["methods"]["polar"]
        self.assertEqual(method["common_from_earlier_repeats"]["shift_s"], -0.4)
        self.assertLess(method["retrospective_common_maximum"]["delta_r"], 0.8)
        maxima = method["retrospective_pair_maxima"]
        self.assertEqual([p["shift_s"] for p in maxima], [0.9, -0.2])
        for pair in maxima:
            self.assertAlmostEqual(pair["delta_r"], 1)
            self.assertAlmostEqual(pair["delta_gain"], 2)
        self.assertAlmostEqual(
            method["retrospective_mean_of_pair_maxima"]["delta_r"], 1
        )
        trials[0].number = 90
        with self.assertRaisesRegex(ValueError, "precede"):
            timing_diagnostic(trials, estimates, ["polar"])
