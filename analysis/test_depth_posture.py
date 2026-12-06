import unittest
from unittest.mock import Mock, patch

import numpy as np
from benchmark_voluntary_anchors import (
    guarded_posture_extension,
    synthetic_posture_report,
)
from polar_depth_posture import (
    correction_can_still_pass,
    fit_balanced_posture,
    fit_depth_dependent_posture,
    fit_posture_anchor_table,
    fit_two_lean_sizes,
)
from polar_packet_readout import Packet
from polar_voluntary_tracker import (
    BALANCED_POSTURE_MODE,
    TWO_LEAN_SIZES_MODE,
    UPRIGHT_COMPARISON_MODE,
    CausalReadout,
    ThreeLevelCalibration,
    anchor_tilt_shift,
    arguments,
    capture_balanced_posture,
    capture_setup_anchor,
    capture_upright_mark,
    live,
    quieter_anchor_window,
    upright_level_variation,
)


def orientations(tilt, cross):
    a, b = np.broadcast_arrays(tilt, cross)
    return np.stack((np.tan(a), np.tan(b), np.ones_like(a)), axis=-1)


def captures(tilt, cross):
    jitter = np.linspace(-0.0004, 0.0004, 30)
    return orientations(tilt + jitter, cross)


def posture_sweep(slopes, scale):
    leans = {"lean_forward": 0.028, "lean_backward": -0.028, "lean_left": 0.017, "lean_right": -0.017}
    return tuple(
        {
            label: captures(height + slope * cross * scale, cross * scale)
            for label, cross in leans.items()
        }
        for height, slope in zip((-0.025, 0, 0.025), slopes, strict=True)
    )


def group_lean_marks(sweep):
    return [rows for pose in zip(*(group.values() for group in sweep), strict=True) for rows in pose]


class DepthDependentPostureTests(unittest.TestCase):
    def setUp(self):
        self.levels = [captures(x, 0) for x in (-0.025, 0, 0.025)]
        self.middle = {
            "forward": captures(0.018, 0.030),
            "back": captures(-0.018, -0.030),
        }
        self.outer = {
            0: {"low_forward": captures(-0.028, 0.030)},
            1: {"high_forward": captures(0.052, 0.030)},
        }

    def test_quieter_anchor_selects_a_causal_window_before_or_after_motion(self):
        args = arguments(["--stream", "H10 Accelerometer", "--two-lean-sizes-setup",
                          "--quieter-anchor-window", "--csv", "quiet.csv"])
        self.assertTrue(args.quieter_anchor_window)
        stamps = np.arange(150) / 100
        for expected, tilt in (
            ((0.5, 1.5), 0.06 * np.maximum(0.5 - stamps, 0)),
            ((0.0, 1.0), 0.06 * np.maximum(stamps - 1, 0)),
        ):
            with self.subTest(window=expected):
                rows = orientations(tilt, 0)
                receipts = stamps + 0.02
                accepted, used = quieter_anchor_window(rows, stamps, receipts, 0, 1.5)
                self.assertEqual(used, expected)
                mask = (stamps >= expected[0]) & (receipts <= expected[1])
                np.testing.assert_array_equal(accepted, rows[mask])

    def test_setup_shift_finds_two_quiet_positions_without_flagging_steady_tilt(self):
        stamps = np.arange(150) / 100
        noise = 0.0004 * np.sin(stamps * 70)
        for split in (0.42, 1.04):
            with self.subTest(split=split):
                rows = orientations(noise + 0.012 * (stamps >= split), 0)
                result = anchor_tilt_shift(rows, stamps, stamps + 0.04, 0, 1.5)
                self.assertTrue(result["flagged"])
                self.assertAlmostEqual(result["split_s"], split, delta=0.11)
        rows = orientations(0.012 + noise, 0)
        rows[-10:] = orientations(0.05, 0)
        receipts = stamps + 0.15
        self.assertFalse(anchor_tilt_shift(rows, stamps, receipts, 0, 1.5)["flagged"])

    def test_flagged_anchor_gets_one_repeat_and_preserves_audit_information(self):
        args = arguments(["--stream", "H10 Accelerometer", "--two-lean-sizes-setup",
                          "--quieter-anchor-window", "--repeat-shifted-anchors", "--csv", "quiet.csv"])
        self.assertTrue(args.repeat_shifted_anchors)
        quiet = {}
        first, replacement = self.levels[:2]

        def fake_capture(inlet, clock, duration, *, contiguous, quiet_window):
            self.assertTrue(contiguous)
            repeated = bool(quiet_window)
            interval = (4, 5.5) if repeated else (1, 2.5)
            quiet_window.update(window_s=interval, samples=30, tilt_shift={"flagged": True})
            return (replacement if repeated else first), interval

        with patch("builtins.input") as prompt, patch("builtins.print"), patch(
            "polar_voluntary_tracker.capture_anchor", side_effect=fake_capture,
        ):
            rows, bounds = capture_setup_anchor(
                None, None, 1.5, "Sample low.", contiguous=True,
                quiet_window=quiet, repeat_shifted=True,
            )
        self.assertEqual(prompt.call_count, 2)
        np.testing.assert_array_equal(rows, replacement)
        self.assertEqual(bounds, (4, 5.5))
        self.assertEqual(quiet["first_attempt"]["capture_window_s"], (1, 2.5))
        self.assertTrue(quiet["tilt_shift"]["flagged"])

    def test_gain_stays_positive_beyond_both_sets_of_anchors(self):
        model = fit_depth_dependent_posture(self.levels, self.middle, self.outer)
        tilt = np.linspace(-0.15, 0.15, 401)
        for cross in np.linspace(-0.12, 0.12, 25):
            with self.subTest(cross=cross):
                result = model.levels(orientations(tilt, cross))
                self.assertTrue(np.all(np.diff(result) > 0))
                self.assertLess(result[0], 0)
                self.assertGreater(result[-1], 1)
        fixed = orientations(0.077, 0.019)
        np.testing.assert_array_equal(
            model.levels(np.tile(fixed, (40, 1))), np.full(40, model.level(fixed))
        )

    def test_benchmarked_extensions_preserve_gain_and_keep_the_original_fit_inside_setup(self):
        model = fit_depth_dependent_posture(self.levels, self.middle, self.outer)
        for blend, relative in ((1.0, False), (1.0, True), (0.5, True)):
            for cross in (-0.25, 0.015, 0.25):
                with self.subTest(blend=blend, relative=relative, cross=cross):
                    motion = orientations(np.linspace(-1, 1, 80), cross)
                    estimates = [guarded_posture_extension(model, row, blend, relative) for row in motion]
                    self.assertTrue(np.all(np.diff(estimates) > 0))
                    self.assertLess(estimates[0], 0)
                    self.assertGreater(estimates[-1], 1)
                    if cross == 0.015:
                        np.testing.assert_allclose(estimates, model.levels(motion))

    def test_two_lean_sizes_preserve_scale_outside_the_breathing_anchors(self):
        slopes = (0.18, 0.48, 0.23)
        model = fit_posture_anchor_table(
            self.levels, posture_sweep(slopes, 1), posture_sweep(slopes, 2.2)
        )
        side = 0.058
        anchors = np.array([-0.025, 0, 0.025]) + side * np.array(slopes)
        tilt = [anchors[0] - 0.01, *anchors, anchors[-1] + 0.01]
        breathing = model.levels(orientations(tilt, side))
        np.testing.assert_allclose(breathing[1:4], [0, 0.5, 1])
        self.assertLess(breathing[0], 0)
        self.assertGreater(breathing[-1], 1)

    def test_two_lean_sizes_reject_overlapping_interquartile_bands(self):
        slopes = (0.18, 0.48, 0.23)
        far = posture_sweep(slopes, 2.2)
        side = 0.028 * 2.2
        for i, x in enumerate((-0.025, 0, 0.025)):
            far[i]["lean_forward"] = orientations(
                x + slopes[i] * side + np.linspace(-0.02, 0.02, 31), side
            )
        with self.assertRaisesRegex(ValueError, "overlap"):
            fit_posture_anchor_table(self.levels, posture_sweep(slopes, 1), far)

    def test_fitted_medians_respect_the_direct_error_allowance(self):
        model = fit_depth_dependent_posture(self.levels, self.middle, self.outer)
        direct = ThreeLevelCalibration.fit(*self.levels)
        variation = upright_level_variation(direct, self.levels)
        for index, poses in enumerate((self.outer[0], self.middle, self.outer[1])):
            target = index / 2
            for name, rows in poses.items():
                with self.subTest(pose=name):
                    position = np.median(rows, axis=0)
                    self.assertLessEqual(
                        abs(model.level(position) - target),
                        abs(direct.level(position) - target) + variation[index] + 1e-8,
                    )

    def test_geometry_can_correct_conflicting_depths_but_needs_cross_tilt(self):
        report = synthetic_posture_report(depth_check=True)
        mixed = report["incompatible_depths"]
        curve = mixed["posture_dependent_anchors"]
        direct = mixed["direct"]
        self.assertLess(
            abs(curve["upper_hold_level_error"]),
            abs(direct["upper_hold_level_error"]) / 2,
        )
        self.assertLess(
            abs(curve["lower_hold_level_error"]), abs(direct["lower_hold_level_error"])
        )
        self.assertFalse(report["same_as_breath"]["posture_dependent_anchors_fit"])

    def test_balanced_repeats_select_a_depth_specific_map_without_refitting(self):
        slopes = (-0.08, 0.12, 0.30)
        fitted = posture_sweep(slopes, 1)
        held = posture_sweep(slopes, 0.81)
        models, report = fit_balanced_posture(self.levels, fitted, self.levels, held)
        self.assertEqual(report["selected"], "depth")
        self.assertTrue(report["repeat_upright_separated"])
        self.assertLess(report["validation"]["depth"]["worst_lean_error"],
                        report["validation"]["direct"]["worst_lean_error"] / 2)
        _, changed = fit_balanced_posture(
            self.levels, fitted, self.levels, posture_sweep(-np.array(slopes), 0.81)
        )
        self.assertEqual(report["depth_calibration"], changed["depth_calibration"])
        self.assertEqual(changed["selected"], "direct")
        self.assertIsNotNone(models["depth"])

    def test_overlapping_upright_repeats_keep_the_original_tracker(self):
        slopes = (-0.08, 0.12, 0.30)
        leans = posture_sweep(slopes, 1)
        held = [captures(0, 0)] * 3
        _, report = fit_balanced_posture(self.levels, leans, held, leans)
        self.assertFalse(report["repeat_upright_separated"])
        self.assertEqual(report["selected"], "direct")

    def test_lower_hold_error_cannot_hide_a_reversed_breath_change(self):
        slopes = (1, 1, 1)
        training = posture_sweep(slopes, 1.8)
        repeat = posture_sweep(slopes, 0.8)
        middle = repeat[1]["lean_forward"] = captures(0.014, 0.004)
        high = repeat[2]["lean_forward"] = captures(0.044, 0.035)
        # Acquire the same named leans in a different order at the low level.
        repeat = (dict(reversed(tuple(repeat[0].items()))), *repeat[1:])
        models, report = fit_balanced_posture(self.levels, training, self.levels, repeat)
        for name in ("single", "depth"):
            with self.subTest(mapping=name):
                self.assertLess(
                    np.median(models[name].levels(high)), np.median(models[name].levels(middle))
                )
                self.assertLess(report["validation"][name]["worst_lean_error"],
                                report["validation"]["direct"]["worst_lean_error"])
                self.assertTrue(report["validation"][name]["within_direct_allowance"])
        self.assertEqual(report["selected"], "direct")
        for name in ("single", "depth"):
            self.assertLess(report["validation"][name]["lean_depth_gaps"]["lean_forward"][1], 0)
        self.assertGreater(report["validation"]["direct"]["lean_depth_gaps"]["lean_forward"][1], 0)

    def test_capture_marks_fit_and_repeat_separately(self):
        args = arguments(["--stream", "H10 Accelerometer", "--balanced-posture-setup", "--csv", "balanced.csv"])
        self.assertEqual(args.comparison_mode, BALANCED_POSTURE_MODE)
        osc = arguments(["--osc-acc-address", "/H10_ACC", "--osc-acc-rate", "100",
                         "--balanced-posture-setup", "--csv", "balanced-osc.csv"])
        self.assertEqual(osc.comparison_mode, BALANCED_POSTURE_MODE)
        slopes = (-0.08, 0.12, 0.30)
        fitted = [rows for group in posture_sweep(slopes, 1) for rows in group.values()]
        held = [rows for group in posture_sweep(slopes, 0.81) for rows in group.values()]
        windows = {}
        captures = [(rows, (float(i * 3), float(i * 3 + 1)))
                    for i, rows in enumerate([*fitted, *self.levels, *held])]
        with patch("builtins.input"), patch("polar_voluntary_tracker.capture_anchor", side_effect=captures) as capture:
            _, report = capture_balanced_posture(None, None, 1.0, windows, self.levels)
        self.assertEqual(capture.call_count, 27)
        self.assertTrue(all(call.kwargs["contiguous"] for call in capture.call_args_list))
        self.assertEqual(windows["fit_low_lean_forward"], (0, 1))
        self.assertEqual(windows["repeat_low"], (36, 37))
        self.assertEqual(windows["repeat_low_lean_forward"], (45, 46))
        self.assertEqual(windows["repeat_high_lean_right"], (78, 79))
        self.assertEqual(report["selected"], "depth")

    def test_capture_marks_both_lean_sizes_in_training_and_repeat(self):
        args = arguments(["--osc-acc-address", "/H10_ACC", "--osc-acc-rate", "100",
                          "--two-lean-sizes-setup", "--csv", "two-lean-sizes.csv"])
        self.assertEqual(args.comparison_mode, TWO_LEAN_SIZES_MODE)
        slopes = (0.18, 0.48, 0.23)
        groups = [
            group_lean_marks(posture_sweep(slopes, scale))
            for scale in (1, 2.2, 0.82, 1.82)
        ]
        rows = [*groups[0], *groups[1], *self.levels, *groups[2], *groups[3]]
        marked = [(values, (i * 3, i * 3 + 1)) for i, values in enumerate(rows)]
        windows = {}
        with patch("builtins.input") as prompt, patch(
            "polar_voluntary_tracker.capture_anchor", side_effect=marked
        ) as capture:
            models, report = capture_balanced_posture(
                None, None, 1.0, windows, self.levels, two_lean_sizes=True
            )
        self.assertEqual(capture.call_count, 51)
        self.assertEqual(windows["fit_near_middle_lean_forward"], (3, 4))
        self.assertEqual(windows["fit_near_high_lean_forward"], (6, 7))
        self.assertEqual(windows["fit_near_low_lean_backward"], (9, 10))
        self.assertEqual(windows["fit_far_low_lean_forward"], (36, 37))
        self.assertEqual(windows["repeat_near_low_lean_forward"], (81, 82))
        self.assertEqual(windows["repeat_far_high_lean_right"], (150, 151))
        self.assertIn("Stay in the same lean", prompt.call_args_list[1].args[0])
        self.assertTrue(all(call.kwargs["contiguous"] for call in capture.call_args_list))
        self.assertEqual(report["capture_order"], "lean_then_level")
        spans = report["side_tilt_span_rad_by_lean"]
        self.assertEqual(set(spans), {"fit_near", "fit_far", "repeat_near", "repeat_far"})
        self.assertAlmostEqual(spans["repeat_far"]["lean_forward"], 0.0)
        self.assertEqual(report["selected"], "two_lean_sizes")
        model = models[report["selected"]]
        self.assertGreater(model.level(orientations(0.10, 0.05)), 1.0)

    def test_repeated_upright_marks_preserve_fit_and_qualification_attempts(self):
        args = arguments(["--stream", "Polar", "--two-lean-sizes-setup",
                          "--repeat-upright-anchors", "--csv", "polar.csv"])
        self.assertTrue(args.repeat_upright_anchors)
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            arguments(["--stream", "Polar", "--repeat-upright-anchors", "--csv", "polar.csv"])
        slopes = (0.18, 0.48, 0.23)
        near, far, repeat_near, repeat_far = (
            group_lean_marks(posture_sweep(slopes, scale)) for scale in (1, 2.2, 0.82, 1.82)
        )
        fitting, qualification = [], []
        for height in (-0.05, 0, 0.05):
            fitting.extend((captures(height + 0.02, 0), captures(height, 0), captures(height - 0.001, 0)))
            qualification.extend((captures(height - 0.004, 0), captures(height - 0.024, 0),
                                  captures(height - 0.003, 0)))
        rows = [*fitting, *near, *far, *qualification, *repeat_near, *repeat_far]
        marked = [(values, (i * 3, i * 3 + 1)) for i, values in enumerate(rows)]
        windows, repeats = {}, {}

        with patch("builtins.input") as prompt, patch(
            "polar_voluntary_tracker.capture_anchor", side_effect=marked
        ) as capture:
            levels = [
                capture_upright_mark(None, None, 1.5, windows, level, "Capture a chest level.",
                                     contiguous=True, repeated_upright=repeats)
                for level in ("low", "middle", "high")
            ]
            _, report = capture_balanced_posture(
                None, None, 1.5, windows, levels, two_lean_sizes=True, repeated_upright=repeats
            )

        self.assertEqual(capture.call_count, 66)
        self.assertEqual(len(repeats), 6)
        for level in ("low", "middle", "high"):
            self.assertEqual(repeats[level], f"{level}_attempt_2")
            self.assertEqual(repeats[f"repeat_{level}"], f"repeat_{level}_attempt_1")
            self.assertEqual(windows[level], windows[repeats[level]])
            self.assertEqual(windows[f"repeat_{level}"], windows[repeats[f"repeat_{level}"]])
        self.assertLess(windows["high"][1], windows["repeat_low"][0])
        self.assertIn("breathe normally", prompt.call_args_list[1].args[0])
        self.assertTrue(report["repeat_upright_separated"])

    def test_upright_comparison_uses_first_marks_in_a_separate_fit(self):
        args = arguments(["--stream", "Polar", "--two-lean-sizes-setup", "--compare-upright-anchors",
                          "--feedback-mapping", "polar_posture_first_upright", "--csv", "polar.csv"])
        self.assertEqual(args.comparison_mode, UPRIGHT_COMPARISON_MODE)
        self.assertTrue(args.repeat_upright_anchors)
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            arguments(["--stream", "Polar", "--compare-upright-anchors", "--csv", "polar.csv"])

        slopes = (0.18, 0.48, 0.23)
        near, far, repeat_near, repeat_far = (
            posture_sweep(slopes, scale) for scale in (1, 2.2, 0.82, 1.82)
        )
        stages = [group_lean_marks(stage) for stage in (near, far, repeat_near, repeat_far)]
        first_repeat = self.levels
        repeat = [
            row for i, level in enumerate(first_repeat) for row in (level, self.levels[i], self.levels[i])
        ]
        rows = [*stages[0], *stages[1], *repeat, *stages[2], *stages[3]]
        marked = [(values, (i * 3, i * 3 + 1)) for i, values in enumerate(rows)]
        for invalid in (False, True):
            with self.subTest(invalid=invalid):
                first_fit = (
                    [captures(0, 0)] * 3 if invalid
                    else [captures(level + .016, 0) for level in (-.05, 0, .05)]
                )
                first_upright = dict(zip(("low", "middle", "high"), first_fit, strict=True))
                with patch("builtins.input"), patch("polar_voluntary_tracker.capture_anchor", side_effect=marked):
                    models, report = capture_balanced_posture(
                        None, None, 1.5, {}, self.levels, two_lean_sizes=True, repeated_upright={},
                        first_upright=first_upright,
                    )
                self.assertEqual(report["selected"], "two_lean_sizes")
                if invalid:
                    self.assertIsNone(models["first_upright"])
                    self.assertIsNone(report["first_upright"]["calibration"])
                    self.assertTrue(report["first_upright"]["setup_error"])
                else:
                    original, expected = fit_two_lean_sizes(
                        first_fit, near, far, first_repeat, repeat_near, repeat_far
                    )
                    self.assertEqual(models["first_upright"], original[expected["selected"]])
                    self.assertNotEqual(models["first_upright"], models[report["selected"]])

    def test_short_repeat_skips_smaller_leans_only_after_all_corrections_fail(self):
        slopes = (0.18, 0.48, 0.23)
        near, far, repeat_near, repeat_far = (
            posture_sweep(slopes, scale) for scale in (1, 2.2, 0.82, 1.82)
        )
        for overlap in (False, True):
            with self.subTest(far_levels_overlap=overlap):
                larger_repeat = (repeat_far[1],) * 3 if overlap else repeat_far
                stages = [near, far, larger_repeat]
                if not overlap:
                    stages.append(repeat_near)
                captures = [group_lean_marks(stage) for stage in stages]
                rows = [*captures[0], *captures[1], *self.levels,
                        *(row for stage in captures[2:] for row in stage)]
                marked = [(values, (i * 3, i * 3 + 1)) for i, values in enumerate(rows)]
                windows = {}
                with patch("builtins.input"), patch(
                    "polar_voluntary_tracker.capture_anchor", side_effect=marked
                ) as capture:
                    _, result = capture_balanced_posture(
                        None, None, 1.0, windows, self.levels,
                        two_lean_sizes=True, stop_failed_repeat=True,
                    )
                self.assertEqual("repeat_near_low_lean_forward" in windows, not overlap)
                self.assertEqual(result["near_repeat_completed"], not overlap)
                self.assertEqual(capture.call_count, 39 if overlap else 51)
                self.assertEqual(result["selected"], "direct" if overlap else "two_lean_sizes")

    def test_short_repeat_continues_when_larger_leans_tie_the_direct_readout(self):
        slopes = (0.18, 0.48, 0.23)
        near, far, repeat = (posture_sweep(slopes, scale) for scale in (1, 2.2, 0.0))
        _, partial = fit_two_lean_sizes(self.levels, near, far, self.levels, None, repeat)
        self.assertEqual(partial["selected"], "direct")
        self.assertTrue(correction_can_still_pass(partial))
        _, full = fit_two_lean_sizes(
            self.levels, near, far, self.levels, posture_sweep(slopes, 0.82), repeat
        )
        self.assertEqual(full["selected"], "two_lean_sizes")

    def test_native_packet_readout_shares_ticks_and_blanks_after_loss(self):
        slopes = (-0.08, 0.12, 0.30)
        fitted, _ = fit_balanced_posture(
            self.levels, posture_sweep(slopes, 1), self.levels, posture_sweep(slopes, 0.8)
        )
        readouts = tuple(CausalReadout(model, 100) if model else None for model in fitted.values())
        chosen = readouts[2]
        self.assertIsNotNone(chosen)
        xyz = np.repeat(orientations(0.06, 0.015)[None, :], 36, axis=0)
        pending = [Packet(360_000_000, 0.02, xyz), Packet(720_000_000, 0.38, xyz)]
        now = 0.0

        def contents():
            return [pending.pop(0)] if pending and pending[0].received_s <= now else []

        def advance(delay):
            nonlocal now
            now += delay

        inlet, outlet, peer = Mock(), Mock(), Mock()
        inlet.pull_packets.side_effect = contents
        with patch("polar_voluntary_tracker.time.sleep", side_effect=advance):
            live(inlet, outlet, lambda: now, Mock(), chosen, 1.5, comparison=(peer, readouts), osc_rate=100)
        frames = np.asarray([call.args[0] for call in outlet.push_sample.call_args_list])
        paired = np.asarray([call.args[0] for call in peer.push_sample.call_args_list])
        valid = np.isfinite(frames[:, 0])
        self.assertTrue(valid.any())
        self.assertFalse(valid[-1])
        self.assertTrue(np.all(frames[valid, 0] > 1))
        np.testing.assert_array_equal(frames[:, 0], paired[:, 2])
        np.testing.assert_array_equal(frames[valid, 1:3], np.full((valid.sum(), 2), 0.38))
