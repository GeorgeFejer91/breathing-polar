import io
import unittest
from contextlib import redirect_stderr
from unittest.mock import Mock, patch

import numpy as np
from benchmark_voluntary_anchors import synthetic_posture_report
from polar_voluntary_tracker import (
    MAGNITUDE_SMOOTHING_S,
    CausalReadout,
    ThreeLevelCalibration,
    arguments,
    capture_order_balanced,
    fit_lower_site_scale,
    fit_magnitude_calibration,
    fit_posture_calibration,
    live,
)


def axes(angle):
    a = np.asarray(angle)
    return 1000 * np.column_stack((np.sin(a), np.zeros_like(a), np.cos(a)))


def anchor(angle):
    return axes(np.full(20, angle))


class LowerSiteTest(unittest.TestCase):
    def test_scale_matches_benchmark_percentiles_and_marked_direction(self):
        setup = axes(np.linspace(-0.02, 0.06, 300))
        lo, mid, hi = np.quantile(np.linspace(-0.02, 0.06, 300), (0.05, 0.5, 0.95))
        nominal = np.array([1.0, 0.0, 0.0])
        model = fit_lower_site_scale(setup, nominal, anchor(-0.025), anchor(0.055))
        waveform = axes([-0.10, 0.00, 0.07, 0.12])
        expected = 0.5 + (np.array([-0.10, 0.0, 0.07, 0.12]) - mid) / (hi - lo)
        np.testing.assert_allclose(model.levels(waveform), expected, atol=1e-13)
        reversed_ = fit_lower_site_scale(setup, nominal, anchor(0.055), anchor(-0.025))
        np.testing.assert_allclose(reversed_.levels(waveform), 1 - expected, atol=1e-13)
        with self.assertRaisesRegex(ValueError, "marked rise"):
            fit_lower_site_scale(setup, nominal, anchor(0.02), anchor(0.02))

    def test_cli_selects_lower_site_mapping_and_validates_rate(self):
        options = [
            "--osc-acc-address",
            "/Polar",
            "--csv",
            "lower.csv",
            "--lower-site-packet-comparison",
        ]
        args = arguments(
            [
                *options,
                "--osc-acc-rate",
                "200",
                "--lower-site-axis",
                "y",
                "--feedback-mapping",
                "polar_lower_60ms_lead",
            ]
        )
        self.assertEqual(args.lower_site_axis, "y")
        self.assertEqual(args.feedback_mapping, "polar_lower_60ms_lead")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            arguments([*options, "--osc-acc-rate", "100"])


class OutputCadenceTest(unittest.TestCase):
    def test_selects_live_reverse_order_comparison_for_both_polar_inputs(self):
        for source in (
            ["--stream", "Polar"],
            ["--osc-acc-address", "/H10_ACC", "--osc-acc-rate", "100"],
        ):
            args = arguments(
                [
                    *source,
                    "--order-balanced-setup",
                    "--feedback-mapping",
                    "polar_upright_endpoint_checked",
                    "--csv",
                    "test.csv",
                ]
            )
            self.assertEqual(args.comparison_mode, "order_balanced")
            self.assertEqual(args.feedback_mapping, "polar_upright_endpoint_checked")

    def test_reverse_order_uses_fresh_endpoints_and_leaves_failed_fit_missing(self):
        for checks, expected in (((0, 1), "first"), ((-0.1125, 1.225), "unqualified")):
            with self.subTest(checks=checks):
                captures = iter((0, 0.5, 1, 1.225, 0.5, -0.225, *checks, 0.5))
                windows, quieter, prompts = {}, {}, []

                def mark(
                    inlet,
                    clock,
                    duration,
                    prompt,
                    *,
                    contiguous,
                    quiet_window,
                    repeat_shifted,
                    prompts=prompts,
                    captures=captures,
                ):
                    i = len(prompts)
                    prompts.append(prompt)
                    quiet_window["median_sample_lsl_s"] = 3.0 * i + 0.5
                    return anchor((next(captures) - 0.5) * 0.05), (
                        3.0 * i,
                        3.0 * i + 1.5,
                    )

                with patch(
                    "polar_voluntary_tracker.capture_setup_anchor", side_effect=mark
                ):
                    models, result = capture_order_balanced(
                        None, None, 1.5, windows, quieter
                    )
                self.assertEqual(len(prompts), 9)
                self.assertEqual(windows["low"], (0, 1.5))
                self.assertEqual(windows["check_high"], (21, 22.5))
                self.assertEqual(result["endpoint_selection"], expected)
                self.assertEqual(result["repeated_mark_weighting"], "equal_captures")
                self.assertIsNotNone(models[0])
                if expected == "first":
                    self.assertAlmostEqual(models[1].level(axes(0.045)[0]), 1.4)
                else:
                    self.assertIsNone(models[1])

    def test_selects_frozen_sensor_correction_for_the_osc_rotor(self):
        preset = ["--rotor-sensor-calibration", "sensor.json", "--csv", "test.csv"]
        osc = ["--osc-acc-address", "/H10_ACC", "--osc-acc-rate", "200"]
        args = arguments(
            [*osc, "--rotor-axis-setup", "--packet-hold-comparison", *preset]
        )
        self.assertEqual(args.rotor_sensor_calibration.name, "sensor.json")
        with redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit):
            arguments([*osc, *preset])
        self.assertIn("requires --rotor-axis-setup and OSC", errors.getvalue())

    def test_selects_live_120_ms_feedback_with_the_hold_comparison(self):
        args = arguments(
            [
                "--osc-acc-address",
                "/H10_ACC",
                "--osc-acc-rate",
                "200",
                "--packet-hold-comparison",
                "--feedback-mapping",
                "polar_packet_mean_120ms",
                "--record-raw-osc",
                "--output-hz",
                "50",
                "--csv",
                "test.csv",
            ]
        )
        self.assertEqual(args.comparison_mode, "packet_hold")
        self.assertEqual(args.feedback_mapping, "polar_packet_mean_120ms")

    def test_selects_live_60_ms_feedback_in_packet_average_comparison(self):
        args = arguments(
            [
                "--osc-acc-address",
                "/H10_ACC",
                "--osc-acc-rate",
                "200",
                "--packet-average-comparison",
                "--feedback-mapping",
                "polar_packet_mean_60ms",
                "--record-raw-osc",
                "--output-hz",
                "50",
                "--csv",
                "test.csv",
            ]
        )
        self.assertEqual(args.comparison_mode, "packet_averages")
        self.assertEqual(args.feedback_mapping, "polar_packet_mean_60ms")

    def test_raw_capture_is_only_available_for_osc_input(self):
        csv_arg = ["--csv", "test.csv"]
        lsl = ["--stream", "Polar", *csv_arg]
        osc = ["--osc-acc-address", "/H10_ACC", "--osc-acc-rate", "100", *csv_arg]
        self.assertFalse(arguments(lsl).record_raw_osc)
        self.assertTrue(
            arguments([*osc, "--vibration-setup", "--record-raw-osc"]).record_raw_osc
        )
        with redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit):
            arguments([*lsl, "--record-raw-osc"])
        self.assertIn("--record-raw-osc requires --osc-acc-address", errors.getvalue())

    def test_only_three_level_packet_modes_support_faster_output(self):
        csv_arg = ["--csv", "test.csv"]
        osc = ["--osc-acc-address", "/H10_ACC", "--osc-acc-rate", "200", *csv_arg]

        self.assertEqual(arguments(["--stream", "Polar", *csv_arg]).output_hz, 10)
        for setup in ([], ["--short-packet-comparison"]):
            self.assertEqual(
                arguments([*osc, *setup, "--output-hz", "50"]).output_hz, 50
            )
        for source in (["--stream", "Polar", *csv_arg], [*osc, "--two-breath-setup"]):
            with (
                redirect_stderr(io.StringIO()) as errors,
                self.assertRaises(SystemExit),
            ):
                arguments([*source, "--output-hz", "50"])
            self.assertIn("--output-hz", errors.getvalue())

    def test_live_output_cadence_uses_true_emission_times(self):
        for options, rate in (({}, 10), ({"output_hz": 50}, 50)):
            with self.subTest(rate=rate):
                now = 0.0

                def advance(delay):
                    nonlocal now
                    now += delay

                def pull_packets():
                    # The fourth processing tick finishes after two 50 Hz intervals.
                    advance(0.047 if outlet.push_sample.call_count == 3 else 0.003)
                    return []

                inlet = Mock()
                inlet.pull_packets.side_effect = pull_packets
                inlet.pull_chunk.return_value = ([], [])
                outlet = Mock()
                writer = Mock()
                readout = Mock(sample_time=0.0, received=0.0)
                readout.step.return_value = 1.9
                with patch("polar_voluntary_tracker.time.sleep", side_effect=advance):
                    live(
                        inlet,
                        outlet,
                        lambda: now,
                        writer,
                        readout,
                        0.995,
                        **({"packet_log": Mock(), **options} if options else {}),
                    )

                emissions = np.array(
                    [
                        call.kwargs["timestamp"]
                        for call in outlet.push_sample.call_args_list
                    ]
                )
                self.assertEqual(len(emissions), rate if rate == 10 else 49)
                np.testing.assert_allclose(np.diff(emissions[:3]), 1 / rate, atol=1e-12)
                if rate == 50:
                    self.assertAlmostEqual(emissions[3], 0.107)
                np.testing.assert_allclose(np.diff(emissions[4:]), 1 / rate, atol=1e-12)
                self.assertEqual(
                    [call.args[0] for call in writer.writerow.call_args_list],
                    [(stamp, "polar", 1.9, "") for stamp in emissions],
                )


class VoluntaryPolarTrackerTest(unittest.TestCase):
    def test_grouped_fit_rejects_an_overlapping_mark_even_if_another_is_longer(self):
        longer = np.tile(anchor(-0.02), (4, 1))
        misplaced = anchor(0.005)
        with self.assertRaisesRegex(ValueError, "Polar tilt levels overlap"):
            ThreeLevelCalibration.fit(
                [longer, misplaced], [anchor(0)], [anchor(0.02)], grouped=True
            )

    def setUp(self):
        self.calibration = ThreeLevelCalibration.fit(
            anchor(-0.02), anchor(0.005), anchor(0.035)
        )

    def test_setup_sets_sign_and_both_depth_scales_without_a_ceiling(self):
        input_vectors = axes(np.array([-0.07, -0.02, 0.005, 0.035, 0.08]))
        levels = [self.calibration.level(vector) for vector in input_vectors]
        np.testing.assert_allclose(levels[1:4], [0, 0.5, 1], atol=1e-12)
        self.assertLess(levels[0], 0)
        self.assertGreater(levels[-1], 1)
        self.assertTrue(np.all(np.diff(levels) > 0))

    def test_degenerate_or_reversed_setup_is_rejected(self):
        with self.assertRaises(ValueError):
            ThreeLevelCalibration.fit(anchor(-0.02), anchor(0.035), anchor(0.035))
        with self.assertRaises(ValueError):
            ThreeLevelCalibration.fit(anchor(-0.001), anchor(0.0), anchor(0.001))

    def test_setup_fails_when_noise_makes_the_three_levels_overlap(self):
        noise = np.linspace(-0.04, 0.04, 45)
        with self.assertRaisesRegex(ValueError, "overlap"):
            ThreeLevelCalibration.fit(
                axes(-0.02 + noise), axes(noise), axes(0.03 + noise)
            )

    def test_posture_setup_keeps_direct_mapping_when_motion_is_indistinguishable(self):
        levels = [anchor(-0.02), anchor(0.005), anchor(0.035)]
        calibration, details = fit_posture_calibration(
            levels, {"forward": anchor(0.035), "back": anchor(-0.025)}
        )
        self.assertEqual(calibration, self.calibration)
        self.assertFalse(details["correction_selected"])
        self.assertAlmostEqual(
            details["baseline_postures"]["forward"]["center_level"], 1
        )

    def test_corrected_live_readout_preserves_hold_levels_beyond_its_anchors(self):
        result = synthetic_posture_report()
        separable = result["distinct_direction"]
        self.assertTrue(separable["correction_selected"])
        self.assertGreater(abs(separable["direct"]["high_hold_false_change"]), 0.25)
        self.assertLess(abs(separable["selected"]["high_hold_false_change"]), 0.01)
        self.assertGreater(separable["selected"]["highest_level"], 1)
        self.assertLess(separable["selected"]["lowest_level"], 0)
        self.assertGreater(separable["selected"]["r"], 0.98)
        self.assertFalse(result["same_as_breath"]["correction_selected"])
        self.assertEqual(
            result["same_as_breath"]["direct"], result["same_as_breath"]["selected"]
        )

    def test_depth_checked_calibration_protects_each_capture_within_observed_variation(
        self,
    ):
        def held(x, y):
            drift = np.linspace(-0.001, 0.001, 30)
            vectors = np.column_stack(
                (x + drift, np.full(len(drift), y), np.ones(len(drift)))
            )
            return 1000 * vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

        levels = [held(-0.025, 0), held(0, 0), held(0.025, 0)]
        posture = {"forward": held(0.027, 0.012), "left": held(0.004, 0.032)}
        outer = {
            0: {"low_left": held(-0.021, 0.032), "low_forward": held(0.002, 0.012)},
            1: {"high_left": held(0.029, 0.032), "high_forward": held(0.052, 0.012)},
        }
        calibration, details = fit_posture_calibration(
            levels, posture, outer_postures=outer
        )
        self.assertTrue(details["correction_selected"])
        self.assertLessEqual(np.linalg.norm(calibration.tangent), 1.5 + 1e-10)
        metric = lambda row: max(
            abs(q - row["target_level"]) for q in row["level_quartiles"]
        )
        before, after = details["baseline_postures"], details["corrected_postures"]
        allowed = details["posture_setup_variation_allowances"]
        for key in before:
            with self.subTest(capture=key):
                self.assertLessEqual(
                    metric(after[key]), metric(before[key]) + allowed[key] + 1e-8
                )
        for nominal, rows in zip((0, 0.5, 1), levels, strict=True):
            self.assertAlmostEqual(calibration.level(np.median(rows, axis=0)), nominal)

    def test_depth_check_preserves_the_direct_mapping_when_setup_depths_conflict(self):
        report = synthetic_posture_report(depth_check=True)
        conflicting = report["incompatible_depths"]
        self.assertFalse(conflicting["depth_correction_selected"])
        self.assertEqual(conflicting["direct"], conflicting["depth_checked"])
        mixed = report["different_lean_directions"]
        self.assertLess(
            abs(mixed["depth_checked"]["lower_hold_level_error"]),
            abs(mixed["selected"]["lower_hold_level_error"]),
        )
        self.assertLess(
            abs(mixed["depth_checked"]["upper_hold_level_error"]),
            abs(mixed["direct"]["upper_hold_level_error"]),
        )

    def test_dropouts_never_move_the_anchor_or_hold_a_stale_level(self):
        reader = CausalReadout(self.calibration, 100)
        reader.observe(1.0, np.linspace(0.81, 1.0, 20), anchor(0.035))
        self.assertIsNone(reader.step(0.99))
        self.assertAlmostEqual(reader.step(1.0), 1)
        self.assertIsNone(reader.step(1.8))
        reader.observe(2.0, np.linspace(1.81, 2.0, 20), anchor(-0.02))
        self.assertAlmostEqual(reader.step(2.0), 0)
        reader.observe(3.0, np.linspace(2.01, 2.20, 20), anchor(0.035))
        self.assertIsNone(reader.step(3.0))
        self.assertIs(reader.calibration, self.calibration)

    def test_magnitude_pair_tracks_high_mid_and_low_through_directional_motion(self):
        nuisance = np.array([0.6, 0.0, 0.8])
        fit_motion = np.repeat(np.tile([-45, 0, 45, 0], 14), 36)
        low, middle, high = map(anchor, (-0.025, 0, 0.025))
        low, middle, high = (np.tile(rows, (2, 1)) for rows in (low, middle, high))
        direct, corrected, correction, report = fit_magnitude_calibration(
            axes(np.zeros(len(fit_motion))) + fit_motion[:, None] * nuisance,
            (low, middle, high),
            100,
        )
        np.testing.assert_allclose(report["nuisance_axis_xyz"], nuisance, atol=1e-12)
        readers = (
            CausalReadout(direct, 100, smoothing_s=MAGNITUDE_SMOOTHING_S),
            CausalReadout(
                corrected, 100, smoothing_s=MAGNITUDE_SMOOTHING_S, correction=correction
            ),
        )
        for index, (angle, expected) in enumerate(
            ((0.06, 1.7), (0, 0.5), (-0.045, -0.4))
        ):
            start = 10 + index * 6
            for tick in range(40):
                time = start + tick / 10
                stamps = time + np.arange(-19, 1) / 100
                rows = anchor(angle) + (100 + 50 * np.sin(time * 9)) * nuisance
                values = []
                for reader in readers:
                    reader.observe(time, stamps, rows)
                    values.append(reader.step(time))
                self.assertAlmostEqual(values[1], expected, places=10)
            self.assertGreater(abs(values[0] - expected), 0.3)
            for reader in readers:
                self.assertIsNone(reader.step(time + 0.8))

    def test_real_time_uses_received_rows_and_tracks_varied_holds(self):
        reader = CausalReadout(self.calibration, 100)
        time = np.arange(600) / 10
        angles = np.interp(
            time,
            [0, 4, 8, 12, 16, 18, 22, 23, 27, 35, 40, 45, 50, 60],
            [
                -0.02,
                0.055,
                0.055,
                -0.04,
                -0.04,
                0.005,
                0.005,
                0.035,
                0.035,
                -0.025,
                -0.025,
                0.048,
                0.048,
                0.048,
            ],
        )
        available = np.arange(0, len(time), 3)
        measured = []
        for i, t in enumerate(time):
            if i in available:
                # Sources can backdate rows within a received chunk.
                stamps = t + np.arange(-35, 1) / 100
                reader.observe(t, stamps, axes(np.interp(stamps, time, angles)))
            measured.append(reader.step(t))
        level = np.array(measured)
        self.assertGreater(np.corrcoef(angles, level)[0, 1], 0.98)
        for start, end, angle in [
            (4.8, 8, 0.055),
            (12.8, 16, -0.04),
            (18.8, 22, 0.005),
            (45.8, 58, 0.048),
        ]:
            target = self.calibration.level(axes(angle)[0])
            self.assertLess(
                np.max(np.abs(level[(time >= start) & (time < end)] - target)), 0.02
            )
