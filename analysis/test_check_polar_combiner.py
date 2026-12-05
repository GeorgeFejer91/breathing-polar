import json
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_polar_combiner import TRAVEL_LABELS, TRAVEL_TYPE, reversal_timing, score_xdf
from polar_voluntary_tracker import OUTLET_LABELS, CausalReadout, ThreeLevelCalibration
from test_export_wearer_control import native_clock, xdf_chunk, xdf_stream
from test_polar_voluntary_tracker import anchor, axes


class CombinerBenchTests(unittest.TestCase):
    def run_fixture(
        self,
        fault=None,
        waveform_excursion=None,
        *,
        capstan_ratio=None,
        compare_packets=False,
    ):
        radius = 15.0
        setup_mm = [-3, 0, 3]
        calibration = ThreeLevelCalibration.fit(*(anchor(x / radius) for x in setup_mm))
        reader = CausalReadout(calibration, 100)
        ticks = np.arange(1220 if waveform_excursion is not None else 610) / 10 + 0.02
        starts = np.arange(5, 53, 6)
        sweep_start = 55
        phase = np.clip((ticks - sweep_start) / 4, 0, 1)
        early = (starts[1] <= ticks) & (ticks < starts[2])
        late = (starts[4] <= ticks) & (ticks < starts[5])
        high = (starts[-2] <= ticks) & (ticks < starts[-1])
        low = (starts[-1] <= ticks) & (ticks < starts[-1] + 6)
        exchange = ticks >= starts[-1] + 6
        a = np.select(
            [early, high, low, exchange],
            [0.132 if fault == "feed_reversal" else 4, 4, -4, 4 - 8 * phase],
        )
        b_phase = np.clip(
            (ticks - sweep_start - (0.5 if fault == "changing_mean" else 0)) / 4, 0, 1
        )
        b = np.select(
            [late, high, low, exchange],
            [4, 4, -4, -4 + 8 * b_phase],
        )
        carriage = (a + b) / 2
        if fault == "unequal_gain":
            carriage += 0.15 * b
        measured_travel = carriage.copy()
        if fault == "slip":
            carriage += 0.20 * np.sin(np.pi * phase)
            measured_travel = carriage + 0.30 * low
        if waveform_excursion is not None:
            wave = ticks >= 62
            time = ticks[wave]
            expected = motion_wave(time)
            difference = 0.6 * np.sin(2 * np.pi * time / 3)
            a[wave], b[wave] = expected + difference, expected - difference
            distorted = 0.65 * motion_wave(time - 1.15)
            carriage[wave] = distorted if fault == "mechanical_wave" else expected
            measured_travel[wave] = distorted if fault == "h10_wave" else carriage[wave]
        labels = TRAVEL_LABELS
        gauge = np.column_stack((a, b, carriage))
        capstan_protocol = {}
        if capstan_ratio is not None:
            labels += ("raw_chest_mm", "raw_waist_mm")
            gain = 0.55 if fault == "feed_reversal" else 0.6
            raw_chest = -2 * capstan_ratio * a / gain
            raw_waist = -2 * capstan_ratio * b / 3
            if fault == "capstan_drift":
                raw_chest[early] = -2 * capstan_ratio * 4
                relaxation = early * 0.2 * np.clip((ticks - starts[1]) / 6, 0, 1)
                gauge[:, 0] -= relaxation
                gauge[:, 2] -= relaxation / 2
                measured_travel -= relaxation / 2
            if fault == "waist_dropout":
                raw_waist[early] = np.nan
            gauge = np.column_stack((gauge, raw_chest, raw_waist))
            capstan_protocol = {
                "reversals": [
                    {"approach": 0, "from": 1, "to": 2, "input": "A", "direction": -1}
                ],
                "box_holds": [
                    {
                        "start_s": starts[1] + 1.25,
                        "end_s": starts[1] + 5.25,
                        "condition": "high",
                    }
                ],
            }
            if fault == "feed_reversal":
                capstan_protocol["capstan_ratio"] = capstan_ratio
                capstan_protocol["reversals"][0]["target_mean_step_mm"] = 0.12
        if fault == "gauge_dropout":
            gauge[(sweep_start + 1 <= ticks) & (ticks < sweep_start + 2)] = np.nan
        if fault == "no_carriage_wave":
            gauge[ticks >= 62, 2] = np.nan
        rows = []
        for tick, travel in zip(ticks, measured_travel, strict=True):
            arrival = tick - np.arange(9, -1, -1) / 100
            reader.observe(tick, arrival, axes(np.full(10, travel / radius)))
            level = reader.step(tick)
            if fault == "polar_dropout" and sweep_start + 1 <= tick < sweep_start + 2:
                level = None
            if fault == "wave_dropout" and 74 <= tick < 79:
                level = None
            rows.append(
                [
                    np.nan if level is None else level,
                    native_clock(tick, 2),
                    native_clock(tick, 2),
                    native_clock(tick, 2),
                ]
            )

        with TemporaryDirectory() as work:
            root = Path(work)
            setup = root / "bench-polar.setup.json"
            windows = root / "windows.json"
            xdf = root / "bench.xdf"
            waveform_protocol = (
                {
                    "min_cycle_excursion_mm": waveform_excursion,
                    "waveforms": [{"start_s": 64, "end_s": 117, "condition": "mixed"}],
                }
                if waveform_excursion is not None
                else {}
            )
            comparison_stream = b""
            comparison_setup = {}
            if compare_packets:
                modes = (
                    "polar_direct",
                    "polar_packet_lead",
                    "polar_packet_short",
                    "polar_packet_short_lead",
                )
                level = np.asarray(rows)[:, 0]
                direct = 0.7 * level if fault == "feed_reversal" else level
                peer = np.column_stack(
                    (direct + 0.15, level, level - 0.10, level + 0.20)
                )
                if fault == "paired_dropout":
                    peer[100, 2] = np.nan
                comparison_setup = {
                    "comparison_source_id": "bench-packet-variants",
                    "packet_short_check": {
                        "feedback_mapping": modes[1],
                        "comparison_channels": list(modes),
                    },
                }
                comparison_stream = xdf_stream(
                    4,
                    "PolarControlComparison",
                    "bench-packet-variants",
                    modes,
                    ticks,
                    peer,
                )
            setup.write_text(
                json.dumps(
                    {
                        "windows_lsl_s": {
                            name: [native_clock(i + 0.1, 2), native_clock(i + 0.8, 2)]
                            for i, name in enumerate(("low", "middle", "high"))
                        },
                        "calibration": asdict(calibration),
                        "min_anchor_gap_deg": 2.5,
                        **comparison_setup,
                    }
                )
            )
            windows.write_text(
                json.dumps(
                    {
                        "setup_mm": setup_mm,
                        **capstan_protocol,
                        **waveform_protocol,
                        "plateaus": [
                            {
                                "start_s": int(start),
                                "end_s": int(start + 6),
                                "condition": condition,
                            }
                            for start, condition in zip(
                                starts,
                                ("A",) * 3 + ("B",) * 3 + ("both",) * 2,
                                strict=True,
                            )
                        ],
                        "redistributions": [
                            {
                                "start_s": sweep_start,
                                "end_s": sweep_start + 5,
                                "condition": "swap",
                            }
                        ],
                    }
                )
            )
            xdf.write_bytes(
                b"XDF:"
                + xdf_chunk(1, b"<info><version>1.0</version></info>")
                + xdf_stream(
                    2, "PolarControl", "bench-polar", OUTLET_LABELS, ticks, rows
                )
                + xdf_stream(3, TRAVEL_TYPE, "gauges", labels, ticks + 0.03, gauge)
                + comparison_stream
            )
            result = score_xdf(
                xdf,
                setup,
                windows,
                "gauges",
                0.005,
                capstan_ratio=capstan_ratio,
                settle=1.25,
                max_gap=0.25,
                repeat_mm=0.05,
                quiet_mm=0.05,
            )
        return result

    def test_raw_tape_reversal_remains_valid_when_the_stage_loses_motion(self):
        result = self.run_fixture(
            fault="feed_reversal", capstan_ratio=4, compare_packets=True
        )
        # The raw command was correct even though the stage fell well short.
        self.assertFalse(result["reversals"][0]["verified_reversal"])
        capstans = result["capstans"]
        stroke = capstans["raw_reversals"][0]
        self.assertTrue(stroke["verified_reversal"])
        self.assertAlmostEqual(stroke["raw_change_mm"], 0.48)
        self.assertAlmostEqual(stroke["carriage_change_equivalent_mm"], 0.264)
        self.assertAlmostEqual(stroke["polar_change_equivalent_mm"], 0.264, delta=0.01)
        self.assertAlmostEqual(stroke["chest_feed_shortfall_mm"], 0.864)
        self.assertAlmostEqual(stroke["carriage_shortfall_mm"], 0)
        self.assertTrue(stroke["retained_at_least_half"])
        self.assertFalse(capstans["raw_redistributions"][0]["verified_constant_mean"])
        direct = result["packet_comparison"]["alternatives"]["polar_direct"]
        alternative = direct["capstans"]["raw_reversals"][0]
        self.assertAlmostEqual(alternative["raw_change_mm"], stroke["raw_change_mm"])
        self.assertAlmostEqual(
            alternative["polar_change_equivalent_mm"], 0.264 * 0.7, delta=0.01
        )
        self.assertFalse(alternative["retained_at_least_half"])

    def test_raw_reversal_timing_does_not_pass_early_motion_or_a_gap(self):
        clock = np.arange(60) / 20
        raw = np.where(clock >= 1, 0.12, 0)
        baseline = {"expected_mm": 0, "polar_mm": 0}

        def score(output):
            return reversal_timing(
                clock, raw, clock, output, baseline, (0.5, 3), 1, 0.06, 0.15
            )

        early = score(np.where(clock >= 0.85, 0.09, 0))
        self.assertFalse(early["detected_within_1_s"])
        gapped = score(
            np.where((clock >= 1) & (clock < 1.5), np.nan, 0.09 * (clock >= 1))
        )
        self.assertIsNone(gapped["detected_within_1_s"])
        blank_ticks = np.where(
            (np.arange(len(clock)) % 3) == 0, np.nan, 0.09 * (clock >= 1)
        )
        self.assertFalse(score(blank_ticks)["detected_within_1_s"])

    def test_packet_variants_score_against_the_same_carriage_and_report_the_active_branch(
        self,
    ):
        result = self.run_fixture(capstan_ratio=4, compare_packets=True)
        comparison = result["packet_comparison"]
        self.assertEqual(comparison["feedback_mapping"], "polar_packet_lead")
        self.assertEqual(
            set(comparison["alternatives"]),
            {"polar_direct", "polar_packet_short", "polar_packet_short_lead"},
        )
        alternate = comparison["alternatives"]["polar_packet_short_lead"]
        self.assertAlmostEqual(
            alternate["box_holds"][0]["polar_mm"] - result["box_holds"][0]["polar_mm"],
            1.2,
        )
        self.assertEqual(
            alternate["box_holds"][0]["carriage_mm"],
            result["box_holds"][0]["carriage_mm"],
        )
        self.assertAlmostEqual(
            alternate["box_holds"][0]["first_second_tracking_p95_mm"], 1.2
        )
        self.assertAlmostEqual(
            alternate["box_holds"][0]["last_second_tracking_p95_mm"], 1.2
        )

    def test_packet_variants_require_a_shared_dropout_mask(self):
        with self.assertRaisesRegex(ValueError, "dropout mask"):
            self.run_fixture("paired_dropout", compare_packets=True)

    def test_five_gauges_isolate_lost_movement_from_an_intact_carriage(self):
        result = self.run_fixture(capstan_ratio=4)
        capstans = result["capstans"]
        row = capstans["reversals"][0]
        self.assertTrue(row["chest_to_a"]["reference_reversed"])
        self.assertAlmostEqual(row["chest_to_a"]["gain"], 0.6)
        self.assertIsNone(row["waist_to_b"]["gain"])
        self.assertAlmostEqual(row["raw_to_carriage"]["gain"], 0.6)
        self.assertAlmostEqual(result["reversals"][0]["carriage_gain"], 1)

    def test_raw_hold_reveals_a_drifting_stage(self):
        result = self.run_fixture("capstan_drift", capstan_ratio=4)
        hold = result["capstans"]["box_holds"][0]["chest_to_a"]
        self.assertTrue(hold["reference_steady"])
        self.assertAlmostEqual(hold["reference_drift_mm"], 0)
        self.assertLess(hold["error_drift_mm"], -0.10)

    def test_missing_waist_still_allows_chest_diagnostics(self):
        result = self.run_fixture("waist_dropout", capstan_ratio=2)
        hold = result["capstans"]["box_holds"][0]
        self.assertTrue(hold["chest_to_a"]["coverage"]["usable"])
        self.assertFalse(hold["waist_to_b"]["coverage"]["usable"])
        self.assertFalse(hold["raw_to_carriage"]["coverage"]["usable"])
        self.assertTrue(result["box_holds"][0]["verified_input_hold"])

    def test_equal_average_from_both_inputs_and_over_range_holds(self):
        result = self.run_fixture()
        self.assertNotIn("waveforms", result)
        steps = result["single_input_steps"]
        self.assertEqual([row["input"] for row in steps], ["A", "A", "B", "B"])
        for row in steps:
            self.assertAlmostEqual(row["carriage_gain_mm_per_mm"], 0.5)
            self.assertAlmostEqual(row["polar_gain_mm_per_mm"], 0.5, places=5)
        high, low = result["plateaus"][-2:]
        self.assertAlmostEqual(high["polar_mm"], 4, places=5)
        self.assertAlmostEqual(low["polar_mm"], -4, places=5)
        self.assertAlmostEqual(high["polar_drift_mm"], 0, places=4)
        sweep = result["redistributions"][0]
        self.assertTrue(sweep["verified_constant_mean"])
        self.assertTrue(sweep["carriage_steady"])
        self.assertTrue(sweep["polar_steady"])

    def test_distinguishes_mechanical_motion_from_h10_error(self):
        report = self.run_fixture("slip")
        low = report["plateaus"][-1]
        self.assertAlmostEqual(low["mechanical_error_mm"], 0, places=5)
        self.assertAlmostEqual(low["tracking_error_mm"], 0.30, places=5)
        sweep = report["redistributions"][0]
        self.assertTrue(sweep["verified_constant_mean"])
        self.assertFalse(sweep["carriage_steady"])
        self.assertFalse(sweep["polar_steady"])

    def test_detects_unequal_gains_and_a_missing_h10_sweep(self):
        steps = self.run_fixture("unequal_gain")["single_input_steps"]
        for row in steps:
            expected = 0.5 if row["input"] == "A" else 0.65
            self.assertAlmostEqual(row["carriage_gain_mm_per_mm"], expected)
            self.assertAlmostEqual(row["polar_gain_mm_per_mm"], expected, places=5)
        missing = self.run_fixture("polar_dropout")["redistributions"][0]
        self.assertTrue(missing["verified_constant_mean"])
        self.assertTrue(missing["carriage_steady"])
        self.assertFalse(missing["polar_coverage"]["usable"])
        self.assertIsNone(missing["polar_steady"])

    def test_unbalanced_or_unobserved_redistribution_does_not_count_as_verified(self):
        varying = self.run_fixture("changing_mean")["redistributions"][0]
        self.assertTrue(varying["gauge_coverage"]["usable"])
        self.assertGreater(varying["mean_range_mm"], 0.05)
        missing = self.run_fixture("gauge_dropout")["redistributions"][0]
        self.assertFalse(missing["gauge_coverage"]["usable"])
        self.assertGreater(missing["gauge_coverage"]["max_gap_s"], 0.25)
        for sweep in (varying, missing):
            self.assertFalse(sweep["verified_constant_mean"])
            self.assertIsNone(sweep["polar_steady"])

    def test_waveforms_locate_loss_of_depth_and_timing_in_the_correct_stage(self):
        for fault, distorted, intact in (
            ("mechanical_wave", "mechanical", "tracking"),
            ("h10_wave", "tracking", "mechanical"),
        ):
            with self.subTest(fault=fault):
                window = self.run_fixture(fault, 1.0)["waveforms"][0]
                self.assertGreater(window[intact]["signed_r"], 0.98)
                self.assertLess(window[distorted]["signed_r"], 0.85)
                self.assertLess(window["overall"]["signed_r"], 0.85)
                self.assertGreater(window[distorted]["peak_mae_mm"], 1.0)
                complete = [
                    row
                    for row in window[distorted]["cycles"]
                    if row["estimate_period_s"] is not None
                ]
                self.assertGreaterEqual(len(complete), 4)
                self.assertGreater(
                    np.ptp([row["reference_period_s"] for row in complete]), 5.0
                )
                np.testing.assert_array_equal(
                    np.sign(np.diff([row["estimate_period_s"] for row in complete])),
                    np.sign(np.diff([row["reference_period_s"] for row in complete])),
                )
                self.assertGreater(
                    np.ptp([row["reference_rise_mm"] for row in complete]), 3.0
                )
                self.assertLess(np.median([row["rise_gain"] for row in complete]), 0.8)
                self.assertLess(np.median([row["fall_gain"] for row in complete]), 0.8)
                self.assertGreater(
                    np.median([row["estimate_peak_delay_s"] for row in complete]), 0.8
                )

    def test_waveform_gaps_preserve_mechanical_scores_and_do_not_create_cycles(self):
        window = self.run_fixture("wave_dropout", 1.0)["waveforms"][0]
        self.assertAlmostEqual(window["mechanical"]["signed_r"], 1.0)
        self.assertEqual(window["mechanical"]["coverage"], 1.0)
        tracking = window["tracking"]
        self.assertLess(tracking["coverage"], 0.95)
        self.assertGreater(tracking["max_paired_gap_s"], 4.5)
        self.assertGreaterEqual(tracking["reference_cycles"], 5)
        lost = [row for row in tracking["cycles"] if row["start_s"] < 76 < row["end_s"]]
        self.assertEqual(len(lost), 1)
        self.assertIsNone(lost[0]["rise_gain"])
        self.assertIsNone(lost[0]["estimate_period_s"])

    def test_waveform_can_compare_inputs_to_h10_without_a_carriage_gauge(self):
        window = self.run_fixture("no_carriage_wave", 1.0)["waveforms"][0]
        self.assertIsNone(window["mechanical"]["signed_r"])
        self.assertIsNone(window["tracking"]["signed_r"])
        self.assertGreater(window["overall"]["signed_r"], 0.98)
        json.dumps(window, allow_nan=False)

    def test_waveforms_require_a_positive_finite_excursion(self):
        with self.assertRaisesRegex(ValueError, "min_cycle_excursion_mm"):
            self.run_fixture(waveform_excursion=0)


def motion_wave(time):
    periods = np.array([7, 10, 5, 12, 8, 7, 9])
    start = np.r_[62, 62 + np.cumsum(periods)]
    rise = [3, 7, 9, 4, 8, 6, 9]
    return np.select(
        [(left <= time) & (time < right) for left, right in zip(start[:-1], start[1:])],
        [
            -4 + depth * np.sin(np.pi * (time - left) / period) ** 2
            for left, period, depth in zip(start[:-1], periods, rise, strict=True)
        ],
        default=-4.0,
    )


if __name__ == "__main__":
    unittest.main()
