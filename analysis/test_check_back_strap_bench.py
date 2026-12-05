import json
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from benchmark_optical_linkage import transmitted_travel
from check_back_strap_bench import score_back_strap, score_xdf
from plan_combiner_bench import build_plan, marker_guide, windows_from_xdf, write_plan
from polar_play import play_readout
from polar_voluntary_tracker import (
    COMPARISON_TYPE,
    OUTLET_LABELS,
    SHORT_PACKET_LEVELS,
    ThreeLevelCalibration,
)
from stream_combiner_gauges import TRAVEL_LABELS, TRAVEL_TYPE
from test_export_wearer_control import native_clock, xdf_chunk, xdf_stream
from test_polar_voluntary_tracker import anchor
from wearer_control_markers import CHANNEL, STREAM_TYPE


class BackStrapBenchTests(unittest.TestCase):
    def test_single_stage_plan_reverses_the_exact_strap_stroke(self):
        frames, plan = build_plan(2, back_strap=True)
        clocks, input_mm, unused = np.asarray(frames).T
        np.testing.assert_array_equal(unused, 0)
        self.assertEqual(len(plan["reversals"]), 6)
        self.assertEqual(plan["mechanism"], "back_strap")
        self.assertEqual(sum(len(w.get("holds", ())) for w in plan["windows"]), 4)
        plateaus = [w for w in plan["windows"] if w["kind"] == "plateaus"]
        for item in plan["reversals"]:
            i, j, k = (item[key] for key in ("approach", "from", "to"))
            starts = [plateaus[n]["nominal_start_s"] for n in (i, j, k)]
            previous, following = np.diff(np.interp(starts, clocks, input_mm))
            self.assertLess(previous * following, 0)
            self.assertAlmostEqual(following, 0.48 * item["direction"])
            self.assertAlmostEqual(item["target_input_step_mm"], 0.48)

    def stage_measurement(self, *, have_polar=True):
        clock = np.arange(14, step=0.02)
        input_mm = np.where(clock < 4.5, 1.5, np.where(clock < 9, 0.0, 0.48))
        carriage = np.where(clock < 4.5, 0.75, np.where(clock < 9, 0.0, 0.14))
        polar_mm = np.where(clock < 9, carriage, 0.12 if have_polar else np.nan)
        protocol = {
            "mechanism": "back_strap",
            "reduction": 2,
            "setup_mm": [-3.0, 0.0, 3.0],
            "min_cycle_excursion_mm": 0.10,
            "plateaus": [
                dict(condition="reversal", start_s=a, end_s=b)
                for a, b in ((0, 4.4), (4.5, 8.9), (9, 13.4))
            ],
            "reversals": [
                {
                    "condition": "reversal",
                    "direction": 1,
                    "target_input_step_mm": 0.48,
                    "approach": 0,
                    "from": 1,
                    "to": 2,
                }
            ],
            "waveforms": [],
            "box_holds": [],
        }
        return score_back_strap(
            clock,
            input_mm,
            carriage,
            clock,
            0.5 + polar_mm / 6,
            protocol,
            0,
            settle=0.25,
            max_gap=0.08,
            repeat_mm=0.01,
            quiet_mm=0.03,
        )

    def test_reversal_separates_mechanical_loss_from_h10_readout_loss(self):
        step = self.stage_measurement()["reversals"][0]
        self.assertEqual(step["outcome"], "measured")
        self.assertAlmostEqual(step["input_carriage_equivalent_mm"], 0.24)
        self.assertAlmostEqual(step["carriage_step_mm"], 0.14)
        self.assertAlmostEqual(step["mechanical_loss_mm"], 0.10)
        self.assertAlmostEqual(step["readout_loss_mm"], 0.02)

    def test_missing_polar_keeps_independent_gauge_result(self):
        step = self.stage_measurement(have_polar=False)["reversals"][0]
        self.assertEqual(step["outcome"], "polar_unavailable")
        self.assertAlmostEqual(step["mechanical_loss_mm"], 0.10)
        self.assertIsNone(step["readout_loss_mm"])

    def test_whole_generated_plan_scores_marked_xdf_with_two_real_gauge_columns(self):
        self.assert_full_xdf_scoring(2)

    def test_direct_drive_scores_the_same_input_stroke_with_no_reduction(self):
        self.assert_full_xdf_scoring(1)
        with self.assertRaises(ValueError):
            build_plan(1)

    def test_intermediate_reduction_scores_the_same_input_stroke_at_two_thirds(self):
        self.assert_full_xdf_scoring(1.5)
        with self.assertRaises(ValueError):
            build_plan(1.5)

    def test_strap_play_is_fitted_on_middle_reversals_and_scored_on_later_blocks(self):
        report = self.assert_full_xdf_scoring(1.5, play_fixture="partial")
        comparison = report["strap_play"]
        fit = comparison["fit"]
        self.assertEqual(fit["status"], "resolved")
        self.assertAlmostEqual(fit["radius_mm"], 0.1, places=3)
        self.assertAlmostEqual(fit["direct_fraction"], 0.55, places=3)
        rows = comparison["held_out"]
        self.assertEqual(len(rows["reversals"]), 4)
        self.assertEqual(len(rows["box_holds"]), 4)
        for reversal in rows["reversals"]:
            self.assertAlmostEqual(reversal["overall_gain"], 1, places=6)
            self.assertFalse(reversal["condition"].startswith("middle"))
        for hold in rows["box_holds"]:
            self.assertGreater(hold["start_s"], fit["fit_end_s"])
            self.assertAlmostEqual(hold["polar_mm"], hold["input_mm"] / 1.5, places=6)
        self.assertLess(rows["waveforms"][0]["overall"]["level_rmse_mm"], 0.01)
        changed = self.assert_full_xdf_scoring(1.5, play_fixture="changed_after_fit")
        self.assertEqual(changed["strap_play"]["fit"], fit)
        change_rows = changed["strap_play"]["held_out"]["reversals"]
        self.assertEqual(
            [r["polar_step_mm"] for r in change_rows],
            [r["polar_step_mm"] for r in rows["reversals"]],
        )
        self.assertNotEqual(
            change_rows[0]["carriage_step_mm"], rows["reversals"][0]["carriage_step_mm"]
        )

    def test_no_strap_correction_is_selected_for_a_direct_link_with_readout_noise(self):
        report = self.assert_full_xdf_scoring(1.5, play_fixture="direct")
        self.assertEqual(report["strap_play"]["fit"]["status"], "within_repeatability")
        self.assertNotIn("held_out", report["strap_play"])

    def test_strap_play_requires_continuous_gauge_coverage_during_a_reversal(self):
        report = self.assert_full_xdf_scoring(1.5, play_fixture="missing_gauge")
        self.assertEqual(
            report["strap_play"]["fit"]["status"], "unusable_gauge_coverage"
        )
        self.assertNotIn("held_out", report["strap_play"])

    def test_guide_holds_separate_linkage_motion_from_polar_readout_in_xdf(self):
        report = self.assert_full_xdf_scoring(2, guide_holds=True)
        checks = report["guide_holds"]
        self.assertEqual(len(checks), 4)
        for check in checks:
            with self.subTest(condition=check["condition"]):
                direction = np.sign(check["target_guide_step_mm"])
                self.assertEqual(check["outcome"], "measured")
                self.assertAlmostEqual(check["anchor_range_carriage_mm"], 0)
                self.assertAlmostEqual(check["guide_step_mm"], direction * 2)
                self.assertAlmostEqual(
                    check["carriage_false_step_mm"], direction * 0.24
                )
                self.assertAlmostEqual(check["polar_false_step_mm"], direction * 0.20)
                self.assertAlmostEqual(
                    check["readout_step_error_mm"], -direction * 0.04
                )
                self.assertAlmostEqual(check["polar_return_error_mm"], 0)

    def test_anchor_motion_between_guide_plateaus_invalidates_that_perturbation(self):
        report = self.assert_full_xdf_scoring(2, guide_holds=True, anchor_slip=True)
        first, *others = report["guide_holds"]
        self.assertEqual(first["outcome"], "anchor_moved")
        self.assertAlmostEqual(first["anchor_range_carriage_mm"], 0.25)
        self.assertNotIn("polar_false_step_mm", first)
        self.assertTrue(all(check["outcome"] == "measured" for check in others))

    def test_short_direct_and_alternatives_use_one_physical_reference(self):
        report = self.assert_full_xdf_scoring(1.5, comparison="valid")
        selected = report["packet_comparison"]
        self.assertEqual(selected["feedback_mapping"], "polar_packet_short")
        self.assertEqual(
            set(selected["alternatives"]),
            set(SHORT_PACKET_LEVELS) - {"polar_packet_short"},
        )
        direct = selected["alternatives"]["polar_direct"]
        step, alt_step = report["reversals"][0], direct["reversals"][0]
        self.assertEqual(step["carriage_step_mm"], alt_step["carriage_step_mm"])
        self.assertAlmostEqual(alt_step["polar_step_mm"], 0.75 * step["polar_step_mm"])
        hold, alt_hold = report["box_holds"][0], direct["box_holds"][0]
        self.assertEqual(hold["carriage_mm"], alt_hold["carriage_mm"])
        self.assertAlmostEqual(alt_hold["polar_mm"], 0.75 * hold["polar_mm"])
        self.assertEqual(
            report["waveforms"][0]["mechanical"], direct["waveforms"][0]["mechanical"]
        )

    def test_declared_comparison_must_exist_and_match_selected_readout(self):
        for fault, message in (
            ("missing", "Expected one PolarControlComparison stream"),
            ("clock", "must share every original emission tick"),
            ("level", "active mapping or its dropout mask"),
            ("dropout", "active mapping or its dropout mask"),
        ):
            with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, message):
                self.assert_full_xdf_scoring(1.5, comparison=fault)

    def assert_full_xdf_scoring(
        self,
        ratio,
        *,
        guide_holds=False,
        anchor_slip=False,
        comparison=None,
        play_fixture=None,
    ):
        frames, plan = build_plan(ratio, back_strap=True, guide_holds=guide_holds)
        planned_time, planned_input, planned_guide = np.asarray(frames).T
        start = 32
        events = []
        for w in plan["windows"]:
            events.append(
                (start + w["nominal_start_s"], f"block {w['kind']} {w['id']}")
            )
            for h in w.get("holds", []):
                events.append((start + h["nominal_start_s"], f"hold {h['label']}"))
                events.append((start + h["nominal_end_s"], "end"))
            events.append((start + w["nominal_end_s"], "end"))
        events.append((start + planned_time[-1] + 1, "complete"))
        self.assertEqual(len(events), len(list(marker_guide(plan))))
        marker_t, commands = zip(*events, strict=True)
        markers = [
            [json.dumps({"sequence": i, "command": command})]
            for i, command in enumerate(commands, 1)
        ]
        times = np.arange(start - 1, marker_t[-1] + 1, 0.02)
        raw_input = np.interp(times - start, planned_time, planned_input)
        carriage = transmitted_travel(raw_input / ratio, 0.10, relaxation=0)
        if play_fixture in ("partial", "changed_after_fit", "missing_gauge"):
            carriage = play_readout(raw_input / ratio, 0.10, 0.55)
        elif play_fixture == "direct":
            carriage = raw_input / ratio
        guide = np.interp(times - start, planned_time, planned_guide)
        if anchor_slip:
            plateaus = [w for w in plan["windows"] if w["kind"] == "plateaus"]
            before = plateaus[plan["guide_holds"][0]["before"]]
            ramp = times - start - before["nominal_end_s"]
            raw_input[(ramp > 0.25) & (ramp < 0.75)] += 0.5
        gauge = np.column_stack(
            (
                raw_input,
                guide if guide_holds else np.full(len(times), np.nan),
                carriage + 0.12 * guide,
            )
        )
        readings = np.zeros((len(times), len(OUTLET_LABELS)))
        readings[:, 0] = 0.5 + carriage / 7 + 0.10 * guide / 6
        if play_fixture:
            readings[:, 0] = 0.5 + carriage / 6
        if play_fixture == "direct":
            readings[:, 0] += 0.005 * np.sin(2 * np.pi * 1.6 * times)
        if play_fixture == "changed_after_fit":
            later = start + plan["windows"][5]["nominal_end_s"]
            gauge[times > later, 2] *= 0.8
        if play_fixture == "missing_gauge":
            ramp = times - (start + plan["windows"][0]["nominal_end_s"])
            gauge[(ramp > 0) & (ramp < 0.4), 2] = np.nan
        # Publish each generated gauge measurement slightly after its paired
        # Polar emission so clock-rounding cannot change their order.
        gauge_time = times + 0.001 if play_fixture else times
        packet_setup = {}
        packet_stream = b""
        if comparison:
            packet_setup = {
                "comparison_source_id": "packet-variants",
                "packet_short_check": {
                    "feedback_mapping": "polar_packet_short",
                    "comparison_channels": list(SHORT_PACKET_LEVELS),
                },
            }
            variants = 0.5 + (readings[:, :1] - 0.5) * np.array([0.75, 1.05, 1, 1.15])
            variants[:, 2] = readings[:, 0]
            if comparison == "dropout":
                variants[90, 0] = np.nan
            if comparison == "level":
                variants[90, 2] += 0.1
            if comparison != "missing":
                packet_stream = xdf_stream(
                    4,
                    COMPARISON_TYPE,
                    "packet-variants",
                    SHORT_PACKET_LEVELS,
                    times + (0.02 if comparison == "clock" else 0),
                    variants,
                )
        calibration = ThreeLevelCalibration.fit(anchor(-0.2), anchor(0), anchor(0.2))
        with TemporaryDirectory() as work:
            root = Path(work)
            controls = root / "polar.setup.json"
            controls.write_text(
                json.dumps(
                    {
                        "calibration": asdict(calibration),
                        "windows_lsl_s": {
                            name: [native_clock(s, 2), native_clock(s + 1, 2)]
                            for name, s in (("low", 1), ("middle", 3), ("high", 5))
                        },
                        **packet_setup,
                    }
                ),
                encoding="utf-8",
            )
            archive = root / "test.xdf"
            archive.write_bytes(
                b"XDF:"
                + xdf_chunk(1, b"<info><version>1.0</version></info>")
                + xdf_stream(
                    1,
                    STREAM_TYPE,
                    "markers",
                    (CHANNEL,),
                    marker_t,
                    markers,
                    strings=True,
                )
                + xdf_stream(2, "PolarControl", "polar", OUTLET_LABELS, times, readings)
                + xdf_stream(3, TRAVEL_TYPE, "gauges", TRAVEL_LABELS, gauge_time, gauge)
                + packet_stream
            )
            destination = root / "run"
            write_plan(destination, ratio, back_strap=True, guide_holds=guide_holds)
            compiled = windows_from_xdf(
                archive,
                json.loads((destination / "plan.json").read_bytes()),
                "markers",
                [-3, 0, 3],
                0.005,
                0.1,
            )
            protocol = root / "windows.json"
            protocol.write_text(json.dumps(compiled), encoding="utf-8")
            report = score_xdf(
                archive,
                controls,
                protocol,
                "gauges",
                0.005,
                settle=0.5,
                max_gap=0.25,
                repeat_mm=0.01,
                quiet_mm=0.03,
                **({"check_strap_play": True} if play_fixture else {}),
            )

        self.assertEqual(report["mechanism"], "back_strap")
        self.assertEqual(report["reduction"], ratio)
        if not comparison:
            self.assertNotIn("packet_comparison", report)
        self.assertEqual(len(report["reversals"]), 6)
        self.assertTrue(all(h["verified_input_hold"] for h in report["box_holds"]))
        self.assertTrue(all(h["verified_carriage_hold"] for h in report["box_holds"]))
        if play_fixture:
            return report
        for step in report["reversals"]:
            self.assertEqual(step["outcome"], "measured")
            self.assertAlmostEqual(abs(step["target_carriage_step_mm"]), 0.48 / ratio)
            expected_travel = 0.48 / ratio - 0.10
            self.assertAlmostEqual(abs(step["carriage_step_mm"]), expected_travel)
            self.assertAlmostEqual(step["mechanical_loss_mm"], 0.10)
            self.assertAlmostEqual(step["readout_loss_mm"], expected_travel / 7)
        return report
