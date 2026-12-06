import csv
import json
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, call, patch

import numpy as np
from benchmark_optical_linkage import transmitted_travel
from check_polar_combiner import TRAVEL_LABELS, TRAVEL_TYPE, reversal_scores, score_xdf
from plan_combiner_bench import build_plan, marker_guide, windows_from_xdf, write_plan
from polar_voluntary_tracker import OUTLET_LABELS, ThreeLevelCalibration
from test_export_wearer_control import native_clock, xdf_chunk, xdf_stream
from test_polar_voluntary_tracker import anchor
from wearer_control_markers import CHANNEL, STREAM_TYPE, record


class CombinerPlanTests(unittest.TestCase):
    def test_guided_marker_records_each_operator_confirmation_at_its_own_time(self):
        _, plan = build_plan(4)
        plan["windows"] = plan["windows"][:1]
        provider = Mock()
        provider.local_clock.side_effect = [10.25, 16.3, 17.1]
        subscriber = provider.StreamOutlet.return_value.wait_for_consumers
        subscriber.side_effect = [False, True]
        with (
            TemporaryDirectory() as work,
            patch.dict("sys.modules", {"pylsl": provider}),
            patch("builtins.input", side_effect=["", "", ""]),
            patch("builtins.print"),
        ):
            path = Path(work) / "bench-markers.csv"
            record(path, guidance=marker_guide(plan))
            with path.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
        self.assertEqual(subscriber.call_count, 2)
        self.assertLess(
            max(
                i
                for i, observed in enumerate(provider.mock_calls)
                if observed == call.StreamOutlet().wait_for_consumers(0.5)
            ),
            provider.mock_calls.index(call.local_clock()),
        )
        self.assertEqual(
            [float(row["lsl_timestamp_s"]) for row in rows], [10.25, 16.3, 17.1]
        )
        self.assertEqual(
            [json.loads(row["marker"])["command"] for row in rows],
            ["block plateaus w01", "end", "complete"],
        )

    def test_planned_reversals_keep_tape_size_and_test_both_signs(self):
        frames, plan = build_plan(4)
        self.assertTrue(np.all(np.diff(np.asarray(frames)[:, 0]) > 0))
        self.assertEqual(len(plan["reversals"]), 18)
        self.assertTrue(
            any(row["condition"] == "four-second box" for row in plan["windows"])
        )
        rows = [w for w in plan["windows"] if w["kind"] == "plateaus"]
        times, a, b = np.asarray(frames).T
        for reversal in plan["reversals"]:
            approach, start, end = [
                rows[reversal[k]] for k in ("approach", "from", "to")
            ]
            target = np.interp(
                [w["nominal_start_s"] for w in (approach, start, end)],
                times,
                (a + b) / 2,
            )
            first, second = np.diff(target)
            self.assertLess(first * second, 0)
            self.assertAlmostEqual(second, reversal["direction"] * 0.125)
            self.assertGreaterEqual(end["nominal_end_s"] - end["nominal_start_s"], 5.9)
        self.assertLessEqual(np.max(np.abs((a + b) / 2)), 5.0)

    def test_feed_play_plan_commands_weighted_raw_motion_at_wide_positions(self):
        frames, plan = build_plan(4, feed_play_positions=(-16, 21))
        time, a, b = np.asarray(frames).T
        plateaus = [w for w in plan["windows"] if w["kind"] == "plateaus"]
        self.assertEqual(len(plan["reversals"]), 18)
        self.assertEqual(plan["capstan_ratio"], 4)
        self.assertEqual(
            sum(w["kind"] == "redistributions" for w in plan["windows"]), 6
        )
        for reversal in plan["reversals"]:
            start, end = [
                plateaus[reversal[k]]["nominal_start_s"] for k in ("from", "to")
            ]
            stages = np.column_stack(
                (np.interp([start, end], time, a), np.interp([start, end], time, b))
            )
            raw_change = np.diff(stages, axis=0)[0] * [-8, -8 / 3]
            self.assertAlmostEqual(
                raw_change @ [0.25, 0.75], -reversal["direction"] * 0.48
            )
            if reversal["input"] == "both":
                self.assertAlmostEqual(raw_change[0], raw_change[1])
            level = reversal["condition"].split()[0]
            self.assertAlmostEqual(
                stages[0].mean(), {"middle": 0, "high": 21, "low": -16}[level]
            )
        with self.assertRaisesRegex(ValueError, "straddle"):
            build_plan(4, feed_play_positions=(1, 21))

    def test_equal_plan_exports_both_command_coordinate_systems_and_outer_holds(self):
        with TemporaryDirectory() as work:
            path = Path(work) / "equal"
            write_plan(path, 2, feed_play_positions=(-17, 16.5), chest_fraction=0.5)
            with (path / "stage-targets.csv").open(
                encoding="utf-8", newline=""
            ) as file:
                stages = np.asarray(list(csv.reader(file))[1:], dtype=float)
            with (path / "raw-tape-targets.csv").open(
                encoding="utf-8", newline=""
            ) as file:
                raw = np.asarray(list(csv.reader(file))[1:], dtype=float)
            plan = json.loads((path / "plan.json").read_bytes())
        self.assertEqual(plan["chest_fraction"], 0.5)
        self.assertEqual(plan["capstan_ratio"], 2)
        np.testing.assert_array_equal(raw[:, 0], stages[:, 0])
        np.testing.assert_allclose(raw[:, 1:], -2 * stages[:, 1:], atol=1e-6)
        self.assertLessEqual(np.max(abs(stages[:, 1:].mean(axis=1))), 20)
        box = next(w for w in plan["windows"] if w.get("holds"))
        levels = np.interp(
            [h["nominal_start_s"] for h in box["holds"]],
            stages[:, 0],
            stages[:, 1:].mean(axis=1),
        )
        np.testing.assert_array_equal(levels, [16.5, -17] * 4)
        with self.assertRaisesRegex(ValueError, "two-tape feed play"):
            build_plan(2, chest_fraction=0.5)

    def test_xdf_compiles_observed_marks_instead_of_the_command_times(self):
        _, plan = build_plan(3)
        events = []
        times = []
        for j, window in enumerate(plan["windows"]):
            start = 100 + j * 24.0
            events.append(f"block {window['kind']} {window['id']}")
            times.append(start)
            for i, hold in enumerate(window.get("holds", [])):
                events.extend([f"hold {hold['label']}", "end"])
                times.extend([start + 2 + i * 2, start + 3.5 + i * 2])
            events.append("end")
            times.append(start + 21)
        times.append(times[-1] + 1)
        events.append("complete")
        payload = [
            [json.dumps({"sequence": i, "command": command})]
            for i, command in enumerate(events, 1)
        ]
        with TemporaryDirectory() as work:
            xdf = Path(work) / "bench.xdf"

            def save():
                xdf.write_bytes(
                    b"XDF:"
                    + xdf_chunk(1, b"<info><version>1.0</version></info>")
                    + xdf_stream(
                        6,
                        STREAM_TYPE,
                        "bench-markers",
                        (CHANNEL,),
                        times,
                        payload,
                        strings=True,
                    )
                )

            save()
            result = windows_from_xdf(
                xdf, plan, "bench-markers", [-3.1, 0.1, 3.2], 0.005, 0.5
            )
            self.assertAlmostEqual(result["plateaus"][0]["start_s"], 100)
            self.assertEqual(result["setup_mm"], [-3.1, 0.1, 3.2])
            self.assertEqual(len(result["reversals"]), 18)
            self.assertEqual(len(result["box_holds"]), 8)
            feed = {**plan, "capstan_ratio": plan["reduction"]}
            self.assertEqual(
                windows_from_xdf(
                    xdf, feed, "bench-markers", [-3.1, 0.1, 3.2], 0.005, 0.5
                )["capstan_ratio"],
                3,
            )
            payload[0] = [
                json.dumps({"sequence": 1, "command": "block plateaus wrong-id"})
            ]
            save()
            with self.assertRaisesRegex(ValueError, "planned window"):
                windows_from_xdf(
                    xdf, plan, "bench-markers", [-3.1, 0.1, 3.2], 0.005, 0.5
                )

    def test_reversal_report_distinguishes_actual_input_and_tracking_loss(self):
        rows = [
            {
                "input_a_mm": -0.75,
                "input_b_mm": -0.75,
                "carriage_mm": -0.75,
                "polar_mm": -0.75,
            },
            {"input_a_mm": 0, "input_b_mm": 0, "carriage_mm": 0, "polar_mm": 0},
            {
                "input_a_mm": -0.125,
                "input_b_mm": -0.125,
                "carriage_mm": -0.08,
                "polar_mm": -0.04,
            },
        ]
        for row in rows:
            row["expected_mm"] = (row["input_a_mm"] + row["input_b_mm"]) / 2
        spec = [
            dict(
                approach=0,
                **{"from": 1},
                to=2,
                input="both",
                direction=-1,
                condition="middle",
                target_mean_step_mm=0.125,
            )
        ]
        result = reversal_scores(rows, spec, 0.05)[0]
        self.assertTrue(result["verified_reversal"])
        self.assertAlmostEqual(result["carriage_gain"], 0.64)
        self.assertAlmostEqual(result["polar_gain"], 0.32)
        self.assertAlmostEqual(result["tracking_gain"], 0.5)
        rows[-1].pop("polar_mm")
        self.assertIsNone(reversal_scores(rows, spec, 0.05)[0]["polar_gain"])
        rows[-1]["input_b_mm"] = 0
        self.assertFalse(reversal_scores(rows, spec, 0.05)[0]["verified_reversal"])
        rows[-1].update(input_a_mm=-0.25, input_b_mm=-0.25, expected_mm=-0.25)
        self.assertEqual(
            reversal_scores(rows, spec, 0.05)[0]["status"], "wrong_step_size"
        )

    def run_generated_plan(
        self, *, feed_play=False, chest_fraction=0.25, installed_fraction=None
    ):
        ratio = 2 if chest_fraction == 0.5 else 4
        positions = (-17, 16.5) if chest_fraction == 0.5 else (-16, 21)
        frames, plan = build_plan(
            ratio,
            feed_play_positions=positions if feed_play else None,
            chest_fraction=chest_fraction,
        )
        nominal, target_a, target_b = np.asarray(frames).T
        grid = np.arange(0.02, nominal[-1] + 0.25, 0.1)
        time = grid + 100
        a = np.interp(grid, nominal, target_a)
        b = np.interp(grid, nominal, target_b)
        labels = TRAVEL_LABELS
        if feed_play:
            stage_a, stage_b = (0.5, 0.5) if chest_fraction == 0.5 else (0.125, 0.375)
            chest, waist = -a / stage_a, -b / stage_b
            if installed_fraction is not None:
                stage_a = 2 * installed_fraction / ratio
                stage_b = 2 * (1 - installed_fraction) / ratio
                a, b = -chest * stage_a, -waist * stage_b
            a = transmitted_travel(a, 0.05 * stage_a, relaxation=0)
            b = transmitted_travel(b, 0.05 * stage_b, relaxation=0)
            carriage = transmitted_travel((a + b) / 2, 0.03, relaxation=0)
            gauges = np.column_stack((a, b, carriage, chest, waist))
            labels += ("raw_chest_mm", "raw_waist_mm")
        else:
            carriage = (a + b) / 2
            gauges = np.column_stack((a, b, carriage))
        marker_times = []
        commands = []
        for w in plan["windows"]:
            marker_times.append(100.02 + w["nominal_start_s"])
            commands.append(f"block {w['kind']} {w['id']}")
            for hold in w.get("holds", []):
                marker_times.extend(
                    [100 + hold["nominal_start_s"], 100 + hold["nominal_end_s"]]
                )
                commands.extend([f"hold {hold['label']}", "end"])
            marker_times.append(99.98 + w["nominal_end_s"])
            commands.append("end")
        marker_times.append(time[-1] + 1)
        commands.append("complete")
        payload = [
            [json.dumps({"sequence": i, "command": c})]
            for i, c in enumerate(commands, 1)
        ]
        measured_level = 0.5 + (1.0 if feed_play else 0.6) * carriage / 6
        native_time = [native_clock(t, 2) for t in time]
        calibration = ThreeLevelCalibration.fit(*(anchor(x / 15) for x in (-3, 0, 3)))
        with TemporaryDirectory() as work:
            root = Path(work)
            setup = root / "bench-polar.setup.json"
            setup.write_text(
                json.dumps(
                    {
                        "windows_lsl_s": {
                            name: [native_clock(90 + i, 2), native_clock(90.5 + i, 2)]
                            for i, name in enumerate(("low", "middle", "high"))
                        },
                        "calibration": asdict(calibration),
                    }
                )
            )
            xdf = root / "bench.xdf"
            xdf.write_bytes(
                b"XDF:"
                + xdf_chunk(1, b"<info><version>1.0</version></info>")
                + xdf_stream(
                    6,
                    STREAM_TYPE,
                    "bench-markers",
                    (CHANNEL,),
                    marker_times,
                    payload,
                    strings=True,
                )
                + xdf_stream(
                    3,
                    TRAVEL_TYPE,
                    "gauges",
                    labels,
                    time,
                    gauges,
                )
                + xdf_stream(
                    2,
                    "PolarControl",
                    "bench-polar",
                    OUTLET_LABELS,
                    time,
                    np.column_stack(
                        (measured_level, native_time, native_time, native_time)
                    ),
                )
            )
            windows = root / "windows.json"
            observed = windows_from_xdf(
                xdf, plan, "bench-markers", [-3, 0, 3], 0.005, 0.5
            )

            def score(**nominal):
                windows.write_text(json.dumps(observed))
                return score_xdf(
                    xdf,
                    setup,
                    windows,
                    "gauges",
                    0.005,
                    settle=0.75,
                    max_gap=0.25,
                    repeat_mm=0.01 if feed_play else 0.05,
                    quiet_mm=0.02 if feed_play else 0.05,
                    **nominal,
                )

            report = score()
            if chest_fraction == 0.5:
                self.assertEqual(observed["chest_fraction"], 0.5)
                with self.assertRaisesRegex(ValueError, "Chest fraction must match"):
                    score(chest_fraction=0.25)
            observed["box_holds"][0]["end_s"] -= 0.15
            self.assertFalse(score()["box_holds"][0]["verified_input_hold"])
        return report

    def test_complete_plan_scores_holds_reversals_exchanges_and_pace_from_xdf(self):
        report = self.run_generated_plan()
        self.assertEqual(len(report["reversals"]), 18)
        for movement in report["reversals"]:
            self.assertTrue(movement["verified_reversal"])
            self.assertAlmostEqual(movement["carriage_gain"], 1)
            self.assertAlmostEqual(movement["polar_gain"], 0.6)
        self.assertTrue(
            all(
                w["verified_constant_mean"] and w["polar_steady"]
                for w in report["redistributions"]
            )
        )
        self.assertEqual(len(report["waveforms"]), 2)
        self.assertTrue(
            all(w["overall"]["signed_r"] > 0.99 for w in report["waveforms"])
        )
        self.assertTrue(
            all(row["polar_range_mm"] < 0.001 for row in report["plateaus"])
        )
        self.assertEqual(len(report["box_holds"]), 8)
        for i, hold in enumerate(report["box_holds"]):
            self.assertTrue(hold["verified_input_hold"])
            self.assertAlmostEqual(hold["duration_s"], 4)
            self.assertAlmostEqual(hold["carriage_mm"], (-1) ** i * 4)
            self.assertAlmostEqual(hold["polar_mm"], (-1) ** i * 2.4)

    def test_generated_feed_plan_scores_every_raw_reversal_and_exchange(self):
        report = self.run_generated_plan(feed_play=True)
        strokes = report["capstans"]["raw_reversals"]
        self.assertEqual(len(strokes), 18)
        for stroke in strokes:
            self.assertTrue(stroke["verified_reversal"], stroke)
            self.assertTrue(stroke["retained_at_least_half"], stroke)
            self.assertAlmostEqual(stroke["raw_change_mm"], 0.48)
            self.assertAlmostEqual(stroke["carriage_shortfall_mm"], 0.03)
            self.assertTrue(stroke["detected_within_1_s"], stroke)
            self.assertGreaterEqual(stroke["response_delay_s"], 0.2 - 1e-8)
        exchanges = report["capstans"]["raw_redistributions"]
        self.assertEqual(len(exchanges), 6)
        self.assertTrue(all(row["verified_constant_mean"] for row in exchanges))
        self.assertTrue(all(row["polar_steady"] for row in exchanges))

    def test_equal_capstan_replay_measures_small_reversals_and_outer_holds(self):
        report = self.run_generated_plan(feed_play=True, chest_fraction=0.5)
        capstans = report["capstans"]
        self.assertEqual(capstans["chest_fraction"], 0.5)
        self.assertEqual(capstans["ratio"], 2)
        self.assertEqual(len(capstans["raw_reversals"]), 18)
        for stroke in capstans["raw_reversals"]:
            self.assertTrue(stroke["verified_reversal"], stroke)
            self.assertTrue(stroke["detected_within_1_s"], stroke)
            self.assertAlmostEqual(stroke["raw_change_mm"], 0.48)
            self.assertAlmostEqual(
                stroke["polar_change_equivalent_mm"],
                0.37 if stroke["input"] == "both" else 0.395,
            )
        self.assertTrue(
            all(
                row["verified_constant_mean"] for row in capstans["raw_redistributions"]
            )
        )
        self.assertEqual(len(report["box_holds"]), 8)
        for hold, position in zip(report["box_holds"], [16.5, -17] * 4, strict=True):
            self.assertTrue(hold["verified_input_hold"], hold)
            self.assertLess(abs(hold["polar_mm"] - position), 0.04)

    def test_equal_raw_exchanges_expose_an_unequal_installed_capstan_pair(self):
        report = self.run_generated_plan(
            feed_play=True, chest_fraction=0.5, installed_fraction=0.25
        )
        exchanges = report["capstans"]["raw_redistributions"]
        self.assertEqual(len(exchanges), 6)
        self.assertTrue(all(row["verified_constant_mean"] for row in exchanges))
        self.assertTrue(all(not row["polar_steady"] for row in exchanges))


if __name__ == "__main__":
    unittest.main()
