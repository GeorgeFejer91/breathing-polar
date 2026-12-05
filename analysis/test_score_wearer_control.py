import csv
import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from score_wearer_control import cycle_score, observed_at, score, transition, waveform


def stream(time, signal, clipped=None):
    flags = np.zeros(len(time)) if clipped is None else clipped
    return np.column_stack((time, signal, flags))


class WearerControlTest(unittest.TestCase):
    def test_scoring_uses_actual_emissions_and_drops_stale_or_blank_levels(self):
        samples = stream([0.11, 0.21, 0.3, 0.5], [0.2, 0.6, np.nan, 0.9])
        time = np.array([0.0, 0.10, 0.20, 0.29, 0.31, 0.45, 0.5, 0.7])
        observed = observed_at(samples, time, 0.10)
        np.testing.assert_equal(
            observed, [np.nan, np.nan, 0.2, 0.6, np.nan, np.nan, 0.9, np.nan]
        )

    def test_perfect_correlation_can_coexist_with_half_the_control(self):
        time = np.arange(41) / 10
        reference = 0.15 + 0.2 * time
        scaled = 0.5 + 0.5 * (reference - 0.5)
        self.assertAlmostEqual(waveform(reference, scaled)["signed_r"], 1)
        measured = transition(time, reference, scaled, 0.1)
        self.assertAlmostEqual(measured["control_gain"], 0.5)
        self.assertAlmostEqual(measured["arrival_delay_s"], 1)
        self.assertEqual(
            transition(time, reference, -scaled, 0.1)["outcome"], "reversed"
        )
        self.assertEqual(
            transition(time, reference, np.zeros(len(time)), 0.1)["outcome"], "missed"
        )

    def test_phase_and_pace_cover_only_observed_cycles_and_keep_reference_support(self):
        time = np.arange(700) / 10
        turns = np.interp(time, [0, 35, 70], [0, 4, 12])
        reference = 0.5 + 0.35 * np.cos(2 * np.pi * turns)
        complete = cycle_score(time, reference, reference, 0.1)
        self.assertAlmostEqual(complete["phase_locking"], 1)
        self.assertAlmostEqual(complete["phase_coverage"], 1)
        estimate = reference.copy()
        estimate[270:520] = np.nan
        missing = cycle_score(time, reference, estimate, 0.1)
        self.assertEqual(complete["reference_cycles"], missing["reference_cycles"])
        self.assertLess(missing["phase_coverage"], 0.8)
        self.assertLess(missing["estimated_cycles"], complete["reference_cycles"])
        slow = cycle_score(time[:350], reference[:350], reference[:350], 0.1)
        fast = cycle_score(time[350:], reference[350:], reference[350:], 0.1)
        self.assertGreater(
            fast["estimated_median_bpm"], 1.8 * slow["estimated_median_bpm"]
        )

    def test_cli_measures_overshoot_clipping_and_four_second_plateaus(self):
        time = np.arange(321) / 10
        reference = np.interp(
            time,
            [0, 4, 8, 12, 16, 20, 24, 28, 32],
            [0, 1.2, 1.2, -0.2, -0.2, 0.5, 0.5, 0.5, 0.5],
        )
        displayed = np.clip(reference, 0, 1)
        clipped = reference != displayed
        events = [
            {"kind": "transition", "label": "large", "start_s": 0, "end_s": 4},
            {
                "kind": "hold",
                "label": "high",
                "start_s": 4,
                "end_s": 8,
                "airflow_verified": True,
            },
            {
                "kind": "transition",
                "label": "large",
                "start_s": 8,
                "end_s": 12,
                "after_hold": True,
            },
            {
                "kind": "hold",
                "label": "low",
                "start_s": 12,
                "end_s": 16,
                "airflow_verified": True,
            },
            {"kind": "transition", "label": "small", "start_s": 16, "end_s": 20},
            {
                "kind": "hold",
                "label": "middle",
                "start_s": 20,
                "end_s": 24,
                "airflow_verified": False,
            },
        ]
        blocks = [
            {
                "name": "box",
                "condition": "synthetic",
                "start_s": 0,
                "end_s": 32,
                "events": events,
            }
        ]
        with TemporaryDirectory() as directory:
            log = Path(directory) / "samples.csv"
            annotations = Path(directory) / "annotations.json"
            annotations.write_text(json.dumps({"blocks": blocks}))
            with log.open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(("time_s", "source", "level", "clipped"))
                for t, r, d, cap in zip(
                    time, reference, displayed, clipped, strict=True
                ):
                    writer.writerows(
                        (
                            (t, "vernier", r, ""),
                            (t, "polar", r, ""),
                            (t, "display", d, int(cap)),
                            (t, "polar_direct", "" if t == 5 else r, ""),
                            (t, "polar_packet_lead", -r, ""),
                        )
                    )
            command = [
                sys.executable,
                str(Path(__file__).with_name("score_wearer_control.py")),
                str(log),
                str(annotations),
            ]
            report = subprocess.run(
                [
                    *command,
                    "--settle-s",
                    "0.5",
                    "--max-age-s",
                    "0.2",
                    "--min-excursion",
                    "0.1",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        block = json.loads(report.stdout)["blocks"][0]
        self.assertEqual(
            block["waveforms"]["display"]["logged_clipped_frames"], int(clipped.sum())
        )
        self.assertGreater(block["waveforms"]["polar"]["logged_samples_above_setup"], 0)
        self.assertGreater(block["waveforms"]["polar"]["logged_samples_below_setup"], 0)
        self.assertAlmostEqual(
            block["events"][0]["outputs"]["polar"]["control_gain"], 1
        )
        self.assertLess(block["events"][0]["outputs"]["display"]["control_gain"], 1)
        self.assertAlmostEqual(
            block["events"][1]["outputs"]["display"]["level_mae"], 0.2
        )
        self.assertAlmostEqual(
            block["events"][3]["outputs"]["polar"]["signed_drift"], 0
        )
        self.assertFalse(block["events"][5]["airflow_verified"])
        self.assertEqual(
            block["waveforms"]["polar"]["depth_order"]["rise"]["ordered_pairs"], 1
        )
        contrast = block["signed_plateau_contrast"]["sources"]
        self.assertAlmostEqual(contrast["vernier"]["high_minus_low"], 1.4)
        self.assertEqual(contrast["polar"]["signed_gain"], 1)
        self.assertAlmostEqual(contrast["display"]["signed_gain"], 1 / 1.4)
        self.assertEqual(contrast["polar_packet_lead"]["signed_gain"], -1)
        self.assertEqual(
            contrast["polar_direct"]["unavailable_reason"], "output_coverage_incomplete"
        )
        self.assertIsNone(contrast["polar_direct"]["signed_gain"])
        self.assertEqual(contrast["polar_direct"]["states"]["high"]["eligible"], 1)
        self.assertEqual(contrast["polar_direct"]["states"]["high"]["complete"], 0)
        self.assertEqual(len(block["signed_plateau_contrast"]["holds"]), 2)

    def test_signed_contrast_weights_each_verified_bout_equally(self):
        time = np.arange(600) / 10
        reference = np.zeros(len(time))
        events = []
        for label, start, duration, level, verified in [
            ("high-3", 40.12, 4.9, 1.3, True),
            ("low-2", 28.83, 5.5, 0.1, True),
            ("high-1", 1.04, 12, 0.5, True),
            ("low-1", 15.18, 8, -0.3, True),
            ("high-2", 23.45, 4.3, 0.9, True),
            ("high-4", 49.12, 4.3, 6, False),
            ("low-3", 54.21, 3.9, -6, True),
        ]:
            reference[(time >= start) & (time <= start + duration)] = level
            reference[(time > start + 4) & (time <= start + duration)] = 9
            events.append(
                {
                    "kind": "hold",
                    "label": label,
                    "start_s": start,
                    "end_s": start + duration,
                    "airflow_verified": verified,
                }
            )
        samples = {s: stream(time, reference) for s in ("vernier", "polar", "display")}
        block = {
            "name": "mixed",
            "condition": "synthetic",
            "start_s": 0,
            "end_s": 59,
            "events": events,
        }
        result = score(samples, [block], settle=0.6, max_age=0.2, min_excursion=0.1)[
            "blocks"
        ][0]["signed_plateau_contrast"]
        ref = result["sources"]["vernier"]
        self.assertAlmostEqual(ref["high_minus_low"], 1)
        self.assertEqual(ref["states"]["high"]["annotated"], 4)
        self.assertEqual(ref["states"]["high"]["eligible"], 3)
        self.assertEqual(ref["states"]["low"]["eligible"], 2)
        self.assertEqual(ref["states"]["low"]["median_motion_range"], 0)
        self.assertAlmostEqual(result["holds"][0]["window_start_s"], 40.72)
        self.assertAlmostEqual(result["holds"][0]["window_end_s"], 44.12)
        self.assertEqual(
            [x["status"] for x in result["holds"][-2:]],
            ["airflow_unverified", "shorter_than_four_seconds"],
        )

    def test_signed_contrast_retains_failure_reasons_and_measured_reversals(self):
        time = np.arange(151) / 10
        values = np.where(time < 7, 1.0, 0.0)
        events = [
            {
                "kind": "hold",
                "label": s,
                "start_s": a,
                "end_s": a + 4,
                "airflow_verified": True,
            }
            for s, a in (("high", 1), ("low", 9))
        ]
        block = {
            "name": "box",
            "condition": "synthetic",
            "start_s": 0,
            "end_s": 15,
            "events": events,
        }

        def result(ref, polar=None, settle=0.5, exc=0.1):
            samples = {
                "vernier": ref,
                "display": stream(time, values),
                "polar": stream(time, values) if polar is None else polar,
            }
            return score(
                samples, [block], settle=settle, max_age=0.2, min_excursion=exc
            )["blocks"][0]["signed_plateau_contrast"]["sources"]

        for reference, reason in (
            (-values, "reference_separation_reversed"),
            (0.02 * values, "reference_separation_below_minimum"),
            (values * 0, "reference_separation_below_minimum"),
        ):
            outcome = result(
                stream(time, reference), exc=1e-12 if not np.any(reference) else 0.1
            )
            self.assertEqual(outcome["polar"]["unavailable_reason"], reason)
            self.assertIsNone(outcome["polar"]["signed_gain"])
            self.assertEqual(outcome["polar"]["high_minus_low"], 1)
        ref = stream(time, values)
        gap = result(ref[(time < 2) | (time > 2.7)])
        self.assertEqual(
            gap["polar"]["unavailable_reason"], "reference_coverage_incomplete"
        )
        # A blank emission and recovery between two consecutive Vernier ticks.
        between = np.vstack((ref, stream([2.02, 2.06], [np.nan, 1.0])))
        between = between[np.argsort(between[:, 0])]
        no_bridge = result(ref, between)
        self.assertEqual(
            no_bridge["polar"]["unavailable_reason"], "output_coverage_incomplete"
        )
        self.assertEqual(no_bridge["display"]["signed_gain"], 1)
        self.assertEqual(
            result(ref, settle=4)["polar"]["unavailable_reason"],
            "settling_consumes_four_seconds",
        )
        events[1].update(start_s=4, end_s=8)
        self.assertEqual(
            result(ref)["polar"]["unavailable_reason"], "overlapping_hold_windows"
        )
        events[1]["airflow_verified"] = False
        self.assertEqual(
            result(ref)["polar"]["unavailable_reason"], "missing_eligible_state"
        )

    def test_missing_output_during_hold_reduces_coverage(self):
        time = np.arange(41) / 10
        signal = np.full(len(time), 0.8)
        samples = {
            "vernier": stream(time, signal),
            "polar": stream(time[:10], signal[:10]),
            "display": np.empty((0, 3)),
        }
        blocks = [
            {
                "name": "hold",
                "condition": "test",
                "start_s": 0,
                "end_s": 4,
                "events": [
                    {
                        "kind": "hold",
                        "label": "high",
                        "start_s": 0,
                        "end_s": 4,
                        "airflow_verified": False,
                    }
                ],
            }
        ]
        event = score(samples, blocks, settle=0.5, max_age=0.2, min_excursion=0.1)[
            "blocks"
        ][0]["events"][0]
        self.assertLess(event["outputs"]["polar"]["coverage"], 0.25)
        self.assertNotIn("signed_drift", event["outputs"]["polar"])
        self.assertEqual(event["outputs"]["display"]["coverage"], 0)

    def test_four_second_hold_reports_entry_and_retention_on_the_original_clock(self):
        time = np.arange(71) / 10
        reference = np.where((time >= 1) & (time < 5), 1.2, 0)
        polar = np.where((time >= 1) & (time < 2), 0.8, reference)
        displayed = np.clip(polar, -1, 1)
        display = stream(time, displayed, displayed != polar)
        # A dropped frame and recovery both fall between Vernier observations.
        display = np.concatenate((display, stream([4.02, 4.06], [np.nan, 1], [0, 1])))
        display = display[np.argsort(display[:, 0])]
        samples = {
            "vernier": stream(time, reference),
            "polar": stream(time, polar),
            "display": display,
        }
        block = {
            "name": "box",
            "condition": "synthetic",
            "start_s": 0,
            "end_s": 7,
            "events": [
                {
                    "kind": "hold",
                    "label": "high",
                    "start_s": 1,
                    "end_s": 5,
                    "airflow_verified": True,
                }
            ],
        }
        event = score(samples, [block], settle=0.8, max_age=0.25, min_excursion=0.1)[
            "blocks"
        ][0]["events"][0]
        first = event["four_second_windows"]["first_second"]
        last = event["four_second_windows"]["last_second"]
        self.assertEqual((first["start_s"], first["end_s"]), (1, 2))
        self.assertEqual((last["start_s"], last["end_s"]), (4, 5))
        self.assertAlmostEqual(first["outputs"]["polar"]["absolute_error_p95"], 0.4)
        self.assertAlmostEqual(last["outputs"]["polar"]["absolute_error_p95"], 0)
        self.assertTrue(last["reference_complete"])
        self.assertEqual(last["reference_samples"], 10)
        self.assertEqual(last["outputs"]["display"]["coverage"], 1)
        self.assertFalse(last["outputs"]["display"]["complete"])
        self.assertIsNone(last["outputs"]["display"]["absolute_error_p95"])
        self.assertEqual(last["outputs"]["display"]["logged_clipped_frames"], 11)
