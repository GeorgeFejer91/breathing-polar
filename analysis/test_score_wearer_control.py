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
