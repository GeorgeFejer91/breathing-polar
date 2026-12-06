import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import test_export_wearer_control as xdf_fixture
from compare_upright_wearer_takes import compare_takes
from export_wearer_control import export_xdf
from polar_voluntary_tracker import (
    COMPARISON_MODES,
    ORDER_BALANCED_LEVELS,
    ORDER_BALANCED_MODE,
    UPRIGHT_COMPARISON_LEVELS,
    UPRIGHT_COMPARISON_MODE,
)
from wearer_control_identity import sha256_file
from wearer_control_markers import CHANNEL, STREAM_TYPE, draft_review, finalize

FIRST, REPEATED = UPRIGHT_COMPARISON_LEVELS[-2:]


class CompareUprightTakesTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        # The repeated calibration ran first. Its belt markers define the shared scale.
        self.earlier = self.take("earlier", REPEATED, (30, 25, 15), "a")
        self.later = self.take("later", FIRST, (31, 27, 19), "b")

    def take(
        self,
        name,
        mapping,
        anchors,
        fingerprint,
        *,
        mode=UPRIGHT_COMPARISON_MODE,
        endpoint_selection="first",
    ):
        root = self.root / name
        root.mkdir()
        samples, review, audit = (
            root / file for file in ("samples.csv", "events.json", "export.json")
        )
        time = np.arange(0, 40, 0.1)
        height = np.interp(
            time,
            (0, 6, 8, 12.5, 16, 20.5, 22, 24, 27, 30, 34, 39),
            (0.5, 0.5, 1.2, 1.2, -0.2, -0.2, 0.5, 1.0, 0, 0.9, 0.1, 0.6),
        )
        force = 25 + np.where(height < 0.5, -10.0, -20.0) * (height - 0.5)
        low, middle, high = anchors
        reference = 0.5 + 0.5 * (force - middle) / np.where(
            force > middle, middle - low, high - middle
        )
        labels = COMPARISON_MODES[mode]
        baseline, candidate = labels[-2:]
        displayed = height + (0.25 if mapping == baseline else 0)
        comparison = {"feedback_mapping": mapping}
        if mode == ORDER_BALANCED_MODE:
            comparison["endpoint_selection"] = endpoint_selection
        outputs = {
            "vernier": reference,
            "polar": displayed,
            "display": displayed,
            **{name: height for name in labels[:-2]},
            baseline: height + 0.25,
            candidate: height
            if endpoint_selection != "unqualified"
            else [""] * len(height),
        }
        with samples.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(("time_s", "source", "level", "clipped"))
            for source, levels in outputs.items():
                for stamp, value in zip(time, levels, strict=True):
                    writer.writerow(
                        (stamp, source, value, "0" if source == "display" else "")
                    )
        review.write_text(
            json.dumps(
                {
                    "recording": {
                        "xdf_sha256": fingerprint * 64,
                        "reference_sha256": "c" * 64,
                    },
                    "blocks": [
                        {
                            "name": "upright breathing",
                            "condition": "free",
                            "start_s": 6,
                            "end_s": 39,
                            "score_cycles": True,
                            "events": [
                                {
                                    "kind": "hold",
                                    "label": "high",
                                    "start_s": 8,
                                    "end_s": 12,
                                    "airflow_verified": True,
                                },
                                {
                                    "kind": "hold",
                                    "label": "low",
                                    "start_s": 16,
                                    "end_s": 20,
                                    "airflow_verified": True,
                                },
                            ],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        audit.write_text(
            json.dumps(
                {
                    "recording": {
                        "xdf_sha256": fingerprint * 64,
                        "samples_sha256": sha256_file(samples),
                    },
                    "linked_display_frames": len(time),
                    "display_mapping": "clip",
                    "display_range": [-1, 2],
                    "linear_range": [-1, 2],
                    "setup_windows_s": {"high": [3.0, 4.0]},
                    "vernier_reference_marker_id": "independent-reference",
                    "vernier_force_anchors": dict(
                        zip(("low", "middle", "high"), anchors, strict=True)
                    ),
                    f"{mode}_comparison": comparison,
                }
            ),
            encoding="utf-8",
        )
        return samples, review, audit

    def compare(self):
        return compare_takes(
            self.earlier, self.later, settle=0.25, max_age=0.2, min_excursion=0.1
        )

    def test_compare_on_earliest_belt_scale_and_preserve_both_holds(self):
        report = self.compare()
        self.assertEqual(report["display_order"], [REPEATED, FIRST])
        self.assertEqual(
            report["reference"]["force_anchors"], {"low": 30, "middle": 25, "high": 15}
        )
        take = report["takes"][FIRST]["blocks"][0]
        self.assertAlmostEqual(take["waveforms"]["display"]["level_rmse"], 0.25)
        holds = take["signed_plateau_contrast"]["sources"]
        self.assertAlmostEqual(holds["vernier"]["states"]["high"]["median_level"], 1.2)
        self.assertAlmostEqual(holds["vernier"]["states"]["low"]["median_level"], -0.2)
        paired = report["paired_blocks"][0]["repeated_minus_first"]["display"]
        self.assertAlmostEqual(paired["level_rmse"], -0.25)
        self.assertAlmostEqual(paired["high_hold_mae"], -0.25)
        self.assertAlmostEqual(paired["low_hold_mae"], -0.25)
        self.assertIsNotNone(paired["phase_locking"])

    def test_compare_reverse_order_assignments_on_the_first_recordings_scale(self):
        middle, endpoint = ORDER_BALANCED_LEVELS
        earlier = self.take(
            "endpoint", endpoint, (30, 25, 15), "d", mode=ORDER_BALANCED_MODE
        )
        later = self.take(
            "middle",
            middle,
            (31, 27, 19),
            "e",
            mode=ORDER_BALANCED_MODE,
            endpoint_selection="unqualified",
        )
        result = compare_takes(
            earlier, later, settle=0.25, max_age=0.2, min_excursion=0.1
        )
        self.assertEqual(result["display_order"], [endpoint, middle])
        self.assertEqual(result["reference"]["xdf_sha256"], "d" * 64)
        paired = result["paired_blocks"][0]
        for field in ("high_hold_mae", "low_hold_mae", "level_rmse"):
            self.assertAlmostEqual(
                paired["endpoint_minus_middle"]["display"][field], -0.25
            )
        self.assertAlmostEqual(
            paired["vernier_hold_levels"][middle]["states"]["high"]["median_level"], 1.2
        )
        self.assertAlmostEqual(
            paired["vernier_hold_levels"][middle]["states"]["low"]["median_level"], -0.2
        )
        self.assertEqual(result["takes"][middle]["endpoint_selection"], "unqualified")
        path = later[2]
        audit = json.loads(path.read_bytes())
        audit[f"{ORDER_BALANCED_MODE}_comparison"]["repeated_mark_weighting"] = (
            "equal_captures"
        )
        path.write_text(json.dumps(audit), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "same repeated-mark weighting"):
            compare_takes(earlier, later, settle=0.25, max_age=0.2, min_excursion=0.1)

    def test_different_comparison_modes_and_unqualified_endpoint_assignments_are_rejected(
        self,
    ):
        middle, endpoint = ORDER_BALANCED_LEVELS
        single = self.take(
            "middle", middle, (30, 25, 15), "d", mode=ORDER_BALANCED_MODE
        )
        with self.assertRaisesRegex(ValueError, "same upright comparison mode"):
            compare_takes(
                self.earlier, single, settle=0.25, max_age=0.2, min_excursion=0.1
            )
        unqualified = self.take(
            "endpoint",
            endpoint,
            (30, 25, 15),
            "e",
            mode=ORDER_BALANCED_MODE,
            endpoint_selection="unqualified",
        )
        with self.assertRaisesRegex(ValueError, "needs a qualified endpoint"):
            compare_takes(
                single, unqualified, settle=0.25, max_age=0.2, min_excursion=0.1
            )

    def test_reject_same_recording_wrong_display_and_changed_samples(self):
        path = self.later[2]
        original = json.loads(path.read_bytes())
        audit = json.loads(path.read_bytes())
        audit["recording"]["xdf_sha256"] = "a" * 64
        path.write_text(json.dumps(audit), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "different XDF"):
            self.compare()
        with self.assertRaisesRegex(ValueError, "distinct recordings"):
            compare_takes(
                self.earlier, self.earlier, settle=0.25, max_age=0.2, min_excursion=0.1
            )
        original["linear_range"] = [-1, 3]
        path.write_text(json.dumps(original), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "same display scale"):
            self.compare()
        with self.later[0].open("a", encoding="utf-8") as file:
            file.write("\n")
        with self.assertRaisesRegex(ValueError, "CSV differs"):
            self.compare()

    def test_command_line_uses_verified_inputs(self):
        command = [
            sys.executable,
            str(Path(__file__).with_name("compare_upright_wearer_takes.py")),
            "--earlier",
            *map(str, self.earlier),
            "--later",
            *map(str, self.later),
            "--settle-s",
            "0.25",
            "--max-age-s",
            "0.2",
            "--min-excursion",
            "0.1",
        ]
        completed = subprocess.run(command, check=True, capture_output=True, text=True)
        report = json.loads(completed.stdout)
        self.assertEqual(report["takes"][FIRST]["recording"]["xdf_sha256"], "b" * 64)

    def xdf_display_comparison(self, mode, *, compressed_margin=None):
        takes = []
        commands = (
            "block reference vernier-scale",
            "hold low",
            "end",
            "hold middle",
            "end",
            "hold high",
            "end",
            "end",
            "complete",
        )
        reference = [
            [json.dumps({"sequence": i, "command": command})]
            for i, command in enumerate(commands, 1)
        ]
        for mapping in COMPARISON_MODES[mode][-2:]:
            fixture = xdf_fixture.WearerExportTest()
            fixture.setUp()
            self.addCleanup(fixture.doCleanups)
            fixture.make_recording(
                feedback=mapping, mode=mode, compressed_margin=compressed_margin
            )
            if compressed_margin is not None:
                display = json.loads(fixture.display.read_bytes())
                display.update(
                    display_range=[-1 - compressed_margin, 2 + compressed_margin],
                    linear_range=[-1, 2],
                    display_mapping="compressed",
                    outer_margin_spans=compressed_margin,
                    raw_ruler_spans=6,
                )
                fixture.display.write_text(json.dumps(display), encoding="utf-8")
            fixture.add_review_streams()
            with fixture.xdf.open("ab") as file:
                file.write(
                    xdf_fixture.xdf_stream(
                        7,
                        STREAM_TYPE,
                        "reference",
                        (CHANNEL,),
                        [0.5, 1, 2, 3, 4, 5, 6, 6.1, 6.2],
                        reference,
                        strings=True,
                    )
                )
            audit = export_xdf(
                fixture.xdf,
                fixture.setup,
                fixture.display,
                fixture.samples,
                0.005,
                reference_marker_id="reference",
            )
            audit_path = fixture.xdf.with_name("export.json")
            audit_path.write_text(json.dumps(audit), encoding="utf-8")
            review_dir = fixture.xdf.with_name("review")
            draft_review(
                fixture.xdf,
                "session-markers",
                review_dir,
                0.005,
                "session-airflow",
                "L/s",
            )
            draft_path = review_dir / "review.json"
            draft = json.loads(draft_path.read_bytes())
            hold, release = draft["review_blocks"][0]["opportunities"]
            hold["review"] = {
                "status": "accepted",
                "start_s": 8,
                "end_s": 12,
                "airflow_verified": True,
            }
            release["review"] = {"status": "rejected"}
            draft_path.write_text(json.dumps(draft), encoding="utf-8")
            events_path = fixture.xdf.with_name("events.json")
            finalize(review_dir, events_path, max_airflow_gap_s=0.11)
            takes.append((fixture.samples, events_path, audit_path))

        return compare_takes(*takes, settle=0.25, max_age=0.2, min_excursion=0.1)

    def test_scored_export_distinguishes_tracker_gain_from_a_clipped_display(self):
        report = self.xdf_display_comparison(UPRIGHT_COMPARISON_MODE)
        change = report["paired_blocks"][0]["repeated_minus_first"]
        self.assertAlmostEqual(change["polar"]["high_hold_mae"], -0.20)
        self.assertAlmostEqual(change["display"]["high_hold_mae"], 0)
        self.assertIsNone(change["display"]["low_hold_mae"])
        self.assertGreater(
            report["takes"][REPEATED]["blocks"][0]["waveforms"]["display"][
                "logged_clipped_frames"
            ],
            0,
        )

    def test_reverse_order_pair_verifies_both_xdf_assignments_and_keeps_screen_error(
        self,
    ):
        report = self.xdf_display_comparison(ORDER_BALANCED_MODE)
        self.assertEqual(report["display_order"], list(ORDER_BALANCED_LEVELS))
        paired = report["paired_blocks"][0]["endpoint_minus_middle"]
        self.assertAlmostEqual(paired["polar"]["high_hold_mae"], -0.20)
        self.assertAlmostEqual(paired["display"]["high_hold_mae"], 0)
        self.assertEqual(
            report["takes"][ORDER_BALANCED_LEVELS[1]]["endpoint_selection"], "first"
        )

    def test_reverse_order_pair_shows_the_hold_improvement_with_display_headroom(self):
        report = self.xdf_display_comparison(ORDER_BALANCED_MODE, compressed_margin=1.5)
        self.assertEqual(report["display_scale"]["display_mapping"], "compressed")
        paired = report["paired_blocks"][0]["endpoint_minus_middle"]
        self.assertAlmostEqual(paired["polar"]["high_hold_mae"], -0.20)
        self.assertAlmostEqual(paired["display"]["high_hold_mae"], -0.0922600619)
