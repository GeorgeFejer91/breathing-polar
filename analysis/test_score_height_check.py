import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from export_wearer_control import export_xdf
from polar_control_display import DISPLAY_CHANNELS
from polar_packet_readout import LOWER_SITE_LEVELS, LOWER_SITE_MODE
from polar_voluntary_tracker import COMPARISON_TYPE, OUTLET_LABELS
from score_height_check import (
    ANCHOR_LABELS,
    TEST_LABELS,
    HeightLimits,
    score_files,
    score_height_check,
)
from score_height_take_pair import summary
from test_export_wearer_control import native_clock, xdf_chunk, xdf_stream
from wearer_control_markers import (
    CHANNEL,
    HEIGHT_CHECK_CONDITION,
    POSTURE_LABELS,
    POSTURE_TYPE,
    STREAM_TYPE,
    MarkerProtocol,
    draft_review,
    finalize,
    finalized_events,
)

LIMITS = HeightLimits(0.15, 0.06, 0.07, 0.10)
SOURCE = "polar_lower_120ms_lead"


def scenario(*, higher_check=0.0, shift=0.23):
    clock = np.arange(460) / 10
    labels = (*ANCHOR_LABELS, *TEST_LABELS)
    desired = (0.25, 0.70, 0.25, 0.25, 0.70, 0.25, 0.85, 0.15)
    base = np.full(len(clock), 0.4)
    events = []
    for i, (label, level) in enumerate(zip(labels, desired, strict=True)):
        start = 1 + 5 * i
        end = start + 4
        base[(clock >= start) & (clock <= end)] = level + (
            higher_check if i == 4 else 0
        )
        events.append(
            {
                "kind": "hold",
                "label": label,
                "start_s": start,
                "end_s": end,
                "start_mark_s": start,
                "end_mark_s": end,
                "airflow_verified": True,
                "airflow_coverage": {
                    "samples": 200,
                    "max_gap_s": 0.02,
                    "allowed_gap_s": 0.06,
                },
            }
        )
    polar = base + shift * (clock >= 16)
    display = np.clip(polar, -0.1, 0.9)
    pose_t = np.arange(2300) / 50
    samples = {
        "vernier": np.column_stack((clock, base, 0 * clock)),
        SOURCE: np.column_stack((clock, polar, 0 * clock)),
        "display": np.column_stack((clock, display, display != polar)),
    }
    return (
        samples,
        {
            "name": "B01",
            "condition": HEIGHT_CHECK_CONDITION,
            "start_s": 0,
            "end_s": 42,
            "events": events,
        },
        np.column_stack((pose_t, 0 * pose_t, 0 * pose_t)),
    )


class HeightCheckTests(unittest.TestCase):
    def test_paired_display_holds_distinguish_slow_entry_from_late_drift(self):
        samples, block, posture = scenario(shift=0)
        time = samples["vernier"][:, 0]
        samples[SOURCE][(time >= 31) & (time < 32), 1] -= 0.18
        samples["display"][(time >= 34) & (time < 35), 1] -= 0.18
        display = np.concatenate(
            (samples["display"], [[39.02, np.nan, 0.0], [39.06, 0.15, 0.0]])
        )
        samples["display"] = display[np.argsort(display[:, 0])]
        report = score_height_check(samples, block, posture, LIMITS)
        high = report["evaluation"]["high-test"]
        self.assertAlmostEqual(
            high["emitted"]["height_mae"], high["display"]["height_mae"]
        )
        early = report["four_second_windows"]["high-test"]["first_second"]["outputs"]
        late = report["four_second_windows"]["high-test"]["last_second"]["outputs"]
        self.assertAlmostEqual(early["emitted"]["absolute_error_p95"], 0.18)
        self.assertAlmostEqual(late["emitted"]["absolute_error_p95"], 0.0)
        self.assertAlmostEqual(early["display"]["signed_error_median"], 0.0)
        self.assertAlmostEqual(late["display"]["signed_error_median"], -0.18)
        assigned = summary(report)["holds"]
        reading = assigned["low-test"]["four_second_windows"]["last_second"]
        self.assertTrue(reading["reference_complete"])
        self.assertEqual(reading["display"]["coverage"], 1.0)
        self.assertFalse(reading["display"]["complete"])
        self.assertIsNone(reading["display"]["absolute_error_p95"])
        self.assertIsNone(reading["display"]["signed_error_median"])
        self.assertAlmostEqual(
            assigned["high-test"]["four_second_windows"]["last_second"]["display"][
                "absolute_error_p95"
            ],
            0.18,
        )
        self.assertIsNone(
            summary(report)["displayed_hold_depth_gain_by_second"]["last_second"]
        )

    def test_paired_depth_gain_detects_a_loss_of_range_at_the_end_of_a_hold(self):
        samples, block, posture = scenario(shift=0)
        time = samples["vernier"][:, 0]
        samples["display"][(time >= 34) & (time < 35), 1] -= 0.18
        samples["display"][(time >= 39) & (time < 40), 1] += 0.10
        report = score_height_check(samples, block, posture, LIMITS)
        gains = summary(report)["displayed_hold_depth_gain_by_second"]
        self.assertAlmostEqual(gains["first_second"], 1.0)
        self.assertAlmostEqual(gains["last_second"], 0.60)

    def test_account_for_the_display_and_score_the_frozen_offset_on_later_holds(self):
        samples, block, posture = scenario()
        result = score_height_check(samples, block, posture, LIMITS)
        self.assertEqual(result["reference_status"], "matched_calibration_levels")
        self.assertEqual(result["offset_ready_at_s"], 30.0)
        self.assertAlmostEqual(result["proposals"]["whole_cycle"]["offset"], -0.23)
        self.assertTrue(result["proposals"]["agreeing_cycle"]["applied"])
        later = result["evaluation"]["high-test"]
        self.assertAlmostEqual(later["emitted"]["height_mae"], 0.23)
        self.assertEqual(later["display"]["clipped_frames"], 40)
        self.assertAlmostEqual(later["whole_cycle"]["height_mae"], 0.0)
        self.assertTrue(later["whole_cycle"]["steady_and_close"])
        self.assertAlmostEqual(result["depth_gain"]["whole_cycle"], 1.0)
        json.dumps(result, allow_nan=False)

    def test_the_guard_rejects_an_extra_deep_calibration_breath(self):
        samples, block, posture = scenario(higher_check=0.18, shift=0)
        result = score_height_check(samples, block, posture, LIMITS)
        self.assertEqual(result["reference_status"], "changed_calibration_levels")
        self.assertFalse(result["proposals"]["agreeing_cycle"]["applied"])
        self.assertAlmostEqual(result["proposals"]["whole_cycle"]["offset"], -0.09)
        self.assertAlmostEqual(
            result["evaluation"]["high-test"]["whole_cycle"]["height_mae"], 0.09
        )

    def test_blind_review_cannot_choose_the_polar_capture_window(self):
        samples, block, posture = scenario()
        block["events"][0]["end_s"] = 4.5
        result = score_height_check(samples, block, posture, LIMITS)
        self.assertEqual(result["reference_status"], "hold_review_incomplete")
        self.assertAlmostEqual(result["proposals"]["whole_cycle"]["offset"], -0.23)
        self.assertEqual(result["marks"][ANCHOR_LABELS[0]]["capture_s"], [4.0, 5.0])

    def test_finalizing_a_review_preserves_the_original_height_mark_times(self):
        opportunity = {
            "kind": "hold",
            "label": ANCHOR_LABELS[0],
            "start_mark_s": 1.0,
            "end_mark_s": 6.0,
            "review": {
                "status": "accepted",
                "start_s": 1.5,
                "end_s": 5.5,
                "airflow_verified": True,
            },
        }
        result = finalized_events(
            {
                "schema": "wearer-control-review-v1",
                "airflow": True,
                "review_blocks": [
                    {
                        "name": "B01",
                        "condition": HEIGHT_CHECK_CONDITION,
                        "start_s": 0,
                        "end_s": 8,
                        "score_cycles": False,
                        "opportunities": [opportunity],
                    }
                ],
            },
            np.arange(401) / 50,
            max_airflow_gap_s=0.06,
        )
        event = result["blocks"][0]["events"][0]
        self.assertEqual((event["start_mark_s"], event["end_mark_s"]), (1.0, 6.0))
        self.assertEqual(event["end_s"], 5.5)

    def test_scoring_checks_original_marks_in_the_same_xdf(self):
        samples, block, _ = scenario()
        prefix = np.arange(100) / 10
        prefix_levels = np.interp(prefix, [0, 2, 3, 4, 5, 6], [0, 0, 0.5, 0.5, 1, 1])
        time = np.r_[prefix, 10 + samples["vernier"][:, 0]]
        levels = np.r_[prefix_levels, samples["vernier"][:, 1]]
        emitted = np.r_[prefix_levels, samples[SOURCE][:, 1]]
        force = 25 + np.where(levels < 0.5, -10, -20) * (levels - 0.5)
        shown = np.clip(emitted, -0.1, 1.06)
        angles = np.arange(2800) / 50
        markers = MarkerProtocol()
        schedule = [(10, f"block {HEIGHT_CHECK_CONDITION} {block['name']}")]
        for event in block["events"]:
            schedule.extend(
                (
                    (10.05 + event["start_mark_s"], f"hold {event['label']}"),
                    (10.05 + event["end_mark_s"], "end"),
                )
            )
        schedule.extend(
            (
                (50.3, "cue free-start"),
                (51.8, "cue free-end"),
                (52, "end"),
                (54, "complete"),
            )
        )
        marker_rows = [
            [json.dumps(markers.accept(t, command))] for t, command in schedule
        ]
        with TemporaryDirectory() as folder:
            root = Path(folder)
            xdf = root / "session.xdf"
            xdf.write_bytes(
                b"XDF:"
                + xdf_chunk(1, b"<info><version>1.0</version></info>")
                + xdf_stream(
                    1, "Respiration", "force", ("Force",), time, force[:, None]
                )
                + xdf_stream(
                    2,
                    "PolarControl",
                    "polar",
                    OUTLET_LABELS,
                    time,
                    np.column_stack(
                        (emitted, 0 * time, 0 * time, native_clock(time, 2))
                    ),
                )
                + xdf_stream(
                    3,
                    "PolarDisplay",
                    "display",
                    DISPLAY_CHANNELS,
                    time + 0.02,
                    np.column_stack((shown, shown != emitted, native_clock(time, 3))),
                )
                + xdf_stream(
                    4,
                    STREAM_TYPE,
                    "markers",
                    (CHANNEL,),
                    [stamp for stamp, _ in schedule],
                    marker_rows,
                    strings=True,
                )
                + xdf_stream(
                    5, "Airflow", "flow", ("L/s",), angles, np.zeros((len(angles), 1))
                )
                + xdf_stream(
                    6,
                    POSTURE_TYPE,
                    "pose",
                    POSTURE_LABELS,
                    angles,
                    np.zeros((len(angles), 2)),
                )
                + xdf_stream(
                    7,
                    COMPARISON_TYPE,
                    "compare",
                    LOWER_SITE_LEVELS,
                    time,
                    np.repeat(emitted[:, None], len(LOWER_SITE_LEVELS), axis=1),
                )
            )
            setup = root / "polar.setup.json"
            setup.write_text(
                json.dumps(
                    {
                        "comparison_source_id": "compare",
                        f"{LOWER_SITE_MODE}_check": {
                            "feedback_mapping": SOURCE,
                            "comparison_channels": LOWER_SITE_LEVELS,
                        },
                        "windows_lsl_s": {
                            name: [native_clock(s, 2), native_clock(s + 1, 2)]
                            for name, s in (("low", 1), ("middle", 3), ("high", 5))
                        },
                    }
                )
            )
            settings = root / "display.display.json"
            settings.write_text(
                json.dumps(
                    {
                        "polar_source_id": "polar",
                        "display_range": [-0.1, 1.06],
                        "max_polar_age_s": 0.15,
                    }
                )
            )
            samples_csv = root / "samples.csv"
            audit = export_xdf(xdf, setup, settings, samples_csv, 0.005)
            review = root / "review"
            draft_review(
                xdf, "markers", review, 0.005, "flow", "L/s", posture_id="pose"
            )
            draft_path = review / "review.json"
            draft = json.loads(draft_path.read_bytes())
            for reviewed in draft["review_blocks"][0]["opportunities"]:
                reviewed["review"] = {
                    "status": "accepted",
                    "start_s": reviewed["start_mark_s"],
                    "end_s": reviewed["end_mark_s"],
                    "airflow_verified": True,
                }
            draft_path.write_text(json.dumps(draft))
            reviewed_path = root / "reviewed.json"
            finalize(review, reviewed_path, max_airflow_gap_s=0.06)
            annotations = json.loads(reviewed_path.read_bytes())
            args = (
                xdf,
                samples_csv,
                annotations,
                audit,
                review / "reference.csv",
                LIMITS,
            )
            report = score_files(*args, marker_id="markers", tolerance=0.005)[
                "height_checks"
            ][0]
            self.assertEqual(report["reference_status"], "matched_calibration_levels")
            self.assertAlmostEqual(report["proposals"]["whole_cycle"]["offset"], -0.23)
            self.assertAlmostEqual(
                report["evaluation"]["high-test"]["whole_cycle"]["height_mae"], 0.0
            )
            self.assertGreater(
                report["evaluation"]["high-test"]["display"]["clipped_frames"], 0
            )
            free = report["free_tracking"]
            self.assertEqual(free["status"], "scored")
            self.assertAlmostEqual(free["interval_s"][0], 50.3)
            self.assertAlmostEqual(free["interval_s"][1], 51.8)
            self.assertAlmostEqual(free["recorded_offset"], 0.0)
            annotations["blocks"][0]["events"][0]["end_mark_s"] += 0.1
            with self.assertRaisesRegex(
                ValueError, "mark times differ from the operator XDF"
            ):
                score_files(*args, marker_id="markers", tolerance=0.005)


if __name__ == "__main__":
    unittest.main()
