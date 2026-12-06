import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from export_wearer_control import export_xdf
from polar_control_display import DISPLAY_CHANNELS
from polar_rest_adjustment import REST_GAIN_EPOCH
from polar_voluntary_tracker import ORDER_BALANCED_LEVELS, OUTLET_LABELS
from score_matched_posture import (
    MatchLimits,
    matched_reports,
    score_files,
    score_posture_return,
)
from score_wearer_control import SOURCES, load_samples, score
from test_export_wearer_control import native_clock, xdf_chunk, xdf_stream
from wearer_control_markers import (
    CHANNEL,
    POSTURE_LABELS,
    POSTURE_TYPE,
    STREAM_TYPE,
    MarkerProtocol,
    draft_review,
    finalize,
)

LIMITS = MatchLimits(0.15, 0.06, 0.5, 2.0, 0.10)
RETURN_HOLDS = (
    ("high-before", 2, 6),
    ("low-before", 7, 11),
    ("low-after", 21, 25),
    ("high-after", 26, 30),
)


def scenarios():
    t = np.arange(281) / 10
    depth = np.interp(
        t,
        [0, 2, 3, 4, 5, 6, 8, 9, 10, 12, 14, 15, 16, 18, 20, 21, 22, 28],
        [
            0,
            0,
            0.5,
            0.5,
            1,
            1,
            0.35,
            0.35,
            0.60,
            0.60,
            0.35,
            0.35,
            0.36,
            0.36,
            0.35,
            0.35,
            0.60,
            0.60,
        ],
    )
    p = depth + np.interp(t, [0, 15, 16, 18, 20, 28], [0, 0, 0.12, 0.12, 0, 0])
    pose_t = np.arange(1401) / 50
    angle = np.interp(pose_t, [0, 15, 16, 18, 20, 21, 22, 28], [0, 0, 4, 4, 0, 0, 4, 4])
    pose = np.column_stack((pose_t, angle, 0 * pose_t))
    return t, depth, p, pose


def return_scenario():
    time = np.arange(351) / 10
    reference = np.interp(
        time, [0, 2, 6, 7, 25, 26, 30, 35], [0.5, 0.8, 0.8, 0.24, 0.24, 0.8, 0.8, 0.5]
    )
    estimate = reference + 0.18 * (time >= 20)
    pose_time = np.arange(1751) / 50
    angle = np.interp(pose_time, [0, 12, 13, 16, 18, 35], [0, 0, 4, 4, 0, 0])
    posture = np.column_stack((pose_time, angle, 0 * pose_time))
    return time, reference, estimate, posture


class MatchedPostureTest(unittest.TestCase):
    def test_return_preserves_a_large_steady_but_wrong_height_error(self):
        t, ref, polar, posture = return_scenario()
        samples = {
            "vernier": np.column_stack((t, ref, 0 * t)),
            "polar": np.column_stack((t, polar, 0 * t)),
            "display": np.column_stack((t, np.minimum(polar, 0.9), polar > 0.9)),
            ORDER_BALANCED_LEVELS[0]: np.column_stack((t, polar, 0 * t)),
            ORDER_BALANCED_LEVELS[1]: np.column_stack((t, ref, 0 * t)),
        }
        block = {
            "name": "R1",
            "condition": "posture-return",
            "start_s": 1,
            "end_s": 31,
            "events": [
                {
                    "kind": "hold",
                    "label": label,
                    "start_s": start,
                    "end_s": end,
                    "airflow_verified": True,
                }
                for label, start, end in RETURN_HOLDS
            ],
        }
        result = score_posture_return(samples, block, posture, LIMITS)
        self.assertEqual(result["reference_status"], "confirmed")
        self.assertAlmostEqual(result["reposition_peak_deg"], 4.0)
        high = result["holds"]["high-after"]["outputs"]
        self.assertAlmostEqual(high["polar"]["motion_range"], 0.0)
        self.assertAlmostEqual(high["polar"]["height_mae"], 0.18)
        self.assertFalse(high["polar"]["steady_and_close"])
        self.assertEqual(high["display"]["clipped_frames"], 40)
        self.assertAlmostEqual(result["outputs"]["polar"]["high_return_error"], 0.18)
        self.assertAlmostEqual(result["outputs"]["polar"]["depth_gain_after"], 1.0)
        self.assertAlmostEqual(result["outputs"]["display"]["depth_gain_after"], 6 / 7)
        self.assertAlmostEqual(
            result["outputs"][ORDER_BALANCED_LEVELS[0]]["low_return_error"], 0.18
        )
        self.assertAlmostEqual(
            result["outputs"][ORDER_BALANCED_LEVELS[1]]["low_return_error"], 0.0
        )
        ending = posture.copy()
        ending[ending[:, 0] == 30, 1] = 4
        self.assertEqual(
            score_posture_return(samples, block, ending, LIMITS)["reference_status"],
            "confirmed",
        )

        outage = samples["display"].copy()
        outage = np.insert(
            outage, np.searchsorted(t, 22.05), [22.05, np.nan, 0], axis=0
        )
        result = score_posture_return(
            samples | {"display": outage}, block, posture, LIMITS
        )
        self.assertEqual(result["reference_status"], "confirmed")
        self.assertIsNone(result["outputs"]["display"]["depth_gain_after"])
        self.assertAlmostEqual(result["outputs"]["polar"]["depth_gain_after"], 1.0)

        unavailable = [
            (
                samples,
                posture
                + np.column_stack(
                    (0 * posture[:, 0], 0 * posture[:, 0], 0.8 * (posture[:, 0] >= 21))
                ),
                "posture_not_restored",
            ),
            (samples, posture * [1, 0, 1], "reposition_unconfirmed"),
            (
                samples
                | {
                    "vernier": samples["vernier"]
                    + np.column_stack((0 * t, 0.08 * (t >= 21), 0 * t))
                },
                posture,
                "vernier_levels_differ",
            ),
            (
                samples | {REST_GAIN_EPOCH: np.array([[0, 1, 0], [15, 2, 0]])},
                posture,
                "calibration_changed",
            ),
        ]
        for data, angles, status in unavailable:
            with self.subTest(status=status):
                result = score_posture_return(data, block, angles, LIMITS)
                self.assertEqual(result["reference_status"], status)
                self.assertEqual(result["outputs"], {})

        shorter = {**block["events"][0], "end_s": block["events"][0]["end_s"] - 0.1}
        result = score_posture_return(
            samples,
            block | {"events": [shorter, *block["events"][1:]]},
            posture,
            LIMITS,
        )
        self.assertEqual(result["reference_status"], "holds_incomplete")
        self.assertEqual(
            result["holds"]["high-before"]["status"], "shorter_than_four_seconds"
        )
        result = score_posture_return(
            samples,
            block
            | {
                "events": block["events"][1:],
                "rejected_opportunities": [{"kind": "hold", "label": "high-before"}],
            },
            posture,
            LIMITS,
        )
        self.assertEqual(result["holds"]["high-before"]["status"], "review_rejected")
        omit = (posture[:, 0] >= 26) & (posture[:, 0] < 30)
        result = score_posture_return(
            samples, block, posture[~omit], replace(LIMITS, max_posture_gap_s=5.0)
        )
        self.assertEqual(result["reference_status"], "posture_coverage_missing")

    def test_operator_pairs_one_blind_review_opportunity_per_block(self):
        recorder = MarkerProtocol()
        recorder.accept(8, "match-start quiet1 depth")
        with self.assertRaises(ValueError):
            recorder.accept(9, "transition another")
        recorder.accept(12, "end")
        recorder.accept(14, "match-start quiet1 posture")
        recorder.accept(18, "end")
        recorder.accept(21, "complete")
        depth, lean = recorder.finished()
        self.assertEqual(
            depth["matched_posture"], {"pair_id": "quiet1", "role": "depth"}
        )
        self.assertEqual(lean["matched_posture"]["role"], "posture")
        self.assertEqual(depth["opportunities"][0]["end_mark_s"], 12)

    def test_measured_support_rejects_transient_posture_and_between_tick_blank(self):
        t, ref, p, pose = scenarios()
        sources = {
            key: np.column_stack((t, levels, 0 * t))
            for key, levels in zip(SOURCES, (ref, p, p), strict=True)
        }
        blocks = [
            {
                "name": role,
                "start_s": start,
                "end_s": end,
                "matched_posture": {"pair_id": "x", "role": role},
                "events": [
                    {
                        "kind": "posture_match",
                        "start_s": start,
                        "end_s": end,
                        "airflow_verified": True,
                    }
                ],
            }
            for role, start, end in (("depth", 8, 12), ("posture", 14, 18))
        ]
        pose[pose[:, 0] == 10.1, 1] = 3.0  # A hidden transient can return to neutral.
        insert = np.searchsorted(t, 16.05)
        sources["display"] = np.insert(
            sources["display"], insert, [16.05, np.nan, 0], axis=0
        )
        report = matched_reports(sources, blocks, pose, LIMITS)
        rows = report[0]["attempts"]
        self.assertEqual(rows["depth"]["reference_status"], "mixed_or_unachieved")
        self.assertEqual(rows["posture"]["reference_status"], "confirmed")
        self.assertFalse(rows["posture"]["outputs"]["display"]["continuous"])
        self.assertIsNone(rows["posture"]["outputs"]["display"]["settled_false_step"])
        missed = matched_reports(sources, blocks, pose[pose[:, 0] < 16], LIMITS)
        self.assertEqual(
            missed[0]["attempts"]["posture"]["reference_status"],
            "posture_coverage_missing",
        )
        clean_pose = scenarios()[3]
        sources["display"][insert, 1] = 0.95
        sources[REST_GAIN_EPOCH] = np.array([[7, 1, 0], [12.5, 0, 0], [13, 2, 0]])
        changed = matched_reports(sources, blocks, clean_pose, LIMITS)[0]
        self.assertEqual(changed["status"], "calibration_changed")
        self.assertFalse(changed["continuous_in_both"]["display"])
        output = changed["attempts"]["posture"]["outputs"]["display"]
        self.assertGreater(output["peak_false_movement"], 0.50)
        self.assertAlmostEqual(output["settled_false_step"], 0.12)

    def test_mixed_comparison_requires_matching_inputs_and_continuous_output(self):
        t, ref, p, pose = scenarios()
        sources = {
            key: np.column_stack((t, levels, 0 * t))
            for key, levels in zip(SOURCES, (ref, p, p), strict=True)
        }
        recorder = MarkerProtocol()
        for role, start in (("depth", 8), ("posture", 14), ("mixed", 20)):
            recorder.accept(start, f"match-start q {role}")
            recorder.accept(start + 4, "end")
        recorder.accept(26, "complete")
        blocks = recorder.finished()
        for block in blocks:
            block["events"] = [
                {
                    "kind": "posture_match",
                    "start_s": block["start_s"],
                    "end_s": block["end_s"],
                    "airflow_verified": True,
                }
            ]

        mixed = pose[:, 0] >= 20
        opposite = pose.copy()
        opposite[mixed, 1:] *= -1
        shifted = pose.copy()
        shifted[mixed, 2] += 1
        larger_breath = sources["vernier"].copy()
        larger_breath[t >= 20, 1] += 0.4 * (ref[t >= 20] - 0.35)
        different_height = sources["vernier"].copy()
        different_height[t >= 20, 1] += 0.08
        for angles, replacement, failure in (
            (opposite, {}, "posture_step"),
            (shifted, {}, "initial_posture"),
            (pose, {"vernier": larger_breath}, "vernier_step"),
            (pose, {"vernier": different_height}, "initial_vernier"),
        ):
            with self.subTest(failure=failure):
                report = matched_reports(sources | replacement, blocks, angles, LIMITS)[
                    0
                ]
                self.assertEqual(report["status"], "reference_confirmed")
                comparison = report["mixed_comparison"]
                self.assertEqual(comparison["status"], "reference_mismatch")
                self.assertIn(failure, comparison["reference_mismatches"])
                self.assertFalse(comparison["outputs"])

        revisions = np.array([[0, 1, 0], [19, 2, 0]])
        report = matched_reports(
            sources | {REST_GAIN_EPOCH: revisions}, blocks, pose, LIMITS
        )[0]
        self.assertEqual(report["mixed_comparison"]["status"], "calibration_changed")

        display = sources["display"].copy()
        display[t == 22.1, 1] = np.nan
        report = matched_reports(sources | {"display": display}, blocks, pose, LIMITS)[
            0
        ]
        self.assertTrue(report["continuous_in_both"]["display"])
        self.assertEqual(report["mixed_comparison"]["status"], "reference_confirmed")
        self.assertNotIn("display", report["mixed_comparison"]["outputs"])

    def test_blinded_xdf_export_and_scoring_separate_the_three_effects(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            t, ref, polar, posture = scenarios()
            return_t, return_ref, return_polar, return_pose = return_scenario()
            t = np.r_[t, 30 + return_t]
            ref, polar = np.r_[ref, return_ref], np.r_[polar, return_polar]
            return_pose[:, 0] += 30
            posture = np.vstack((posture, return_pose))
            force = 25 + np.where(ref < 0.5, -10, -20) * (ref - 0.5)
            emitted = t + 0.025
            markers = MarkerProtocol()
            schedule = [
                (8, "match-start q depth"),
                (12, "end"),
                (14, "match-start q posture"),
                (18, "end"),
                (20, "match-start q mixed"),
                (24, "end"),
                (31, "block posture-return R1"),
            ]
            for label, start, end in RETURN_HOLDS:
                schedule.extend(((30 + start, f"hold {label}"), (30 + end, "end")))
            schedule.extend(((61, "end"), (63, "complete")))
            payload = [
                [json.dumps(markers.accept(stamp, command))]
                for stamp, command in schedule
            ]
            xdf = root / "session.xdf"
            xdf.write_bytes(
                b"XDF:"
                + xdf_chunk(1, b"<info><version>1.0</version></info>")
                + xdf_stream(1, "Respiration", "force", ("Force",), t, force[:, None])
                + xdf_stream(
                    2,
                    "PolarControl",
                    "study-polar",
                    OUTLET_LABELS,
                    emitted,
                    np.column_stack(
                        (
                            polar,
                            np.full((len(t), 2), np.nan),
                            native_clock(emitted - 0.01, 2),
                        )
                    ),
                )
                + xdf_stream(
                    3,
                    "PolarDisplay",
                    "study-display",
                    DISPLAY_CHANNELS,
                    emitted + 0.017,
                    np.column_stack((polar, 0 * t, native_clock(emitted, 3))),
                )
                + xdf_stream(
                    4,
                    STREAM_TYPE,
                    "markers",
                    (CHANNEL,),
                    [stamp for stamp, _ in schedule],
                    payload,
                    strings=True,
                )
                + xdf_stream(
                    5,
                    "Airflow",
                    "flow",
                    ("L/s",),
                    posture[:, 0],
                    (
                        0.32
                        * (
                            (posture[:, 0] < 28)
                            & (posture[:, 0] % 12 > 9)
                            & (posture[:, 0] % 12 < 10)
                        )
                    )[:, None],
                )
                + xdf_stream(
                    6,
                    POSTURE_TYPE,
                    "orientation",
                    POSTURE_LABELS,
                    posture[:, 0],
                    posture[:, 1:],
                )
            )
            setup = root / "study-polar.setup.json"
            setup.write_text(
                json.dumps(
                    {
                        "windows_lsl_s": {
                            name: [native_clock(s, 2), native_clock(s + 1, 2)]
                            for name, s in (("low", 1), ("middle", 3), ("high", 5))
                        }
                    }
                )
            )
            display = root / "study-display.display.json"
            display.write_text(
                json.dumps(
                    {
                        "polar_source_id": "study-polar",
                        "display_range": [-1, 2],
                        "max_polar_age_s": 0.3,
                    }
                )
            )
            samples = root / "samples.csv"
            audit = export_xdf(xdf, setup, display, samples, 0.005)

            review = root / "review"
            with self.assertRaisesRegex(ValueError, "independent airflow"):
                draft_review(
                    xdf,
                    "markers",
                    review,
                    0.005,
                    "orientation",
                    POSTURE_LABELS[0],
                    posture_id="orientation",
                )
            draft_review(
                xdf, "markers", review, 0.005, "flow", "L/s", posture_id="orientation"
            )
            reference = review / "reference.csv"
            self.assertIn(POSTURE_LABELS[0], reference.read_text())
            self.assertNotIn(",display,", reference.read_text())
            self.assertNotIn(",polar,", reference.read_text())
            draft = review / "review.json"
            data = json.loads(draft.read_bytes())
            for block in data["review_blocks"]:
                for opportunity in block["opportunities"]:
                    opportunity["review"] = {
                        "status": "accepted",
                        "start_s": opportunity["start_mark_s"],
                        "end_s": opportunity["end_mark_s"],
                        "airflow_verified": True,
                    }
            draft.write_text(json.dumps(data))
            events = root / "events.json"
            finalize(review, events, max_airflow_gap_s=0.05)
            annotated = json.loads(events.read_bytes())
            score(
                load_samples(samples),
                annotated["blocks"],
                settle=0,
                max_age=0.15,
                min_excursion=0.10,
            )
            scored = score_files(samples, annotated, audit, reference, LIMITS)
            pair = scored["matched_posture_depth_pairs"][0]
            self.assertEqual(pair["status"], "reference_confirmed")
            self.assertAlmostEqual(
                pair["attempts"]["depth"]["outputs"]["display"]["control_gain"], 1.0
            )
            self.assertAlmostEqual(pair["attempts"]["posture"]["posture_step_deg"], 4.0)
            self.assertAlmostEqual(
                pair["attempts"]["posture"]["outputs"]["display"]["settled_false_step"],
                0.12,
                places=2,
            )
            self.assertAlmostEqual(
                pair["attempts"]["mixed"]["outputs"]["display"]["control_gain"], 1.0
            )
            comparison = pair["mixed_comparison"]
            self.assertEqual(comparison["status"], "reference_confirmed")
            mixed_output = comparison["outputs"]["display"]
            self.assertAlmostEqual(mixed_output["posture_adjusted_control_gain"], 0.5)
            self.assertAlmostEqual(mixed_output["interaction_error"], -0.12)
            returned = scored["posture_return_blocks"][0]
            self.assertEqual(returned["reference_status"], "confirmed")
            self.assertAlmostEqual(returned["reposition_peak_deg"], 4.0)
            self.assertAlmostEqual(
                returned["outputs"]["display"]["low_return_error"], 0.18
            )
            self.assertAlmostEqual(
                returned["outputs"]["display"]["depth_gain_after"], 1.0
            )
            reference.write_text(reference.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "reference CSV differs"):
                score_files(samples, annotated, audit, reference, LIMITS)


if __name__ == "__main__":
    unittest.main()
