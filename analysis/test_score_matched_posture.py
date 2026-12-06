import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from export_wearer_control import export_xdf
from polar_control_display import DISPLAY_CHANNELS
from polar_rest_adjustment import REST_GAIN_EPOCH
from polar_voluntary_tracker import OUTLET_LABELS
from score_matched_posture import MatchLimits, matched_reports, score_files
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


def scenarios():
    t = np.arange(221) / 10
    depth = np.interp(
        t,
        [0, 2, 3, 4, 5, 6, 8, 9, 10, 12, 14, 18, 22],
        [0, 0, 0.5, 0.5, 1, 1, 0.35, 0.35, 0.60, 0.60, 0.4, 0.41, 0.41],
    )
    p = depth + np.interp(t, [0, 15, 16, 22], [0, 0, 0.12, 0.12])
    pose_t = np.arange(1101) / 50
    pose = np.column_stack(
        (pose_t, np.interp(pose_t, [0, 15, 16, 22], [0, 0, 4, 4]), 0 * pose_t)
    )
    return t, depth, p, pose


class MatchedPostureTest(unittest.TestCase):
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

    def test_blinded_xdf_export_and_scoring_preserve_both_effects(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            t, ref, polar, posture = scenarios()
            force = 25 + np.where(ref < 0.5, -10, -20) * (ref - 0.5)
            emitted = t + 0.025
            markers = MarkerProtocol()
            schedule = [
                (8, "match-start q depth"),
                (12, "end"),
                (14, "match-start q posture"),
                (18, "end"),
                (20, "complete"),
            ]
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
                    (0.32 * ((posture[:, 0] > 9) & (posture[:, 0] < 10)))[:, None],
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
                block["opportunities"][0]["review"] = {
                    "status": "accepted",
                    "start_s": block["start_s"],
                    "end_s": block["end_s"],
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
            reference.write_text(reference.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "reference CSV differs"):
                score_files(samples, annotated, audit, reference, LIMITS)


if __name__ == "__main__":
    unittest.main()
