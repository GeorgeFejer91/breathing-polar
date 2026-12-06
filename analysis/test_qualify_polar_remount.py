import base64
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from polar_acc_capture import RAW_ACC_LABELS, RAW_ACC_TYPE
from qualify_polar_remount import qualify_recording
from scipy.spatial.transform import Rotation
from test_export_wearer_control import native_clock, xdf_chunk, xdf_stream
from test_polar_packet_readout import DEVICE_START_NS, PATH, encode
from wearer_control_markers import (
    CHANNEL,
    STREAM_TYPE,
    MarkerProtocol,
    draft_review,
    finalize,
    remount_guidance,
)

MOUNTS = (("before", 10), ("after", 45))
POSES = ("primary", "forward", "side", "high", "low")


def marked_capture():
    schedule = []
    for phase, base in MOUNTS:
        schedule.append((base, f"block remount {phase}"))
        for i, label in enumerate(POSES):
            start = base + 2 + i * 6
            schedule.extend(((start, f"hold {label}"), (start + 5.2, "end")))
        schedule.append((base + 32, "end"))
    schedule.append((78, "complete"))
    assert [cmd for _, cmd in schedule] == [
        "complete" if cmd == "quit" else cmd for _, cmd in remount_guidance()
    ]
    markers = MarkerProtocol()
    return [t for t, _ in schedule], [
        [json.dumps(markers.accept(t, cmd))] for t, cmd in schedule
    ]


def settled_xyz(level):
    x = (level - 0.5) * 0.05
    return np.array([x, 0, np.sqrt(1 - x**2)])


def fixture(
    root,
    *,
    wrong_plane=False,
    withhold_review=False,
    depth_gain=1.0,
    drop_packets=False,
):
    xdf = root / "session.xdf"
    setup = root / "original.setup.json"
    review = root / "review"
    events = root / "events.json"
    mark_t, marks = marked_capture()
    neutral = settled_xyz(0.5)
    forward = Rotation.from_euler("y", 30, degrees=True).apply(neutral)
    side = Rotation.from_euler("x", 20, degrees=True).apply(neutral)
    remount = Rotation.from_euler("z", 50, degrees=True)
    wrong = Rotation.from_euler("z", 30, degrees=True).apply(forward)
    h10_rows = []
    receipt_t = np.arange(1, 223) * 0.36
    used_receipts = []
    for index, t in enumerate(receipt_t, 1):
        if drop_packets and 67.0 <= t < 68.3:
            continue
        xyz = neutral
        for phase, base in MOUNTS:
            for i, axis in enumerate(
                (neutral, forward, side, settled_xyz(1.40), settled_xyz(-0.40))
            ):
                begin = base + 2 + i * 6
                if begin - 0.55 <= t < begin + 5.3:
                    xyz = wrong if wrong_plane and phase == "after" and i == 1 else axis
                    if phase == "after" and i in (3, 4):
                        height = 1.4 if i == 3 else -0.4
                        xyz = settled_xyz(0.5 + depth_gain * (height - 0.5))
        if t >= 45:
            xyz = remount.apply(xyz)
        mg = np.repeat((xyz * 1000)[None, :], 36, axis=0)
        encoded = encode(DEVICE_START_NS + index * 360_000_000, mg, PATH)
        h10_rows.append(
            [str(len(h10_rows) + 1), base64.b64encode(encoded).decode("ascii")]
        )
        used_receipts.append(t)
    time = np.arange(4001) / 50
    force = np.full(len(time), 20.0)
    force[(time >= 1) & (time <= 2)] = 10
    force[(time >= 5) & (time <= 6)] = 30
    for _, base in MOUNTS:
        force[(time >= base + 20) & (time < base + 25.2)] = 38
        force[(time >= base + 26) & (time < base + 31.2)] = 2
    xdf.write_bytes(
        b"XDF:"
        + xdf_chunk(1, b"<info><version>1.0</version></info>")
        + xdf_stream(1, STREAM_TYPE, "markers", (CHANNEL,), mark_t, marks, strings=True)
        + xdf_stream(
            2,
            RAW_ACC_TYPE,
            "raw",
            RAW_ACC_LABELS,
            used_receipts,
            h10_rows,
            strings=True,
        )
        + xdf_stream(3, "Respiration", "vernier", ("Force",), time, force[:, None])
        + xdf_stream(4, "LabAirflow", "flow", ("Flow",), time, np.zeros((len(time), 1)))
    )
    setup.write_text(
        json.dumps(
            {
                "status": "tracking",
                "raw_osc_source_id": "raw",
                "axis_stream": PATH,
                "sample_rate_hz": 100,
                "windows_lsl_s": {
                    name: [native_clock(a, 2), native_clock(b, 2)]
                    for name, a, b in (("low", 1, 2), ("middle", 3, 4), ("high", 5, 6))
                },
                "vibration_check": {
                    "parameters": {
                        "nuisance_axis": [0, 0, 1],
                        "radius_g": 1.0,
                        "tangent": [[1, 0], [0, 1], [0, 0]],
                        "center": [0, 0],
                        "scale": 0.05,
                        "sideways_weight": 0.0,
                        "pause_gain": 1.0,
                        "pause_center": 0.0,
                        "normal_output_shift": 0.0,
                    },
                    "adjustment": {
                        "gain": 1.0,
                        "gain_setup": [0, native_clock(9, 2)],
                        "first_rest": {"median": 0.5},
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    draft_review(xdf, "markers", review, 0.005, "flow", "Flow")
    draft_path = review / "review.json"
    draft = json.loads(draft_path.read_bytes())
    for block in draft["review_blocks"]:
        for row in block["opportunities"]:
            valid = row["label"] in ("high", "low") and not (
                withhold_review and block["name"] == "after"
            )
            row["review"] = (
                {
                    "status": "accepted",
                    "start_s": row["start_mark_s"] + 0.4,
                    "end_s": row["end_mark_s"] - 0.3,
                    "airflow_verified": True,
                }
                if valid
                else {"status": "rejected"}
            )
    draft_path.write_text(json.dumps(draft), encoding="utf-8")
    finalize(review, events, max_airflow_gap_s=0.04)
    return xdf, setup, "markers", events, 0.005


class QualifyPolarRemountTest(unittest.TestCase):
    def test_xdf_recovers_both_held_levels_at_the_original_scale(self):
        with TemporaryDirectory() as temp:
            report = qualify_recording(*fixture(Path(temp)))
        self.assertTrue(report["geometry"]["accepted"])
        self.assertAlmostEqual(report["geometry"]["rotation_deg"], 50, places=4)
        self.assertGreater(
            report["geometry"]["held_out_pose_error_deg"]["one_pose"], 10
        )
        self.assertLess(
            report["geometry"]["held_out_pose_error_deg"]["primary_exact"], 0.001
        )
        after = report["held_levels"]["after"]
        self.assertAlmostEqual(
            after["settled_depth_gain"]["primary_exact"], 1.0, places=5
        )
        self.assertAlmostEqual(
            after["settled_depth_gain"]["unregistered"],
            np.cos(np.deg2rad(50)),
            places=5,
        )
        for label, height in (("high", 1.4), ("low", -0.4)):
            result = after["holds"][label]["outputs"]["primary_exact"]
            self.assertLess(result["fourth_second_mae"], 0.001)
            self.assertAlmostEqual(result["fourth_second_level"], height)
            self.assertAlmostEqual(result["drift_spans"], 0.0)
            self.assertTrue(result["fourth_second_height_and_steadiness_pass"])

    def test_good_geometry_does_not_hide_loss_of_depth(self):
        with TemporaryDirectory() as temp:
            report = qualify_recording(*fixture(Path(temp), depth_gain=0.6))
        after = report["held_levels"]["after"]
        self.assertTrue(report["geometry"]["accepted"])
        self.assertAlmostEqual(
            after["settled_depth_gain"]["primary_exact"], 0.6, places=5
        )
        for label in ("high", "low"):
            result = after["holds"][label]["outputs"]["primary_exact"]
            self.assertAlmostEqual(result["drift_spans"], 0.0)
            self.assertFalse(result["fourth_second_height_and_steadiness_pass"])

    def test_native_packet_loss_invalidates_an_independently_verified_hold(self):
        with TemporaryDirectory() as temp:
            report = qualify_recording(*fixture(Path(temp), drop_packets=True))
        after = report["held_levels"]["after"]
        self.assertTrue(report["geometry"]["accepted"])
        self.assertEqual(after["holds"]["high"]["status"], "polar_coverage_missing")
        self.assertIsNone(after["settled_depth_gain"])

    def test_same_span_wrong_plane_is_rejected_by_unused_pose(self):
        with TemporaryDirectory() as temp:
            report = qualify_recording(*fixture(Path(temp), wrong_plane=True))
        geometry = report["geometry"]
        self.assertAlmostEqual(*geometry["setup_separation_deg"], places=5)
        self.assertEqual(geometry["status"], "check_pose_mismatch")
        self.assertGreater(geometry["held_out_pose_error_deg"]["primary_exact"], 10)
        self.assertEqual(report["held_levels"]["after"]["status"], "geometry_rejected")

    def test_unverified_holds_and_wrong_recording_are_rejected(self):
        with TemporaryDirectory() as temp:
            args = fixture(Path(temp), withhold_review=True)
            result = qualify_recording(*args)
            self.assertTrue(result["geometry"]["accepted"])
            self.assertIsNone(result["held_levels"]["after"]["settled_depth_gain"])
            self.assertEqual(
                result["held_levels"]["after"]["holds"]["high"]["status"],
                "no_verified_four_second_hold",
            )
            review = json.loads(args[3].read_bytes())
            review["recording"]["xdf_sha256"] = "0" * 64
            args[3].write_text(json.dumps(review), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "finalized from this XDF"):
                qualify_recording(*args)
