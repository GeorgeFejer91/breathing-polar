import json
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_support_tilt import BenchSettings, score_xdf
from polar_voluntary_tracker import (
    COMPARISON_TYPE,
    OUTLET_LABELS,
    SHORT_PACKET_LEVELS,
    ThreeLevelCalibration,
)
from stream_combiner_gauges import (
    ANGLE_LABELS,
    ANGLE_TYPE,
    TRAVEL_LABELS,
    TRAVEL_TYPE,
)
from test_export_wearer_control import native_clock, xdf_chunk, xdf_stream
from test_polar_voluntary_tracker import anchor
from wearer_control_markers import CHANNEL, STREAM_TYPE


class SupportTiltTests(unittest.TestCase):
    def run_fixture(self, *, direction=1, fault=None, compare=False):
        calibration = ThreeLevelCalibration.fit(anchor(-0.15), anchor(0), anchor(0.25))
        clock = np.arange(6, 25, 0.05)
        bend = (clock >= 12) & (clock < 17)
        bearing = np.where(bend, direction * 5, 0.0)
        carriage = np.where(bend, direction * 0.3, 0.0)
        angle = -0.18 + carriage / 15 + np.deg2rad(0.2 * bearing)
        span = np.where(angle < 0, -calibration.low_angle, calibration.high_angle)
        levels = 0.5 + angle / (2 * span)
        strap = np.full(len(clock), -5.0)
        if fault == "strap slip":
            strap[(clock >= 11.6) & (clock < 11.9)] += 0.18
        if fault == "angle coverage":
            bearing[(clock > 13) & (clock < 14)] = np.nan
        if fault == "uncleared support":
            bearing[clock >= 17] = 0.2
        if fault == "lost feedback":
            levels[(clock > 13) & (clock < 14)] = np.nan
        if fault == "transition spike":
            levels[(clock >= 11.6) & (clock < 11.9)] = 0.9
        commands = [
            (6.25, "block tilt low"),
            (7, "hold before"),
            (11.5, "end"),
            (12, "hold tilted"),
            (16.5, "end"),
            (17, "hold after"),
            (21.5, "end"),
            (22, "end"),
            (23, "complete"),
        ]
        payload = [
            [json.dumps({"sequence": index, "command": command})]
            for index, (_, command) in enumerate(commands, 1)
        ]
        with TemporaryDirectory() as work:
            root = Path(work)
            setup = root / "polar.setup.json"
            metadata = {}
            peer = b""
            if compare:
                metadata = {
                    "comparison_source_id": "packet-variants",
                    "packet_short_check": {
                        "feedback_mapping": "polar_packet_short",
                        "comparison_channels": list(SHORT_PACKET_LEVELS),
                    },
                }
                alt = levels - np.deg2rad(0.1 * bearing) / (2 * span)
                peer = xdf_stream(
                    6,
                    COMPARISON_TYPE,
                    "packet-variants",
                    SHORT_PACKET_LEVELS,
                    clock,
                    np.column_stack((alt, alt, levels, levels)),
                )
            setup.write_text(
                json.dumps(
                    {
                        "calibration": asdict(calibration),
                        "windows_lsl_s": {
                            name: [native_clock(i, 2), native_clock(i + 0.5, 2)]
                            for i, name in ((1, "low"), (3, "middle"), (5, "high"))
                        },
                        **metadata,
                    }
                ),
                encoding="utf-8",
            )
            take = root / "take.xdf"
            polar = np.zeros((len(clock), len(OUTLET_LABELS)))
            polar[:, 0] = levels
            take.write_bytes(
                b"XDF:"
                + xdf_chunk(1, b"<info><version>1.0</version></info>")
                + xdf_stream(2, "PolarControl", "polar", OUTLET_LABELS, clock, polar)
                + xdf_stream(
                    3,
                    TRAVEL_TYPE,
                    "travel",
                    TRAVEL_LABELS,
                    clock,
                    np.column_stack((strap, np.full(len(clock), np.nan), carriage)),
                )
                + xdf_stream(
                    4, ANGLE_TYPE, "angle", ANGLE_LABELS, clock, bearing[:, None]
                )
                + xdf_stream(
                    5,
                    STREAM_TYPE,
                    "tilt-marks",
                    (CHANNEL,),
                    [t for t, _ in commands],
                    payload,
                    strings=True,
                )
                + peer
            )
            report = score_xdf(
                take,
                setup,
                "travel",
                "angle",
                "tilt-marks",
                0.005,
                BenchSettings(15, 1.5, 0.5, 0.25, 0.05, 0.02, 0.5),
            )
        return report

    def test_signed_transfer_accounts_for_true_drum_rotation(self):
        for direction in (-1, 1):
            with self.subTest(direction=direction):
                row = self.run_fixture(direction=direction)["tilt_blocks"][0]
                self.assertEqual(row["outcome"], "measured")
                self.assertAlmostEqual(row["support_step_deg"], direction * 5)
                self.assertAlmostEqual(
                    row["drum_step_deg"], direction * np.rad2deg(0.3 / 15)
                )
                self.assertAlmostEqual(row["residual_step_deg"], direction)
                self.assertAlmostEqual(row["residual_transfer"], 0.2)
                self.assertAlmostEqual(
                    row["residual_strap_step_mm"], direction * 22.5 * np.deg2rad(1)
                )
                self.assertGreater(row["total_transfer"], 0.4)
                self.assertAlmostEqual(row["polar_return_deg"], 0)

    def test_unqualified_evidence_cannot_report_transfer(self):
        for fault, status in (
            ("strap slip", "anchor_moved"),
            ("angle coverage", "support_unavailable"),
            ("uncleared support", "support_unconfirmed"),
            ("lost feedback", "polar_unavailable"),
        ):
            with self.subTest(fault=fault):
                row = self.run_fixture(fault=fault)["tilt_blocks"][0]
                self.assertEqual(row["outcome"], status)
                self.assertNotIn("residual_transfer", row)

    def test_false_motion_between_marked_holds_stays_visible(self):
        row = self.run_fixture(fault="transition spike")["tilt_blocks"][0]
        self.assertAlmostEqual(row["residual_transfer"], 0.2)
        self.assertAlmostEqual(row["peak_apparent_strap_change_mm"], 22.5 * 0.38)
        self.assertTrue(row["polar_full_coverage"]["usable"])

    def test_comparison_readouts_use_the_same_independent_measures(self):
        report = self.run_fixture(compare=True)
        self.assertAlmostEqual(report["tilt_blocks"][0]["residual_transfer"], 0.2)
        scores = report["packet_comparison"]
        self.assertEqual(scores["feedback_mapping"], "polar_packet_short")
        direct = scores["alternatives"]["polar_direct"]["tilt_blocks"][0]
        self.assertAlmostEqual(direct["residual_transfer"], 0.1)
        self.assertAlmostEqual(
            direct["drum_step_deg"], report["tilt_blocks"][0]["drum_step_deg"]
        )


if __name__ == "__main__":
    unittest.main()
