import json
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_pivot_load import PivotLoad, score_xdf as score_loaded_xdf
from check_support_tilt import BenchSettings
from check_tilt_reversals import score_xdf
from polar_voluntary_tracker import OUTLET_LABELS, ThreeLevelCalibration
from stream_combiner_gauges import (
    ANGLE_LABELS,
    ANGLE_TYPE,
    PIVOT_LOAD_LABELS,
    PIVOT_LOAD_TYPE,
    TRAVEL_LABELS,
    TRAVEL_TYPE,
)
from test_export_wearer_control import native_clock, xdf_chunk, xdf_stream
from test_polar_voluntary_tracker import anchor
from wearer_control_markers import CHANNEL, STREAM_TYPE


class TiltReversalTests(unittest.TestCase):
    def run_pair(self, *, direction=1, fault=None, loaded=False, fixed_support=False):
        calibration = ThreeLevelCalibration.fit(anchor(-0.15), anchor(0), anchor(0.25))
        clock = np.arange(6, 40, 0.05)
        start = np.where(clock < 23, 7, 24)
        local = clock - start
        moving = start == 7
        change = np.clip((local - 6) / 0.5, 0, 1)
        support = np.zeros(len(clock)) if fixed_support else 2 * change
        pulse = ~moving & (local > 6.1) & (local < 6.4)
        if fault == "different tilt":
            support = support + pulse
        if fault == "fixed chassis moved":
            support = support + 0.15 * pulse
        strap = direction * (
            0.75 * np.clip((1.5 - local) * 2, 0, 1) + 0.48 * change * moving
        )
        if fault == "control slip":
            strap[pulse] += 0.15
        if fault == "wrong stroke":
            strap -= moving * direction * 0.18 * change
        drum = direction * 0.21 * change * moving
        apparent = direction * (0.34 * change * moving + 0.08 * change)
        if loaded:
            level_step = 0.26 if fault == "hidden" else 0.34
            apparent = direction * (level_step * change * moving - 0.08 * change)
        if fault == "false peak":
            apparent[pulse] += 0.4
        theta = apparent / 22.5
        scale = np.where(theta < 0, -calibration.low_angle, calibration.high_angle)
        level = 0.5 + theta / (2 * scale)
        if fault == "lost feedback":
            level[moving & (local > 6) & (local < 7)] = np.nan
        load_phase = change.copy()
        if fault == "delayed control ramp":
            load_phase[~moving] = np.clip((local[~moving] - 6.15) / 0.5, 0, 1)
        if fault == "late load":
            load_phase = np.clip((local - 7) / 0.5, 0, 1)
        force = -direction * load_phase * 0.025 / 50
        if fault == "wrong force sign":
            force = -force
        if fault == "force overshoot":
            force[(local > 6.1) & (local < 6.4)] *= 4
        if fault == "missing force":
            force[(local > 6.1) & (local < 7.4)] = np.nan
        carrier = np.rad2deg(-direction * 0.08 * change / 22.5)
        if fault == "missing carrier":
            carrier[(local > 6.8) & (local < 7.6)] = np.nan
        commands = []
        for offset, label in ((7, "rise" if direction > 0 else "fall"), (24, "still")):
            commands.extend(
                (offset + dt, command)
                for dt, command in (
                    (-0.25, f"block {label} low"),
                    (0, "hold approach"),
                    (1, "end"),
                    (1.9, "hold before"),
                    (6.0 - 0.05, "end"),
                    (6.0, "transition change"),
                    (6.5, "end"),
                    (6.55, "hold after"),
                    (11, "end"),
                    (11.25, "end"),
                )
            )
        commands.append((39, "complete"))
        marks = [
            [json.dumps({"sequence": index, "command": command})]
            for index, (_, command) in enumerate(commands, 1)
        ]
        with TemporaryDirectory() as work:
            root = Path(work)
            setup = root / "polar.setup.json"
            setup.write_text(
                json.dumps(
                    {
                        "calibration": asdict(calibration),
                        "windows_lsl_s": {
                            name: [native_clock(i, 2), native_clock(i + 0.5, 2)]
                            for i, name in ((1, "low"), (3, "middle"), (5, "high"))
                        },
                    }
                ),
                encoding="utf-8",
            )
            take = root / "take.xdf"
            polar = np.zeros((len(clock), len(OUTLET_LABELS)))
            polar[:, 0] = level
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
                    np.column_stack((strap, np.full(len(clock), np.nan), drum)),
                )
                + xdf_stream(
                    4, ANGLE_TYPE, "angle", ANGLE_LABELS, clock, support[:, None]
                )
                + xdf_stream(
                    5,
                    STREAM_TYPE,
                    "marks",
                    (CHANNEL,),
                    [t for t, _ in commands],
                    marks,
                    strings=True,
                )
                + (
                    xdf_stream(
                        6,
                        PIVOT_LOAD_TYPE,
                        "load",
                        PIVOT_LOAD_LABELS,
                        clock,
                        np.column_stack((carrier, force)),
                    )
                    if loaded
                    else b""
                )
            )
            if loaded:
                return score_loaded_xdf(
                    take,
                    setup,
                    "travel",
                    "angle",
                    "load",
                    "marks",
                    0.005,
                    BenchSettings(15, 1.5, 0.25, 0.25, 0.05, 0.06, 0.5),
                    PivotLoad(50, 0.025, 0.004),
                    0.05,
                    0.15,
                    fixed_support=fixed_support,
                )
            report = score_xdf(
                take,
                setup,
                "travel",
                "angle",
                "marks",
                0.005,
                BenchSettings(15, 1.5, 0.25, 0.25, 0.05, 0.06, 0.5),
                0.05,
                0.15,
            )
        return report["reversal_pairs"][0]

    def test_paired_reversal_accounts_for_control_in_both_directions(self):
        for direction in (-1, 1):
            row = self.run_pair(direction=direction)
            self.assertEqual(row["outcome"], "measured")
            self.assertAlmostEqual(row["matched_polar_step_mm"], direction * 0.34)
            self.assertAlmostEqual(row["matched_gain"], 0.34 / 0.48)
            self.assertTrue(row["detected"])
            self.assertFalse(row["control_false_movement"])
            self.assertAlmostEqual(row["support_max_mismatch_deg"], 0, places=5)
            self.assertEqual(row["response_relative_to_input_s"], 0)

    def test_pair_requires_matching_motion_and_continuous_control(self):
        for fault, status in (
            ("different tilt", "support_mismatch"),
            ("control slip", "control_anchor_moved"),
            ("wrong stroke", "input_step_unconfirmed"),
            ("lost feedback", "polar_unavailable"),
        ):
            with self.subTest(fault=fault):
                row = self.run_pair(fault=fault)
                self.assertEqual(row["outcome"], status)
                self.assertNotIn("matched_gain", row)

    def test_control_transient_is_counted_even_if_settled_shift_is_small(self):
        row = self.run_pair(fault="false peak")
        self.assertEqual(row["outcome"], "measured")
        self.assertTrue(row["control_false_movement"])
        self.assertLess(abs(row["control_polar_step_mm"]), 0.1)
        self.assertAlmostEqual(row["control_peak_mm"], 0.464)

    def test_pivot_load_reports_a_hidden_reversal_even_if_control_subtraction_recovers_it(
        self,
    ):
        for direction in (-1, 1):
            report = self.run_pair(loaded=True, direction=direction, fault="hidden")
            row = report["weighted_pivot_pairs"][0]
            self.assertEqual(row["outcome"], "qualified_load")
            self.assertEqual(report["summary"]["hidden_reversals"], 1)
            self.assertAlmostEqual(
                row["load"]["move"]["measurement"]["applied_mnm"], -direction * 0.025
            )
            self.assertAlmostEqual(row["move_polar_step_mm"], direction * 0.18)
            self.assertAlmostEqual(row["matched_polar_step_mm"], direction * 0.26)
            self.assertAlmostEqual(
                row["four_second_holds"]["control"]["carrier_equivalent_step_mm"],
                -direction * 0.08,
            )
            self.assertAlmostEqual(
                row["four_second_holds"]["move"]["polar_drift_mm"], 0
            )
            self.assertFalse(row["control_false_movement"])

    def test_pivot_load_requires_the_right_force_timing_and_continuous_carrier_measurement(
        self,
    ):
        for fault, status in (
            ("delayed control ramp", "load_mismatch"),
            ("late load", "load_unconfirmed"),
            ("wrong force sign", "load_unconfirmed"),
            ("force overshoot", "load_unconfirmed"),
            ("missing force", "load_unavailable"),
            ("missing carrier", "hold_unavailable"),
        ):
            with self.subTest(fault=fault):
                report = self.run_pair(loaded=True, fault=fault)
                self.assertEqual(report["weighted_pivot_pairs"][0]["outcome"], status)
                self.assertEqual(report["summary"]["qualified_pairs"], 0)

    def test_fixed_support_mode_rejects_transient_chassis_motion(self):
        report = self.run_pair(loaded=True, fixed_support=True)
        self.assertEqual(report["summary"]["detected"], 1)
        report = self.run_pair(
            loaded=True, fixed_support=True, fault="fixed chassis moved"
        )
        self.assertEqual(report["weighted_pivot_pairs"][0]["outcome"], "support_moved")


if __name__ == "__main__":
    unittest.main()
