import json
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_polar_linkage import score_xdf
from polar_voluntary_tracker import OUTLET_LABELS, CausalReadout, ThreeLevelCalibration
from test_export_wearer_control import native_clock, xdf_chunk, xdf_stream
from test_polar_voluntary_tracker import anchor, axes


class PolarLinkageBenchTest(unittest.TestCase):
    def run_fixture(self, fault=False, *, before_setup=False):
        radius = 15.0
        calibration = ThreeLevelCalibration.fit(
            anchor(-2 / radius), anchor(0), anchor(2 / radius)
        )
        positions = [0, 4, 8, 4, 0, 4, 4]
        plateaus = [
            {
                "start_s": 5 + i * 5,
                "end_s": 10 + i * 5,
                "position_mm": position,
                "condition": "upright" if i < 6 else "side_lean",
            }
            for i, position in enumerate(positions)
        ]
        window = 0 if before_setup else 5
        plateaus[0].update(start_s=window)
        readout = CausalReadout(calibration, 100)
        ticks = np.arange(500) / 10 + 0.02
        rows = []
        for tick in ticks:
            index = int(np.clip((tick - 5) // 5, 0, len(positions) - 1))
            displacement = positions[index]
            if fault and index == 2:
                # A stop at the setup high level followed by mechanical relaxation.
                displacement = 6 - (tick - 15) / 5
            if fault and index == 3:
                displacement += 0.35
            incoming = tick - np.arange(9, -1, -1) / 100
            if not (fault and 37 <= tick < 38):
                raw = axes(np.full(10, (displacement - 4) / radius))
                readout.observe(tick, incoming, raw)
            level = readout.step(tick)
            rows.append(
                [
                    np.nan if level is None else level,
                    native_clock(readout.sample_time, 2),
                    native_clock(readout.received, 2),
                    native_clock(tick, 2),
                ]
            )

        with TemporaryDirectory() as work:
            setup = Path(work) / "bench-polar.setup.json"
            fixture = Path(work) / "fixture.json"
            xdf = Path(work) / "bench.xdf"
            setup.write_text(
                json.dumps(
                    {
                        "windows_lsl_s": {
                            name: [native_clock(i + 0.1, 2), native_clock(i + 0.8, 2)]
                            for i, name in enumerate(("low", "middle", "high"))
                        },
                        "calibration": asdict(calibration),
                        "min_anchor_gap_deg": 2.5,
                    }
                )
            )
            fixture.write_text(
                json.dumps(
                    {
                        "drum_radius_mm": radius,
                        "setup_mm": [2, 4, 6],
                        "plateaus": plateaus,
                    }
                )
            )
            xdf.write_bytes(
                b"XDF:"
                + xdf_chunk(1, b"<info><version>1.0</version></info>")
                + xdf_stream(
                    2, "PolarControl", "bench-polar", OUTLET_LABELS, ticks, rows
                )
            )
            return score_xdf(xdf, setup, fixture, 1, 0.25, 0.05, 0.005)

    def test_scored_xdf_preserves_both_ends_and_returns_to_the_same_middle(self):
        result = self.run_fixture()
        low, middle, high, returned = result["plateaus"][:4]
        self.assertEqual(result["usable_plateaus"], 7)
        self.assertEqual(result["min_anchor_gap_deg"], 2.5)
        self.assertAlmostEqual(low["late_level"], -0.5)
        self.assertAlmostEqual(high["late_level"], 1.5)
        for row in (middle, high, returned):
            self.assertAlmostEqual(row["control_gain"], 1, places=5)
            self.assertAlmostEqual(row["angle_gain_rad_per_mm"], 1 / 15, places=5)
            self.assertLess(abs(row["level_drift"]), 0.001)
        self.assertAlmostEqual(
            result["directional_hysteresis"][0]["rise_minus_fall_error_mm"], 0, places=5
        )

    def test_sees_lost_travel_hold_drift_directional_error_and_dropout(self):
        result = self.run_fixture(fault=True)
        high, side = result["plateaus"][2], result["plateaus"][-1]
        self.assertLess(high["control_gain"], 0.4)
        self.assertLess(high["level_drift"], -0.15)
        self.assertLess(high["equivalent_displacement_error_mm"], -2.5)
        self.assertAlmostEqual(
            result["directional_hysteresis"][0]["rise_minus_fall_error_mm"],
            -0.35,
            places=5,
        )
        self.assertFalse(side["usable"])
        self.assertGreater(side["max_gap_s"], 0.25)
        self.assertGreater(side["missing_emissions"], 0)
        self.assertIsNone(side["late_level"])

    def test_rejects_plateaus_recorded_before_polar_only_setup_ends(self):
        with self.assertRaisesRegex(ValueError, "after the independent Polar setup"):
            self.run_fixture(before_setup=True)
