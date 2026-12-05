import json
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_polar_combiner import TRAVEL_LABELS, TRAVEL_TYPE, score_xdf
from polar_voluntary_tracker import OUTLET_LABELS, CausalReadout, ThreeLevelCalibration
from test_export_wearer_control import native_clock, xdf_chunk, xdf_stream
from test_polar_voluntary_tracker import anchor, axes


class CombinerBenchTests(unittest.TestCase):
    def run_fixture(self, fault=None):
        radius = 15.0
        setup_mm = [-3, 0, 3]
        calibration = ThreeLevelCalibration.fit(*(anchor(x / radius) for x in setup_mm))
        reader = CausalReadout(calibration, 100)
        ticks = np.arange(610) / 10 + 0.02
        starts = np.arange(5, 53, 6)
        sweep_start = 55
        phase = np.clip((ticks - sweep_start) / 4, 0, 1)
        early = (starts[1] <= ticks) & (ticks < starts[2])
        late = (starts[4] <= ticks) & (ticks < starts[5])
        high = (starts[-2] <= ticks) & (ticks < starts[-1])
        low = (starts[-1] <= ticks) & (ticks < starts[-1] + 6)
        exchange = ticks >= starts[-1] + 6
        a = np.select(
            [early, high, low, exchange],
            [4, 4, -4, 4 - 8 * phase],
        )
        b_phase = np.clip(
            (ticks - sweep_start - (0.5 if fault == "changing_mean" else 0)) / 4, 0, 1
        )
        b = np.select(
            [late, high, low, exchange],
            [4, 4, -4, -4 + 8 * b_phase],
        )
        carriage = (a + b) / 2
        if fault == "unequal_gain":
            carriage += 0.15 * b
        measured_travel = carriage.copy()
        if fault == "slip":
            carriage += 0.20 * np.sin(np.pi * phase)
            measured_travel = carriage + 0.30 * low
        gauge = np.column_stack((a, b, carriage))
        if fault == "gauge_dropout":
            gauge[(sweep_start + 1 <= ticks) & (ticks < sweep_start + 2)] = np.nan
        rows = []
        for tick, travel in zip(ticks, measured_travel, strict=True):
            arrival = tick - np.arange(9, -1, -1) / 100
            reader.observe(tick, arrival, axes(np.full(10, travel / radius)))
            level = reader.step(tick)
            if fault == "polar_dropout" and sweep_start + 1 <= tick < sweep_start + 2:
                level = None
            rows.append(
                [
                    np.nan if level is None else level,
                    native_clock(tick, 2),
                    native_clock(tick, 2),
                    native_clock(tick, 2),
                ]
            )

        with TemporaryDirectory() as work:
            root = Path(work)
            setup = root / "bench-polar.setup.json"
            windows = root / "windows.json"
            xdf = root / "bench.xdf"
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
            windows.write_text(
                json.dumps(
                    {
                        "setup_mm": setup_mm,
                        "plateaus": [
                            {
                                "start_s": int(start),
                                "end_s": int(start + 6),
                                "condition": condition,
                            }
                            for start, condition in zip(
                                starts,
                                ("A",) * 3 + ("B",) * 3 + ("both",) * 2,
                                strict=True,
                            )
                        ],
                        "redistributions": [
                            {
                                "start_s": sweep_start,
                                "end_s": sweep_start + 5,
                                "condition": "swap",
                            }
                        ],
                    }
                )
            )
            xdf.write_bytes(
                b"XDF:"
                + xdf_chunk(1, b"<info><version>1.0</version></info>")
                + xdf_stream(
                    2, "PolarControl", "bench-polar", OUTLET_LABELS, ticks, rows
                )
                + xdf_stream(3, TRAVEL_TYPE, "gauges", TRAVEL_LABELS, ticks, gauge)
            )
            result = score_xdf(
                xdf,
                setup,
                windows,
                "gauges",
                0.005,
                settle=1.25,
                max_gap=0.25,
                repeat_mm=0.05,
                quiet_mm=0.05,
            )
        return result

    def test_equal_average_from_both_inputs_and_over_range_holds(self):
        result = self.run_fixture()
        steps = result["single_input_steps"]
        self.assertEqual([row["input"] for row in steps], ["A", "A", "B", "B"])
        for row in steps:
            self.assertAlmostEqual(row["carriage_gain_mm_per_mm"], 0.5)
            self.assertAlmostEqual(row["polar_gain_mm_per_mm"], 0.5, places=5)
        high, low = result["plateaus"][-2:]
        self.assertAlmostEqual(high["polar_mm"], 4, places=5)
        self.assertAlmostEqual(low["polar_mm"], -4, places=5)
        self.assertAlmostEqual(high["polar_drift_mm"], 0, places=4)
        sweep = result["redistributions"][0]
        self.assertTrue(sweep["verified_constant_mean"])
        self.assertTrue(sweep["carriage_steady"])
        self.assertTrue(sweep["polar_steady"])

    def test_distinguishes_mechanical_motion_from_h10_error(self):
        report = self.run_fixture("slip")
        low = report["plateaus"][-1]
        self.assertAlmostEqual(low["mechanical_error_mm"], 0, places=5)
        self.assertAlmostEqual(low["tracking_error_mm"], 0.30, places=5)
        sweep = report["redistributions"][0]
        self.assertTrue(sweep["verified_constant_mean"])
        self.assertFalse(sweep["carriage_steady"])
        self.assertFalse(sweep["polar_steady"])

    def test_detects_unequal_gains_and_a_missing_h10_sweep(self):
        steps = self.run_fixture("unequal_gain")["single_input_steps"]
        for row in steps:
            expected = 0.5 if row["input"] == "A" else 0.65
            self.assertAlmostEqual(row["carriage_gain_mm_per_mm"], expected)
            self.assertAlmostEqual(row["polar_gain_mm_per_mm"], expected, places=5)
        missing = self.run_fixture("polar_dropout")["redistributions"][0]
        self.assertTrue(missing["verified_constant_mean"])
        self.assertTrue(missing["carriage_steady"])
        self.assertFalse(missing["polar_coverage"]["usable"])
        self.assertIsNone(missing["polar_steady"])

    def test_unbalanced_or_unobserved_redistribution_does_not_count_as_verified(self):
        varying = self.run_fixture("changing_mean")["redistributions"][0]
        self.assertTrue(varying["gauge_coverage"]["usable"])
        self.assertGreater(varying["mean_range_mm"], 0.05)
        missing = self.run_fixture("gauge_dropout")["redistributions"][0]
        self.assertFalse(missing["gauge_coverage"]["usable"])
        self.assertGreater(missing["gauge_coverage"]["max_gap_s"], 0.25)
        for sweep in (varying, missing):
            self.assertFalse(sweep["verified_constant_mean"])
            self.assertIsNone(sweep["polar_steady"])


if __name__ == "__main__":
    unittest.main()
