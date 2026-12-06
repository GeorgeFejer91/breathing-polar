import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from benchmark_tension_rotor import box_benchmark, travel_stress
from check_polar_tension import check_loads
from polar_voluntary_tracker import OUTLET_LABELS
from test_export_wearer_control import native_clock, xdf_chunk, xdf_stream


class TensionRotorTests(unittest.TestCase):
    def test_constant_load_has_no_decay_and_virtual_travel_is_uncapped(self):
        fixed, shown = travel_stress(np.full(400, 18.0), 0.6, play=0.1, ringdown=0.04)
        np.testing.assert_allclose(fixed, 8 / 0.6)
        np.testing.assert_allclose(shown, fixed)
        outside, _ = travel_stress(np.full(400, 24.0), 0.6, play=0.1, ringdown=0.04)
        self.assertGreater(outside[-1], 20)

    def test_support_tilt_can_reverse_a_small_force_change(self):
        results = box_benchmark(0.6)
        fixed = results["rigid, 0.03 mm play"]
        self.assertTrue(fixed["all_holds_in_travel"])
        self.assertGreater(min(fixed["median_adjustment_gain"]), 0.8)
        tilted = results["2 degree tilt during holds"]
        self.assertLess(tilted["median_adjustment_gain"][1], 0)
        self.assertGreater(tilted["worst_late_height_mae_n"], 0.3)

    def test_scoring_known_loads_from_polar_xdf_keeps_high_and_low_reversals(self):
        time = np.arange(1401) / 50
        forces = np.select(
            [time < 12.5, time < 17, time < 21.5], [19, 18.8, 1], default=1.2
        )
        levels = 0.5 + (forces - 10) / 4.8
        protocol = {
            "setup_loads_n": [7.6, 10.0, 12.4],
            "plateaus": [
                {"start_s": a, "end_s": b, "force_n": f, "check_reversal": step}
                for a, b, f, step in (
                    (8, 12, 19, False),
                    (12.5, 16.5, 18.8, True),
                    (17, 21, 1, False),
                    (21.5, 25.5, 1.2, True),
                )
            ],
        }
        with TemporaryDirectory() as directory:
            root = Path(directory)
            xdf = root / "tension.xdf"
            setup = root / "tension-polar.setup.json"
            loads = root / "tension-loads.json"
            xdf.write_bytes(
                b"XDF:"
                + xdf_chunk(1, b"<info><version>1.0</version></info>")
                + xdf_stream(
                    1,
                    "PolarControl",
                    "tension-polar",
                    OUTLET_LABELS,
                    time,
                    np.column_stack((levels, time, time, time)),
                )
            )
            setup.write_text(
                json.dumps(
                    {
                        "windows_lsl_s": {
                            name: [native_clock(begin, 1), native_clock(begin + 1, 1)]
                            for name, begin in (("low", 1), ("middle", 3), ("high", 5))
                        },
                        "calibration": {
                            "center": [1, 0, 0],
                            "tangent": [0, 1, 0],
                            "low_angle": -4 / 15,
                            "high_angle": 4 / 15,
                        },
                    }
                ),
                encoding="utf-8",
            )
            loads.write_text(json.dumps(protocol), encoding="utf-8")
            run = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("check_polar_tension.py")),
                    str(xdf),
                    str(setup),
                    str(loads),
                    "--settle-s",
                    "0.5",
                    "--height-tolerance-n",
                    "0.10",
                    "--max-gap-s",
                    "0.10",
                    "--clock-tolerance-s",
                    "0.005",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
        self.assertEqual(run.returncode, 0, run.stderr)
        report = json.loads(run.stdout)
        self.assertEqual(report["passed_holds"], 4)
        self.assertEqual(report["passed_reversals"], 2)

        # A stable signal at the wrong height should fail the hold and the reversal.
        bad = levels + np.where(time >= 21.5, 0.15 / 4.8, 0)
        report = check_loads(
            time, bad, protocol, 6, settle=0.5, tolerance=0.10, max_gap=0.10
        )
        self.assertEqual(report["passed_holds"], 3)
        self.assertEqual(report["passed_reversals"], 1)


if __name__ == "__main__":
    unittest.main()
