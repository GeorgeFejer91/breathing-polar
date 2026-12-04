import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from audit_auricle_reference import inspect_hold
from check_vernier_static_load import static_load_scores
from scipy.signal import lfilter
from test_export_wearer_control import xdf_chunk, xdf_stream


class ReferenceHoldChecksTest(unittest.TestCase):
    def test_exponential_audit_uses_equal_windows_four_seconds_apart(self):
        time = np.arange(300) / 10
        tau = 3.2
        result = inspect_hold(time, 2.0 + 1.5 * np.exp(-time / tau))
        self.assertAlmostEqual(result["exponential_tau_s"], tau)
        self.assertAlmostEqual(result["exponential_r_squared"], 1)
        self.assertAlmostEqual(
            result["four_second_retention_relative_to_late_level"],
            np.exp(-4 / tau),
            places=3,
        )
        constant = inspect_hold(time, np.full(len(time), 1.5))
        self.assertIsNone(constant["exponential_tau_s"])
        self.assertIsNone(constant["four_second_retention_relative_to_late_level"])

    def test_static_load_report_on_xdf_preserves_rising_and_falling_steps(self):
        time = np.arange(281) / 10
        force = np.where(time < 9, 3.0, np.where(time < 17, 7.0, 4.0))
        plateaus = [
            {"start_s": 1, "end_s": 8, "force_n": 3},
            {"start_s": 9, "end_s": 16, "force_n": 7},
            {"start_s": 17, "end_s": 25, "force_n": 4},
        ]
        with TemporaryDirectory() as directory:
            xdf = Path(directory) / "fixture.xdf"
            windows = xdf.with_suffix(".json")
            windows.write_text(json.dumps({"plateaus": plateaus}), encoding="utf-8")
            xdf.write_bytes(
                b"XDF:"
                + xdf_chunk(1, b"<info><version>1.0</version></info>")
                + xdf_stream(1, "Respiration", "belt", ("Force",), time, force[:, None])
            )
            result = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("check_vernier_static_load.py")),
                    str(xdf),
                    str(windows),
                    "--settle-s",
                    "0.5",
                    "--clock-tolerance-s",
                    "0.005",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        steps = json.loads(result.stdout)["plateaus"]
        for row in steps[1:]:
            self.assertEqual(row["gain_from_prior_load"], 1)
            self.assertEqual(row["retained_step_fraction"], 1)
            self.assertEqual(row["force_drift_n"], 0)
        filtered = 3 + lfilter([1, -1], [1, -np.exp(-0.1 / 3.2)], force - 3)
        steps = static_load_scores(time, filtered, plateaus, 0.5)
        self.assertLess(steps[1]["gain_from_prior_load"], 0.2)
        self.assertLess(steps[1]["retained_step_fraction"], 0.2)
        self.assertLess(steps[1]["force_drift_n"], -2)
