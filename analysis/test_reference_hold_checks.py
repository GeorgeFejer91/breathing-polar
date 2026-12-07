import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from audit_auricle_reference import (
    inspect_hold,
    inverse_diagnostic,
    relative_reconstruction,
)
from check_vernier_static_load import static_load_scores
from scipy.signal import lfilter
from test_export_wearer_control import xdf_chunk, xdf_stream


class ReferenceHoldChecksTest(unittest.TestCase):
    def test_inverse_can_make_two_physically_different_holds_look_identical(self):
        baseline, amplitude, tau = 2.0, 1.5, 3.2
        alpha = np.exp(-0.1 / tau)
        actual_change = amplitude * alpha ** np.arange(100)
        filtered_hold = lfilter([1, -1], [1, -alpha], np.full(100, amplitude))
        released = actual_change + baseline
        np.testing.assert_allclose(released, filtered_hold + baseline)
        restored = relative_reconstruction(released, baseline, tau)
        np.testing.assert_allclose(restored, 0, atol=1e-12)
        self.assertGreater(abs(released[65] - released[25]), 0.4)

    def test_inverse_carries_a_small_step_and_rejects_missing_input(self):
        alpha = np.exp(-0.1 / 3.2)
        real = np.repeat([1.2, 1.32, -0.3], [40, 20, 40])
        sampled = lfilter([1, -1], [1, -alpha], real)
        np.testing.assert_allclose(
            relative_reconstruction(sampled, 0, 3.2), real - real[0], atol=1e-12
        )
        np.testing.assert_array_equal(
            relative_reconstruction(sampled[:61], 0, 3.2),
            relative_reconstruction(sampled, 0, 3.2)[:61],
        )
        sampled[37] = np.nan
        with self.assertRaises(ValueError):
            relative_reconstruction(sampled, 0, 3.2)

    def test_inverse_diagnostic_reserves_whole_participants(self):
        with self.assertRaisesRegex(ValueError, "distinct .* participants"):
            inverse_diagnostic([Path("NCC_2_1.hea")], [Path("NCC_2_2.hea")])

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
