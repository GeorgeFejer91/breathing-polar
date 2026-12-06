import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_posture_reference import qualify, qualify_xdf
from test_export_wearer_control import xdf_chunk, xdf_stream
from wearer_control_markers import POSTURE_LABELS, POSTURE_TYPE

POSES = ((0, 0), (0.25, 0), (-0.25, 0), (0, 0.25), (0, -0.25), (0, 0))
SETTINGS = {
    "setup_tilt_span_deg": 1.0,
    "fixture_angle_error_deg": 0.005,
    "max_gap_s": 0.06,
}


def fixture():
    time = np.arange(1551) / 50
    expected = np.asarray(POSES)[
        np.clip(((time - 1) // 5).astype(int), 0, len(POSES) - 1)
    ]
    dwells = [
        {"start_s": 1 + 5 * i, "end_s": 5 + 5 * i, "forward_deg": x, "lateral_deg": y}
        for i, (x, y) in enumerate(POSES)
    ]
    return time, expected, dwells


class PostureReferenceTest(unittest.TestCase):
    def test_relative_error_and_remaining_budget_survive_xdf_clock_correction(self):
        time, expected, dwells = fixture()
        # A constant origin difference is harmless. Noise must count between poses.
        readings = expected + [0.3, -0.2]
        readings[:, 0] += 0.01 * np.where((np.arange(len(time)) % 2) == 0, -1, 1)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.xdf"
            path.write_bytes(
                b"XDF:"
                + xdf_chunk(1, b"<info><version>1.0</version></info>")
                + xdf_stream(1, POSTURE_TYPE, "angle", POSTURE_LABELS, time, readings)
            )
            result = qualify_xdf(
                path, "angle", dwells, clock_tolerance_s=0.005, **SETTINGS
            )
        self.assertEqual(result["status"], "qualified_for_tested_dwells")
        self.assertAlmostEqual(result["observed_relative_error_envelope_deg"], 0.02)
        self.assertAlmostEqual(result["relative_error_bound_deg"], 0.03)
        self.assertAlmostEqual(result["max_measured_stable_posture_deg"], 0.07)
        self.assertEqual(result["fixture_source_id"], "angle")

    def test_a_quantized_sensor_cannot_verify_no_motion_at_small_angles(self):
        time, expected, dwells = fixture()
        report = qualify(time, np.round(expected), dwells, **SETTINGS)
        self.assertEqual(report["status"], "resolution_insufficient")
        self.assertGreater(report["relative_error_bound_deg"], 0.5)
        self.assertIsNone(report["max_measured_stable_posture_deg"])

    def test_missing_samples_and_boundary_gaps_block_qualification(self):
        time, expected, dwells = fixture()
        for missing in (
            (time >= 1.0) & (time < 1.2),
            (time >= 11.6) & (time < 11.8),
            (time >= 29.8) & (time < 30.0),
        ):
            with self.subTest(first=time[missing][0]):
                report = qualify(time[~missing], expected[~missing], dwells, **SETTINGS)
                self.assertEqual(report["status"], "coverage_incomplete")
                self.assertIsNone(report["relative_error_bound_deg"])

    def test_fixture_must_exercise_both_directions_on_both_axes(self):
        time, expected, dwells = fixture()
        dwells = [dict(p, lateral_deg=abs(p["lateral_deg"])) for p in dwells]
        with self.assertRaisesRegex(ValueError, "both directions on both axes"):
            qualify(time, expected, dwells, **SETTINGS)


if __name__ == "__main__":
    unittest.main()
