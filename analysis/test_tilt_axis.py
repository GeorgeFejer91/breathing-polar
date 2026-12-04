import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from benchmark_polar_only import unit
from benchmark_tilt_axis import (
    engineering_check,
    fixed_readout,
    load_wow_stream,
    wow_report,
)


class TiltAxisTests(unittest.TestCase):
    def test_motion_penalty_reduces_the_simulated_lean_response(self):
        challenge = engineering_check()
        direct = challenge["band_PCA"]
        penalized = challenge["motion_penalized"]
        self.assertLess(
            abs(penalized["false_change_from_lean_during_high_hold"]),
            abs(direct["false_change_from_lean_during_high_hold"]) / 2,
        )
        self.assertGreater(penalized["high_level"], 1)
        self.assertLess(penalized["low_level"], 0)

    def test_frozen_axis_preserves_out_of_range_holds_and_prefix(self):
        calibration = unit(
            np.column_stack((np.linspace(-0.02, 0.02, 60), np.zeros(60), np.ones(60)))
        )
        high, low = unit(np.array([[0.08, 0.0, 1.0], [-0.08, 0.0, 1.0]]))
        trace = np.vstack((np.tile(high, (50, 1)), np.tile(low, (50, 1))))
        axis = np.array([1.0, 0, 0])
        wave = fixed_readout(trace, calibration, axis)
        changed = trace.copy()
        changed[50:] = high
        np.testing.assert_array_equal(
            wave[:50], fixed_readout(changed, calibration, axis)[:50]
        )
        self.assertGreater(wave[:50].min(), 1)
        self.assertLess(wave[50:].max(), 0)
        self.assertEqual(np.ptp(wave[:50]), 0)

    def test_wow_fixture_keeps_source_gauge_polarity_and_deduplicates_packets(self):
        start = np.datetime64("2025-12-01T10:00:00", "ms")
        time = np.arange(1050) / 10
        breathing = 0.02 * np.sin(2 * np.pi * 0.2 * time)
        stamp = np.datetime_as_string(
            start + (np.arange(len(time)) * 100).astype("timedelta64[ms]")
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.zip"
            seated = "DataSet_PD1/_Subject1_PD1/test1_sitting"
            standing = "DataSet_PD1/_Subject1_PD1/test2_standing"
            with ZipFile(path, "w") as archive:
                for prefix, baseline in ((seated, 0), (standing, 0.025)):
                    motion = [
                        f"{date},{value + baseline},0,1,0,0,0"
                        for date, value in zip(stamp, breathing, strict=True)
                    ]
                    gauge = [
                        f"{date},{value}"
                        for date, value in zip(stamp, breathing, strict=True)
                    ]
                    gauge2 = [
                        f"{date},{-value}"
                        for date, value in zip(stamp, breathing, strict=True)
                    ]
                    archive.writestr(
                        prefix + "_imu_out.csv", "\n".join([motion[0], *motion])
                    )
                    archive.writestr(prefix + "_rr_out.csv", "\n".join(gauge))
                    archive.writestr(prefix + "_rr2_out.csv", "\n".join(gauge2))
            with ZipFile(path) as archive:
                times, _ = load_wow_stream(archive, seated + "_imu_out.csv", 3)
                self.assertEqual(len(times), len(time))
            result = wow_report(path)
        self.assertEqual(result["skipped"], [])
        transfer = next(
            row for row in result["recordings"] if row["context"] == "standing"
        )
        score = transfer["axis"]["band_PCA"]["seated_setup"]
        self.assertGreater(score["r_signed_using_source_setup_gauge_diagnostic"], 0.85)
        self.assertAlmostEqual(
            score["r_signed_using_source_setup_gauge_diagnostic"],
            score["second_gauge_signed_diagnostic"],
        )
        self.assertGreater(score["absolute_output_center_displacement"], 0.2)
