import tempfile
import unittest
from pathlib import Path

import numpy as np
from benchmark_aspen_posture import load_recording, simulate_holds


class AspenPostureTests(unittest.TestCase):
    def test_release_alias_loads_only_matching_wfdb_samples(self):
        rows = np.arange(210, dtype="<i2").reshape(30, 7)
        checksum = rows.sum(axis=0).astype(np.int16)
        fields = [
            f"G-ID009.dat 16 1(0)/{units} 0 0 {rows[0, col]} {checksum[col]} 0"
            for col, units in enumerate(("m/s²",) * 3 + ("mV",) * 4)
        ]
        with tempfile.TemporaryDirectory() as folder:
            header = Path(folder) / "G-ID004.hea"
            header.write_text(
                "\n".join(["G-ID009 7 100 30", *fields]), encoding="utf-8"
            )
            raw = header.with_suffix(".dat")
            rows.tofile(raw)
            acceleration, displacement = load_recording(header)
            expected = np.stack((rows[8:20].mean(axis=0), rows[18:30].mean(axis=0)))
            np.testing.assert_array_equal(acceleration, expected[:, :3])
            np.testing.assert_array_equal(displacement, expected[:, 3:5])
            rows[-1, 0] += 1
            rows.tofile(raw)
            with self.assertRaisesRegex(ValueError, "ADC readings disagree"):
                load_recording(header)

    def test_calibrated_hinge_holds_beyond_the_setup_range_without_decay(self):
        report = simulate_holds()
        held = report["readouts"]["stored pose offsets"]
        uncorrected = report["readouts"]["multi-pose hinge"]
        self.assertAlmostEqual(held["high"], report["expected_high"], places=4)
        self.assertAlmostEqual(held["low"], report["expected_low"], places=4)
        self.assertEqual(held["high_width"], 0)
        self.assertEqual(held["low_width"], 0)
        self.assertGreater(uncorrected["hold_mae"], 1)


if __name__ == "__main__":
    unittest.main()
