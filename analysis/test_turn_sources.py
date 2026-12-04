import unittest

import numpy as np
from benchmark_turn_sources import PACKET_SAMPLES, compare, ideal_rows


class TurnSourceTests(unittest.TestCase):
    def test_marker_smoothing_preserves_waveform_and_belt_turns(self):
        time = np.arange(600) / 10
        belt = np.sin(2 * np.pi * time / 8)
        measured = belt + 0.55 * np.sin(2 * np.pi * time / 2)
        report, _, extra = compare(time, belt, {"matched": measured})
        rows = report["methods"]
        primary = rows["matched"]
        self.assertEqual(len(extra), primary["peaks"]["extra_polar"])
        for width in ("0.75", "1"):
            marker = rows[f"offline_marks_{width}s"]
            waveform = rows[f"offline_wave_{width}s"]
            for k in ("r", "rise_gain", "fall_gain"):
                self.assertEqual(marker[k], primary[k])
            self.assertEqual(marker["peaks"]["belt"], primary["peaks"]["belt"])
            self.assertLess(marker["peaks"]["extra_polar"], len(extra))
            self.assertGreater(waveform["r"], primary["r"])
            self.assertLess(waveform["rise_gain"], marker["rise_gain"])
        measured[50] = np.nan
        with self.assertRaisesRegex(ValueError, "complete shared"):
            compare(time, belt, {"matched": measured})

    def test_ideal_row_clock_uses_future_packet_end_and_trailing_mean_only(self):
        n = PACKET_SAMPLES
        ends = np.array([0.36, 0.76, 1.08])
        rows = np.arange(3 * n, dtype=float)[:, None]
        clock, avg = ideal_rows(ends, rows, 100)
        np.testing.assert_array_equal(clock[n - 1 :: n], ends)
        self.assertLess(clock[n], ends[1])
        self.assertAlmostEqual(avg[n, 0], np.mean(rows[n - 11 : n + 1]))
        changed_ends = ends.copy()
        changed_ends[1] += 0.1
        shifted, _ = ideal_rows(changed_ends, rows, 100)
        np.testing.assert_array_equal(shifted[:n], clock[:n])
        self.assertGreater(shifted[n], clock[n])
        with self.assertRaisesRegex(ValueError, "continuous"):
            ideal_rows(np.array([0.36, 1.5, 1.8]), rows, 100)


if __name__ == "__main__":
    unittest.main()
