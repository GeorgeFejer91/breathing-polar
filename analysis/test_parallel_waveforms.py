import unittest

import numpy as np
from benchmark_parallel_waveforms import hold_accuracy, hold_starts, timing_sensitivity


class ParallelWaveformTests(unittest.TestCase):
    def test_quiet_high_and_low_require_matching_levels(self):
        strain = np.r_[np.full(41, 0.9), np.linspace(0.9, 0.1, 21), np.full(41, 0.1)]
        windows = tuple(hold_starts(strain))
        self.assertEqual([label for label, _ in windows], ["high", "low"])
        self.assertLessEqual(windows[0][1].stop, windows[1][1].start)
        exact = hold_accuracy(strain, strain, windows)
        reversed_levels = hold_accuracy(strain, 1 - strain, windows)
        for label in ("high", "low"):
            self.assertEqual(exact[label]["steady_and_close"], 1)
            self.assertEqual(reversed_levels[label]["steady"], 1)
            self.assertEqual(reversed_levels[label]["steady_and_close"], 0)

    def test_relative_clock_sweep_reports_signed_agreement(self):
        reference = np.random.default_rng(42).normal(size=90)
        delayed = np.r_[0.0, 0.0, reference[:-2]]
        r, shift = timing_sensitivity(reference, delayed)
        self.assertAlmostEqual(r, 1)
        self.assertEqual(shift, 2)
        self.assertLess(timing_sensitivity(reference, -delayed)[0], 0.5)
        self.assertEqual(
            timing_sensitivity(reference, np.zeros_like(delayed)), (None, None)
        )


if __name__ == "__main__":
    unittest.main()
