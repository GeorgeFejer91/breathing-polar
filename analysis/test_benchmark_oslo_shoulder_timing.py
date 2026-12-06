import unittest

import numpy as np
from benchmark_oslo_shoulder_timing import (
    HZ,
    TICKS,
    belt_start_delta,
    fit_alignment,
    latest_means,
    score_later,
)


class OsloShoulderTimingTest(unittest.TestCase):
    def test_signed_clock_offset_and_causal_average(self):
        belt = "belt_24_04_2018_12_10_17.tsv"
        self.assertAlmostEqual(
            belt_start_delta(belt, "TIME_STAMP\t2018-04-24, 12:10:19.2"), 2.2
        )
        self.assertAlmostEqual(
            belt_start_delta(belt, "TIME_STAMP\t2018-04-24, 12:10:14.6"), -2.4
        )

        time = np.arange(60) / 100
        values = np.ones((len(time), 6))
        values[18, :3] = [np.nan, 900, 900]
        values[21:, :] = 999
        output = latest_means(time, values, np.asarray([0.2]))
        np.testing.assert_array_equal(output, np.ones((1, 6)))
        np.testing.assert_array_equal(
            output, latest_means(time[:21], values[:21], np.asarray([0.2]))
        )

    def test_early_alignment_recovers_later_timing_and_rejects_other_session(self):
        phase = 2 * np.pi * (0.25 * TICKS + 0.27 * np.sin(TICKS * 0.09))
        level = np.sin(phase) * (1 + 0.14 * np.sin(TICKS * 0.29))
        rng = np.random.default_rng(864)
        features = np.column_stack((level, rng.normal(size=(len(TICKS), 5))))
        true_shift = 14
        reference = np.r_[np.zeros(true_shift), level]
        other = np.sin(2 * np.pi * 0.31 * (np.arange(len(reference)) / HZ))
        fit = fit_alignment(features, reference, 10)
        opposite = fit_alignment(features, other, 10)

        self.assertEqual(fit[1], true_shift)
        rows = score_later(features, fit, opposite)
        self.assertEqual(len(rows), 2)
        for ticks, (same, wrong) in rows:
            self.assertEqual(ticks, 120 * HZ)
            self.assertGreater(same["r"], 0.99)
            self.assertGreater(same["refit_r"], 0.99)
            self.assertGreater(same["depth_ratio_at_vernier_turns"], 0.93)
            self.assertLess(abs(wrong["r"]), 0.15)

        changed_later = reference.copy()
        changed_later[120 * HZ :] *= -5
        altered = fit_alignment(features, changed_later, 10)
        self.assertEqual(fit[:2], altered[:2])
        np.testing.assert_array_equal(fit[2], altered[2])
