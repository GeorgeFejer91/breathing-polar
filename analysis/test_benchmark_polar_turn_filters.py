import unittest

import numpy as np
from benchmark_polar_turn_filters import (
    OFFSETS,
    SETTINGS,
    causal_filter,
    shift_correlations,
)


class PolarTurnFilterTest(unittest.TestCase):
    def test_future_and_pre_gap_values_cannot_change_an_emitted_prefix(self):
        rng = np.random.default_rng(42)
        before, after = rng.normal(size=(2, 64))
        input_levels = np.r_[before, np.nan, after]
        for setting in SETTINGS:
            with self.subTest(setting=setting):
                result = causal_filter(input_levels, setting)
                np.testing.assert_array_equal(
                    result[:64], causal_filter(before, setting)
                )
                self.assertTrue(np.isnan(result[64]))
                np.testing.assert_array_equal(
                    result[65:], causal_filter(after, setting)
                )

    def test_overrange_holds_keep_their_level_and_small_adjustment(self):
        levels = np.repeat([-0.25, 1.25, 1.19, -0.19], 40)
        for setting in SETTINGS:
            with self.subTest(setting=setting):
                result = causal_filter(levels, setting).reshape(4, 40)
                np.testing.assert_allclose(
                    result[:, -10:], levels.reshape(4, 40)[:, -10:]
                )

    def test_short_pulse_choices_attenuate_in_both_directions(self):
        levels = np.zeros(41)
        levels[20] = 0.25
        for setting in (("median", 3, 0), ("extrema", 2, 0), ("bilateral", 5, 0.08)):
            with self.subTest(setting=setting):
                result = causal_filter(levels, setting)
                self.assertLessEqual(result.max(), 0.125)
                np.testing.assert_allclose(causal_filter(-levels, setting), -result)

    def test_alignment_diagnostic_reads_later_samples_to_measure_a_delay(self):
        reference = np.random.default_rng(42).normal(size=64)
        delayed = np.r_[0, 0, reference[:-2]]
        scores = shift_correlations(reference, delayed[:, None])[0]
        self.assertEqual(OFFSETS[np.argmax(scores)], 2)
        self.assertAlmostEqual(max(scores), 1)
