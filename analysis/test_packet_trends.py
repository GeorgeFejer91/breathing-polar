import unittest

import numpy as np
from benchmark_packet_trends import BASELINES, Recipe, hold_simulation, predict


class TestPacketTrends(unittest.TestCase):
    def test_exact_static_gain_across_modes_and_no_outputs_during_missing_data(self):
        x = np.repeat([-0.40, 0.10, 0.22, 1.40], 30)
        x[66] = np.nan
        for recipe in (
            Recipe("linear", 5, 0.18),
            Recipe("median", 5, 0.09),
            Recipe("frequency", 7, 0.18, 0.50, 0.03),
        ):
            with self.subTest(recipe=recipe):
                y = predict(x, recipe, 1, interval_s=0.18)
                self.assertTrue(np.isnan(y[66]))
                np.testing.assert_array_equal(
                    y[[20, 50, 82, 105]], x[[20, 50, 82, 105]]
                )
                self.assertEqual(float(np.ptp(y[105:])), 0)
                self.assertAlmostEqual(y[82] - y[50], 0.12)

    def test_completed_packet_trend_uses_no_future_and_resets_after_gap(self):
        recipe = Recipe("linear", 3, 0.27)
        x = np.r_[np.arange(0.0, 0.8, 0.1), np.nan, 0.5, 0.51, 0.53, 0.55]
        changed = x.copy()
        changed[6] = 100
        predicted = predict(x, recipe, 1, interval_s=0.18)
        other = predict(changed, recipe, 1, interval_s=0.18)
        np.testing.assert_array_equal(predicted[:6], other[:6])
        np.testing.assert_array_equal(predicted[9:11], x[9:11])
        self.assertGreater(predicted[5], x[5])
        self.assertLessEqual(predicted[5], x[5] + 0.25)

    def test_timing_cannot_restore_lost_steady_reversal_travel(self):
        recipe = Recipe("median", 5, 0.09)
        free = hold_simulation([recipe], play_mm=0)
        play = hold_simulation([recipe], play_mm=0.10)
        loss = play[recipe.name]["shallow_rise"]
        self.assertAlmostEqual(free[recipe.name]["shallow_rise"], 0.12, delta=0.01)
        self.assertAlmostEqual(loss, play[BASELINES[0]]["shallow_rise"])
        self.assertLess(loss, 0.08)
        self.assertEqual(play[recipe.name]["max_last_second_drift"], 0)
