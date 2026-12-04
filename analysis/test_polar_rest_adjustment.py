import json
import unittest

import numpy as np
from polar_rest_adjustment import RestGainAdjustment


def gain_inputs(start, multiplier):
    ticks = start + np.arange(200) / 10 + 0.023
    phase = 0.25 * np.sin(0.2 * np.pi * (ticks - start))
    return ticks, 0.8 + phase / multiplier


def mark(tracker, start, level, *, spacing=0.1, duration=10, delay=0):
    stop = start + duration
    ticks = np.arange(start + 0.015, stop, spacing)
    tracker.begin_rest(start)
    return tracker.finish_rest(
        ticks, np.full(len(ticks), level), stop + delay, stop=stop
    )


class RestGainAdjustmentTests(unittest.TestCase):
    def test_frozen_gain_and_two_explicit_rests_preserve_small_and_unbounded_holds(
        self,
    ):
        state = RestGainAdjustment()
        self.assertTrue(np.isnan(state.levels(0.3, 0)[1]))
        self.assertEqual(mark(state, 1, 0.3, duration=10.02), 0.3)
        self.assertEqual(state.parameters()["first_rest"]["ticks"], 101)
        self.assertTrue(np.isnan(state.levels(0.8, 15)[1]))
        self.assertAlmostEqual(state.fit_gain(*gain_inputs(20, 1.4), 20), 1.4)
        self.assertTrue(np.isnan(state.levels(0.5, 39.9)[1]))
        self.assertAlmostEqual(state.levels(0.5, 40)[1], 0.3 + 1.4 * 0.2)

        # The real capture clock can drift slightly relative to the nominal 10 Hz grid.
        self.assertEqual(mark(state, 45, -0.75, spacing=0.1005, delay=0.04), -0.75)
        self.assertTrue(np.isnan(state.levels(0.3, 55.02)[1]))
        self.assertEqual(state.parameters()["recent_rest"]["ticks"], 100)
        self.assertAlmostEqual(
            state.parameters()["recent_rest"]["max_tick_gap_s"], 0.1005
        )
        for value in (5.0, -4.0, 0.001, 0.002):
            held = np.array([state.levels(value, 56 + k / 10) for k in range(50)])
            np.testing.assert_array_equal(held[:, 0], np.repeat(value, 50))
            np.testing.assert_allclose(held[:, 1], 0.3 + (value + 0.75) * 1.4)
            self.assertEqual(np.ptp(held[:, 1]), 0)
        self.assertTrue(np.isnan(state.levels(None, 100)).all())
        self.assertTrue(np.isnan(state.levels(np.nan, 101)).all())

        saved = state.parameters()
        json.dumps(saved, allow_nan=False)
        for start in (np.nan, 54):
            with self.assertRaises(ValueError):
                state.begin_rest(start)
            self.assertEqual(state.parameters(), saved)
        with self.assertRaises(ValueError):
            state.fit_gain(*gain_inputs(120, 1), 120)
        self.assertEqual(state.parameters(), saved)
        saved["first_rest"]["median"] = 20
        self.assertEqual(state.parameters()["first_rest"]["median"], 0.3)

    def test_failed_mark_blanks_only_adjusted_output_and_needs_new_explicit_mark(self):
        state = RestGainAdjustment()
        self.assertAlmostEqual(state.fit_gain(*gain_inputs(1, 10), 1), 2)
        mark(state, 30, 0.5)
        ticks = np.arange(100) / 10
        for n, problem in enumerate(("gap", "stale", "early", "short", "bunched")):
            start = 50 + 21 * n
            state.begin_rest(start)
            self.assertTrue(np.isnan(state.levels(0.4, start)[1]))
            with self.assertRaises(ValueError):
                state.begin_rest(start + 1)
            stamp, levels = start + ticks, np.repeat(0.2, len(ticks))
            observed = start + 10
            if problem == "gap":
                stamp, levels = np.delete(stamp, 24), np.delete(levels, 24)
            elif problem == "stale":
                levels[23] = np.nan
            elif problem == "early":
                observed -= 0.01
            elif problem == "short":
                stamp, levels = stamp[:-2], levels[:-2]
            else:
                stamp[23] = stamp[22] + 0.005
            with self.assertRaises(ValueError):
                state.finish_rest(stamp, levels, observed)
            self.assertIsNone(state.parameters()["recent_rest"])
            self.assertEqual(state.parameters()["first_rest"]["median"], 0.5)
            parent, adjusted = state.levels(10, start + 11)
            self.assertEqual(parent, 10)
            self.assertTrue(np.isnan(adjusted))
            with self.assertRaises(ValueError):
                state.finish_rest(start + ticks, np.full(100, 0.2), start + 11)
            mark(state, start + 11, 0.2)
        self.assertAlmostEqual(state.levels(0.25, 300)[1], 0.5 + 2 * 0.05)

    def test_incomplete_or_flat_gain_capture_leaves_no_fitted_gain(self):
        state = RestGainAdjustment()
        ticks, levels = gain_inputs(1, 0.2)
        for stamps, bad in (
            (ticks[:-1], levels[:-1]),
            (ticks, np.ones(200)),
            (ticks, np.r_[levels[:100], np.ones(100)]),
            (np.delete(ticks, 12), np.delete(levels, 12)),
        ):
            with self.assertRaises(ValueError):
                state.fit_gain(stamps, bad, 1)
            self.assertIsNone(state.parameters()["gain"])
        self.assertEqual(state.fit_gain(ticks, levels, 1), 0.5)


if __name__ == "__main__":
    unittest.main()
