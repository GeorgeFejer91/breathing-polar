import unittest
from types import SimpleNamespace

import numpy as np
from benchmark_cue_control import (
    cycle_delays,
    cycle_difference,
    timing_records,
    timing_summary,
)


class CueControlTest(unittest.TestCase):
    def test_equal_cue_phase_on_different_clocks_and_signed_belt_shifts(self):
        waves = {}
        trials = []
        for rep, shifts, offset_ms in (
            (5, [0.6, -0.5, 0.1, 0.8], 13),
            (6, [0.1, 0.2, 0.5, 0.8], 58),
        ):
            elapsed = np.arange(400) * 100 + offset_ms
            seconds = elapsed / 1000
            cue = 0.5 + 0.25 * np.sin(seconds * 2 * np.pi / 10)
            delay = np.array(shifts)[elapsed // 10000]
            belt = 0.7 + 0.4 * np.sin((seconds - delay) * 2 * np.pi / 10)
            trials.append(
                SimpleNamespace(
                    pilot=1,
                    number=rep,
                    repeat=rep,
                    condition="paced",
                    elapsed_ms=elapsed,
                    references=np.column_stack((cue, belt)),
                    score_span=slice(None),
                )
            )
            waves[1, rep] = np.column_stack((cue, belt))
        [(pilot, condition, delta)] = timing_records(list(reversed(trials)), waves)
        self.assertEqual((pilot, condition), (1, "paced"))
        np.testing.assert_allclose(delta[:, 0], [0.5, -0.7, -0.4, 0], atol=1e-10)
        np.testing.assert_array_equal(delta[:, 1], np.zeros(4))
        cue = timing_summary(delta[:, [0, 1]])
        self.assertIsNone(cue["r"])
        self.assertEqual(cue["gain"], 0)
        self.assertEqual(
            cue["direction_for_reference_shift"]["correct_any_resolved_sign"], 0
        )
        self.assertEqual(
            cue["direction_for_reference_shift"]["predicted_less_than_one_tick"], 3
        )
        perfect = timing_summary(delta[:, [0, 2]])
        self.assertAlmostEqual(perfect["r"], 1.0)
        self.assertAlmostEqual(perfect["mean_absolute_timing_error_s"], 0.0)
        self.assertEqual(
            perfect["direction_for_reference_shift"]["correct_at_least_one_tick"], 3
        )

    def test_missing_flat_and_negligible_predicted_movements(self):
        time = np.arange(100) / 10
        physical = np.sin(time * 2 * np.pi / 10)
        partly_missing = physical.copy()
        partly_missing[20] = np.nan
        inputs = np.column_stack((physical, np.full_like(time, 12.0), partly_missing))
        result = cycle_delays(time, inputs)
        self.assertAlmostEqual(result[0], 0.0)
        self.assertTrue(np.isnan(result[1:]).all())
        self.assertTrue(np.isnan(cycle_delays(time[:89], inputs[:89])).all())
        summary = timing_summary(
            np.array([[0.4, 0.001], [-0.5, np.nan], [np.nan, 0.8]])
        )
        self.assertEqual(
            summary["direction_for_reference_shift"],
            {
                "reference_cycles": 2,
                "available": 1,
                "correct_any_resolved_sign": 1,
                "correct_at_least_one_tick": 0,
                "predicted_less_than_one_tick": 1,
            },
        )
        self.assertIsNone(summary["gain"])
        self.assertEqual(
            summary["first_earlier_or_later"],
            {
                "earlier": {"reference_cycles": 1, "correct_at_least_one_tick": 0},
                "later": {"reference_cycles": 1, "correct_at_least_one_tick": 0},
            },
        )
        self.assertIsNone(summary["r"])
        self.assertIsNone(
            timing_summary(np.full((3, 2), np.nan))["mean_absolute_timing_error_s"]
        )

    def test_phase_difference_uses_shorter_arc_at_boundary(self):
        np.testing.assert_allclose(
            cycle_difference(np.array([-4.9, 4.9]), np.array([4.9, -4.9])), [0.2, -0.2]
        )
