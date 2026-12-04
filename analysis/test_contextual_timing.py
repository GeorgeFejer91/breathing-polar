import unittest

import numpy as np
from benchmark_contextual_timing import (
    axis_history,
    by_motion,
    fit_weights,
    movement_updates,
)
from polar_repeat_setup import DELAYS


class ContextualTimingTest(unittest.TestCase):
    def test_equal_weights_reconstruct_timing_and_leave_static_level_to_tilt(self):
        rng = np.random.default_rng(42)
        history = rng.normal(size=(5, 41, 2 * len(DELAYS)))
        direction, taps = np.array([1.0, -0.5]), rng.normal(size=history.shape[-1])
        terms, travel = axis_history(history, direction, taps)
        contextual = by_motion(terms, travel, 0.1)
        np.testing.assert_allclose(contextual.sum(axis=-1), history @ taps)
        zero, travel = axis_history(np.zeros_like(history), direction, taps)
        np.testing.assert_array_equal(by_motion(zero, travel, 0.1), 0)

    def test_stop_penalty_reduces_movement_without_a_negative_timing_weight(self):
        # Two rising/falling setup examples identify a useful correction, but
        # the same correction drifts after a stop if the coefficient is large.
        motion = np.array([[[-1.0], [0.0]], [[1.0], [0.0]]])
        static = np.zeros(motion.shape[:2])
        cue = np.array([-1.0, 1.0])
        without = fit_weights(static, motion, cue, 0)
        with_stops = fit_weights(static, motion, cue, 3)
        np.testing.assert_allclose(without, [1.0])
        self.assertGreater(with_stops[0], 0)
        self.assertLess(with_stops[0], without[0])

    def test_identical_packet_height_holds_and_path_difference_can_be_bounded(self):
        samples = np.r_[[-5.0, 4], np.full(40, 4.0), np.nan, [12, 4], np.full(40, 4.0)]
        raw = (
            samples
            + np.r_[
                [0, -0.3],
                np.linspace(-0.2, 0.0, 40),
                np.nan,
                [0, 0.3],
                np.linspace(0.2, 0.0, 40),
            ]
        )
        unbounded = movement_updates(samples, raw, 0)
        constrained = movement_updates(samples, raw, 0, 0.05)
        self.assertEqual(constrained[0], -5)
        self.assertEqual(constrained[43], 12)
        self.assertTrue(np.isnan(constrained[42]))
        for wave, lag in ((unbounded, 0.3), (constrained, 0.05)):
            self.assertAlmostEqual(wave[1], 4 - lag)
            self.assertAlmostEqual(wave[44], 4 + lag)
            np.testing.assert_array_equal(wave[1:42], wave[1])
            np.testing.assert_array_equal(wave[44:], wave[44])
        # Any positive change still updates the correction with a finite scale.
        slight = movement_updates(np.array([0.0, 0.001]), np.array([0.0, 0.5]), 0.08)
        self.assertGreater(slight[1], 0.001)
        np.testing.assert_array_equal(
            movement_updates(samples[:50], raw[:50], 0.02),
            movement_updates(samples, raw, 0.02)[:50],
        )


if __name__ == "__main__":
    unittest.main()
