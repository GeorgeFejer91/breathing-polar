import unittest

import numpy as np
from benchmark_streaming_turns import (
    ReversalDetector,
    Window,
    choose,
    stream,
    window_marks,
)


class StreamingTurnsTests(unittest.TestCase):
    def test_confirmation_only_after_reversal_and_no_level_change_during_hold(self):
        y = np.r_[
            0.2,
            0.9,
            1.4,
            np.full(40, 1.4),
            1.35,
            1.31,
            1.1,
            0.2,
            -0.3,
            np.full(40, -0.3),
            -0.26,
            -0.21,
            0.0,
        ]
        t = np.arange(len(y)) / 10
        copy = y.copy()
        ev = stream(t, y, 0.2)
        # A plateau is reported at its first high/low observation only after a
        # later qualifying reversal. The subthreshold movements remain in y.
        np.testing.assert_array_equal(ev["peak"], [[2, 45]])
        np.testing.assert_array_equal(ev["trough"], [[47, 90]])
        np.testing.assert_array_equal(y, copy)
        for cut in (44, 45, 46, 89, len(y)):
            before = stream(t[:cut], y[:cut], 0.2)
            for kind in ev:
                np.testing.assert_array_equal(
                    before[kind], ev[kind][ev[kind][:, 1] < cut]
                )

    def test_early_reversals_and_amplitude_floor_do_not_enforce_a_period(self):
        d = ReversalDetector(0.2)
        y = [0, 0.5, 0, 0.4, 0, 0.19, 0, 0.1, 0]
        events = [v for i, x in enumerate(y) if (v := d.step(i, x))]
        self.assertEqual(events, [("peak", 1, 2), ("trough", 2, 3), ("peak", 3, 4)])
        with self.assertRaises(ValueError):
            ReversalDetector(0)

    def test_missing_ticks_cannot_turn_motion_across_gaps_into_an_event(self):
        signal = np.array([0, 0.7, 1.0, np.nan, 0.5, 0.5, 0.1])
        for time, y in (
            (np.arange(7) / 10, signal),
            (np.array([0, 0.1, 0.2, 1.8, 1.9, 2.0]), signal[np.isfinite(signal)]),
        ):
            self.assertTrue(all(not len(v) for v in stream(time, y, 0.2).values()))

    def test_scored_window_cannot_borrow_a_later_confirmation(self):
        y = np.array([0.0, 0.5, 0.8, 0.77, 0.70, 0.44, 0.1, 0.6])
        time = np.arange(len(y)) / 10
        ev = stream(time, y, 0.2)
        cut = Window(1, 1, 1, time[1:5], y[1:5])
        _, (hi, lo) = window_marks(cut, y, ev)
        self.assertEqual(len(hi) + len(lo), 0)
        ready = Window(1, 1, 1, time[1:6], y[1:6])
        _, (hi, _) = window_marks(ready, y, ev)
        np.testing.assert_array_equal(hi, [[1, 4]])

    def test_development_rule_rejects_high_f1_with_late_confirmation(self):
        def result(f1, median, p90):
            return {
                "all_events": {"f1": f1},
                "confirmation_delay_s_p50_p90": [median, p90],
            }

        fast = result(0.7, 0.5, 2)
        late = result(0.9, 0.6, 3)
        self.assertEqual(choose({0.05: [fast, fast], 0.2: [fast, late]}), 0.05)


if __name__ == "__main__":
    unittest.main()
