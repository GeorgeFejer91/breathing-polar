import unittest

import numpy as np
from benchmark_volitional_gain import (
    KNOTS,
    depth_order,
    gain_basis,
    gated_history,
    predict,
)
from benchmark_volitional_posture import lag_deltas


class VolitionalGainTest(unittest.TestCase):
    def test_gain_curve_is_increasing_and_keeps_linear_tails(self):
        knots = KNOTS["piecewise"]
        base = np.linspace(-9, 9, 361)
        slopes = np.array([0.45, 0.9, 0.2, 1.8, 2.4, 1.1])
        fit = (knots, slopes, np.zeros(2))
        waveform = predict(base, np.zeros((len(base), 2)), fit)
        np.testing.assert_allclose(gain_basis(base, knots).sum(axis=1), base)
        self.assertAlmostEqual(waveform[180], 0.5)
        self.assertTrue(np.all(np.diff(waveform) > 0))
        self.assertAlmostEqual(
            waveform[1] - waveform[0], slopes[0] * (base[1] - base[0])
        )
        self.assertAlmostEqual(
            waveform[-1] - waveform[-2], slopes[-1] * (base[-1] - base[-2])
        )

    def test_gate_is_causal_and_ignores_old_motion_during_hold(self):
        delays = (2, 4, 8, 12, 16, 20)
        geometry = (0.12, delays, False, None)
        base = np.r_[np.linspace(0, 0.9, 20), np.full(40, 0.9)]
        raw = np.column_stack((base, np.zeros(len(base))))
        history = lag_deltas(raw, delays)
        gated = gated_history(history, geometry)
        self.assertTrue(np.any(history[25:37] != 0))
        np.testing.assert_array_equal(gated[24:], 0)
        fit = ((), np.array([1.2]), np.full(history.shape[1], 0.2))
        prediction = predict(base, gated, fit)
        self.assertAlmostEqual(prediction[-1], 1.58)
        np.testing.assert_allclose(prediction[24:], 1.58)
        changed = raw.copy()
        changed[40:] = -1.2
        prefix = gated_history(lag_deltas(changed, delays), geometry)[:40]
        np.testing.assert_array_equal(prefix, gated[:40])

    def test_depth_order_counts_pairs_only_when_both_movements_are_in_the_right_direction(
        self,
    ):
        changes = np.array([[0.1, -0.3], [0.2, 0.2], [0.4, 0.1], [0.6, 0.4]])
        result = depth_order([changes])
        self.assertEqual(result["eligible_pairs"], 6)
        self.assertEqual(result["ordered_pairs"], 2)
