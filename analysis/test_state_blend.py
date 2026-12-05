import unittest

import numpy as np
from benchmark_state_blend import apply_gate, features, steady_at_reference


class StateBlendTests(unittest.TestCase):
    def test_quiet_trace_at_wrong_height_cannot_count_as_control(self):
        belt = np.full(40, 0.7)
        lo = np.full(40, 0.3)
        hi = np.full(40, 0.4)
        self.assertFalse(steady_at_reference(lo, hi, belt, 0.25))
        hi[:] = 0.525
        self.assertTrue(steady_at_reference(lo, hi, belt, 0.25))
        self.assertFalse(steady_at_reference(lo, hi, belt, 0.1))

    def test_blend_uses_only_available_history_and_has_no_height_ceiling(self):
        class Gate:
            def predict(self, context):
                return 1.7 * context[:, 8]

        base = np.r_[np.linspace(0, 1, 25), np.nan, np.full(15, 2.8)]
        state = np.r_[np.linspace(0, 1.6, 25), np.nan, np.full(15, 2.8)]
        ones = np.ones_like(base)
        context = features(base, base, state, ones, ones)
        out = apply_gate(base, state, context, Gate())
        self.assertTrue(np.all(out[:25] >= base[:25]))
        self.assertTrue(np.all(out[:25] <= state[:25]))
        self.assertTrue(np.isnan(out[25]))
        np.testing.assert_array_equal(out[26:], 2.8)
        cutoff = 17
        prior = features(
            base[:cutoff], base[:cutoff], state[:cutoff], ones[:cutoff], ones[:cutoff]
        )
        np.testing.assert_array_equal(
            apply_gate(base[:cutoff], state[:cutoff], prior, Gate()), out[:cutoff]
        )


if __name__ == "__main__":
    unittest.main()
