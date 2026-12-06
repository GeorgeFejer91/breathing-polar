import unittest

import numpy as np
from benchmark_polar_history_forecast import apply_correction, causal_history


class HistoryForecastTests(unittest.TestCase):
    def test_long_history_is_causal_and_restarts_after_a_gap(self):
        rng = np.random.default_rng(42)
        signals = rng.normal(size=(220, 3))
        normal, before = causal_history(signals, 8)
        changed = signals.copy()
        changed[110:] = 100.0
        new, after = causal_history(changed, 8)
        np.testing.assert_array_equal(normal[:110], new[:110])
        np.testing.assert_array_equal(before[:110], after[:110])
        changed[110] = np.nan
        _, after_gap = causal_history(changed, 8)
        np.testing.assert_allclose(after_gap[110:190], 0)
        self.assertGreater(before[189], 0)

    def test_older_motion_changes_history_but_cannot_move_a_settled_hold(self):
        primary = np.repeat([-0.40, -0.34, 1.4, 1.34], 40)
        signals = np.column_stack(
            (primary, np.linspace(0, 4, len(primary)), np.zeros(len(primary)))
        )
        design, bound = causal_history(signals, 8)
        self.assertGreater(np.ptp(design[85:111, -3]), 0.001)
        output = apply_correction(primary, np.full(len(primary), 100.0), bound)
        for start in range(0, len(primary), 40):
            np.testing.assert_array_equal(
                output[start + 5 : start + 40], primary[start + 5 : start + 40]
            )
        self.assertAlmostEqual(output[84], 1.85)

    def test_recent_motion_limit_does_not_cap_unchanged_output(self):
        base = np.array([-1.5, 2.4, 1.36])
        result = apply_correction(
            base, np.array([-3.0, 2.0, -0.2]), np.array([0.0, 0.0, 0.045])
        )
        np.testing.assert_allclose(result, [-1.5, 2.4, 1.315])

    def test_net_movement_limit_rejects_repeated_short_wobble(self):
        primary = np.tile([0.38, 0.62, 0.5], 30)
        signals = np.column_stack((primary, primary, primary))
        _, spread = causal_history(signals, 2, "spread")
        _, net = causal_history(signals, 2, "net change")
        self.assertAlmostEqual(spread[-1], 0.18)
        np.testing.assert_allclose(net, 0)


if __name__ == "__main__":
    unittest.main()
