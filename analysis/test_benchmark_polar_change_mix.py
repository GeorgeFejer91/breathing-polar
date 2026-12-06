import unittest

import numpy as np
from benchmark_polar_change_mix import blend_changes


class PolarChangeMixTest(unittest.TestCase):
    def test_blend_stays_within_measured_level_and_step_ranges(self):
        rng = np.random.default_rng(42)
        bank = rng.normal(size=(500, 7)).cumsum(axis=0)
        for travel in (None, 0.05, 0.15, 0.40):
            out = blend_changes(bank, travel, 0.1)
            lo, hi = np.quantile(bank, (0.1, 0.9), axis=1)
            step = np.diff(bank, axis=0)
            self.assertTrue(np.all(out >= lo - 1e-12))
            self.assertTrue(np.all(out <= hi + 1e-12))
            self.assertTrue(np.all(np.diff(out) >= step.min(axis=1) - 1e-12))
            self.assertTrue(np.all(np.diff(out) <= step.max(axis=1) + 1e-12))

    def test_steady_inputs_hold_and_reacquisition_does_not_restore_old_state(self):
        initial = np.array([[0.0, 0.5, 1.0], [1.0, 1.5, 2.0], [1.3, 1.6, 2.2]])
        hold = np.repeat(initial[-1:], 41, axis=0)
        gap = np.zeros((1, 3)) + np.nan
        tail = initial - 3.0
        result = blend_changes(np.vstack((initial, hold, gap, tail)), 0.15, 0.0)
        np.testing.assert_array_equal(result[3:44], np.repeat(result[2], 41))
        self.assertTrue(np.isnan(result[44]))
        np.testing.assert_array_equal(result[45:], blend_changes(tail, 0.15, 0.0))
        np.testing.assert_array_equal(result[:3], blend_changes(initial, 0.15, 0.0))

    def test_common_small_adjustment_and_values_above_setup_pass_intact(self):
        truth = np.repeat([1.4, 1.34, -0.5, -0.44], 40)
        bank = truth[:, None] + np.array([-0.02, 0.0, 0.02])
        np.testing.assert_allclose(blend_changes(bank, 0.15, 0.1), truth)

    def test_primary_step_is_rejected_if_no_other_trace_moves(self):
        bank = np.zeros((8, 5))
        bank[1:, 0] = 0.4
        np.testing.assert_array_equal(
            blend_changes(bank, 0.15, 0, primary=0, step_trim=0.25), 0
        )
