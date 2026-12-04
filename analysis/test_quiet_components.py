import unittest

import numpy as np
from benchmark_quiet_components import (
    contributions,
    decompose,
    direct_trace,
    inherited_timing,
    width,
)
from polar_repeat_setup import DELAYS, lag_deltas


class QuietComponentsTest(unittest.TestCase):
    def test_direct_trace_retains_polarity_anchor_offset_and_unrounded_range(self):
        time = 0.009231 + np.arange(40) / 10
        direct = np.linspace(-1.71329, 1.41523, 40)
        parts = np.column_stack((direct, np.cos(time), np.sin(time)))
        full = parts.sum(axis=1) + 0.37891
        trace = direct_trace(full, parts, time, time.round(4))
        np.testing.assert_array_equal(trace["direct"], (direct + 0.37891).round(4))
        self.assertAlmostEqual(trace["spread"], width(direct), places=11)
        self.assertNotEqual(trace["spread"], width(trace["direct"]))
        with self.assertRaisesRegex(ValueError, "timestamps"):
            direct_trace(full, parts, time, (time + 0.1).round(4))

    def test_components_reconstruct_frozen_readout_and_rotate_with_basis(self):
        rng = np.random.default_rng(42)
        point = rng.normal(size=(40, 2))
        history = lag_deltas(point)
        d = np.array([1.0, -0.7])
        taps = rng.normal(size=(len(DELAYS), 2))
        gain = 1.37
        part, basis = decompose(point, history, d, taps, gain)
        np.testing.assert_allclose(
            part.sum(axis=1), gain * (point @ d + history @ taps.ravel()), atol=1e-12
        )
        np.testing.assert_allclose(basis.T @ basis, np.eye(2), atol=1e-12)
        rot = np.array([[0.0, -1.0], [1.0, 0.0]])
        rotated, _ = decompose(
            point @ rot, lag_deltas(point @ rot), d @ rot, taps @ rot, gain
        )
        np.testing.assert_allclose(rotated, part, atol=1e-12)

    def test_tied_quantiles_add_and_negative_credit_is_preserved(self):
        # Both ends have repeated totals but different components. The answer
        # must not depend on acquisition order among ticks with equal levels.
        parts = np.repeat(
            np.array([[0.0, 0.0], [2.0, -2.0], [6.0, -2.0], [4.0, 0.0]]), 10, axis=0
        )
        np.testing.assert_array_equal(contributions(parts), [4.0, 0.0])
        np.testing.assert_array_equal(contributions(parts[::-1]), [4.0, 0.0])
        x = np.arange(40.0) / 10
        signed = contributions(np.column_stack((2 * x, -x)))
        np.testing.assert_allclose(signed, [2 * width(x), -width(x)])
        self.assertAlmostEqual(signed.sum(), width(x))

    def test_prewindow_memory_has_exact_two_second_support(self):
        ramp = np.linspace(0, 1.3, 30)
        previous = np.column_stack((ramp, 2 * ramp))
        steady = np.tile(previous[-1], (40, 1))
        taps = np.arange(1, 11).reshape(-1, 2) / 9.0
        history = lag_deltas(np.vstack((previous, steady)))[-40:]
        carried = inherited_timing(steady, history, taps)
        np.testing.assert_allclose(carried, history @ taps.ravel(), atol=1e-12)
        np.testing.assert_array_equal(carried[max(DELAYS) :], 0.0)
        # If all pre-window samples already have the first value, all response
        # to later movement is attributable to positions inside the window.
        moving = steady + np.arange(40)[:, None] * [0.01, -0.02]
        history = lag_deltas(np.vstack((np.tile(moving[0], (30, 1)), moving)))[-40:]
        np.testing.assert_allclose(
            inherited_timing(moving, history, taps), 0.0, atol=1e-12
        )
        self.assertGreater(abs(history @ taps.ravel()).max(), 0.05)


if __name__ == "__main__":
    unittest.main()
