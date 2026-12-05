import unittest

import numpy as np
from benchmark_turn_displacement import (
    G,
    causal_correction,
    simulation,
    turn_displacement,
)


class TurnDisplacementTests(unittest.TestCase):
    def test_exact_linear_acceleration_with_constant_bias(self):
        time = np.linspace(0, 3, 301)
        acceleration = 0.02 * (1.5 - time)
        expected = 0.02 * 3**3 / 12
        for bias in (0.0, 0.996, 1.0, 1.007):
            estimate = turn_displacement(time, acceleration / G + bias, 0, 3)
            self.assertAlmostEqual(estimate, expected, places=12)
        self.assertIsNone(
            turn_displacement(time, acceleration / G, 0, 3, available=299)
        )
        keep = (time <= 1) | (time >= 1.4)
        self.assertIsNone(turn_displacement(time[keep], acceleration[keep] / G, 0, 3))

    def test_zero_displacement_in_rounded_slow_fixed_axis_case(self):
        cases = {case["move_s"]: case for case in simulation()}
        slow = cases[4]
        self.assertAlmostEqual(slow["unrounded_mm"], 5, places=1)
        self.assertEqual(slow["rounded_mm"], 0)
        self.assertGreater(cases[0.8]["rounded_mm"], 4.5)

    def test_confirmed_correction_is_causal_and_holds_its_offset(self):
        native = np.arange(600) / 100
        release = native[35::36]
        clock = native[::10]
        direct = np.interp(clock, (0, 1.2, 2.4, 3.6, 4.8, 6), (0, 1, 0, 1, 0.3, 0.3))
        radial = np.ones(len(native))
        full, updates = causal_correction(
            clock, direct, native, radial, release, [0], 200, 0.10
        )
        self.assertGreaterEqual(updates, 2)
        cutoff = 43
        prefix, _ = causal_correction(
            clock[:cutoff], direct[:cutoff], native, radial, release, [0], 200, 0.10
        )
        np.testing.assert_array_equal(prefix, full[:cutoff])
        self.assertEqual(np.ptp(full[48:]), 0)


if __name__ == "__main__":
    unittest.main()
