import unittest

import numpy as np
from benchmark_straight_back_drive import LINEAR, estimate, fit, step_challenge


class StraightBackDriveTests(unittest.TestCase):
    def test_intermediate_reduction_keeps_more_of_each_small_reversal(self):
        middle = step_challenge(LINEAR["1.5:1"], 0.1)
        reduced = step_challenge(LINEAR["2:1"], 0.1)
        self.assertGreater(
            min(r["retained"] for r in middle), max(r["retained"] for r in reduced)
        )
        self.assertEqual(
            {(r["center_mm"], r["direction"]) for r in middle},
            {(center, direction) for center in (-12, 0, 12) for direction in (-1, 1)},
        )
        self.assertLess(max(r["last_second_range_mm"] for r in middle), 1e-10)

    def test_range_and_readability_are_independent(self):
        time = np.linspace(0, 8 * np.pi, 1000)
        record = {"setup": 0.9 * np.sin(time), "maximum": 28.0}
        self.assertLess(fit(LINEAR["1:1"], record)["travel_margin_mm"], 0)
        self.assertFalse(fit(LINEAR["2:1"], record)["readable"])
        self.assertAlmostEqual(fit(LINEAR["1.5:1"], record)["travel_margin_mm"], 4 / 3)

    def test_decoded_signal_preserves_different_held_levels_beyond_setup(self):
        tape = np.repeat([-9.0, 4, 14, -12], 200)
        output = estimate(LINEAR["1.5:1"], tape, 4, play=0)
        for i, wanted in enumerate((-9, 4, 14, -12)):
            tail = output[200 * i + 150 : 200 * (i + 1)]
            np.testing.assert_allclose(tail, wanted, atol=0.025)
        np.testing.assert_array_equal(
            output[:700], estimate(LINEAR["1.5:1"], tape[:700], 4, play=0)
        )
