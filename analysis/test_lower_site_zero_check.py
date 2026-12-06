import unittest

import numpy as np
from benchmark_lower_site_zero_check import Marks, capture_mark, offsets, simulation


class LowerSiteZeroCheckTests(unittest.TestCase):
    def test_only_completed_polar_samples_can_set_the_anchor(self):
        time = np.arange(201) / 10
        trace = 0.6 - 0.3 * np.cos(2 * np.pi * (time - 1) / 4)
        first = capture_mark(time, trace, start=0, stop=10, tracking_start=11)
        trace[time >= 10] += 5.0
        second = capture_mark(time, trace, start=0, stop=10, tracking_start=11)
        self.assertEqual(first, second)
        self.assertIsNotNone(first.repeated)
        self.assertIsNone(
            capture_mark(time, trace, start=0, stop=10, tracking_start=9.9)
        )

    def test_a_missing_capture_cannot_reset_an_existing_scale(self):
        time = np.arange(101) / 10
        trace = np.sin(time)
        trace[38] = np.nan
        self.assertIsNone(
            capture_mark(time, trace, start=0, stop=10, tracking_start=10)
        )
        np.testing.assert_array_equal(offsets(Marks(0.5, 0.1, 0.11), None), np.zeros(4))

    def test_repeat_gate_rejects_a_disagreeing_second_minimum_and_preserves_depth(self):
        setup = Marks(0.5, 0.10, 0.10)
        clean = offsets(setup, Marks(0.7, 0.30, 0.30))
        discordant = offsets(setup, Marks(0.7, 0.49, None))
        np.testing.assert_allclose(clean, [0.0, -0.2, -0.2, -0.2])
        self.assertAlmostEqual(discordant[2], -0.39)
        self.assertEqual(discordant[3], 0.0)
        held = np.repeat([-0.5, 1.4, 1.52], 40)[:, None] + 0.2 + clean[None, :]
        self.assertAlmostEqual(float(np.ptp(held[:40, 3])), 0.0)
        self.assertAlmostEqual(float(held[80, 3] - held[40, 3]), 0.12)
        self.assertLess(float(held[0, 3]), 0.0)
        self.assertGreater(float(held[-1, 3]), 1.0)

    def test_simulation_distinguishes_one_inconsistent_breath_from_a_repeated_error(
        self,
    ):
        cases = simulation()
        inconsistent = cases["no sensor shift and the last low was 0.18 higher"]
        repeat_error = cases[
            "sensor shift and all breathing levels 0.18 higher during the check"
        ]
        self.assertAlmostEqual(inconsistent["one low"]["hold_mae"], 0.18)
        self.assertAlmostEqual(inconsistent["two agreeing lows"]["hold_mae"], 0.0)
        self.assertAlmostEqual(repeat_error["two agreeing lows"]["hold_mae"], 0.18)


if __name__ == "__main__":
    unittest.main()
