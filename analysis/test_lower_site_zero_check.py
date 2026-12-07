import unittest

import numpy as np
from benchmark_lower_site_zero_check import (
    NAMES,
    Marks,
    capture_mark,
    offsets,
    simulation,
)


class LowerSiteZeroCheckTests(unittest.TestCase):
    def test_only_completed_polar_samples_can_set_the_anchor(self):
        time = np.arange(201) / 10
        trace = 0.6 - 0.3 * np.cos(2 * np.pi * (time - 1) / 4)
        first = capture_mark(time, trace, start=0, stop=10, tracking_start=11)
        trace[time >= 10] += 5.0
        second = capture_mark(time, trace, start=0, stop=10, tracking_start=11)
        self.assertEqual(first, second)
        self.assertIsNotNone(first.repeated)
        self.assertIsNotNone(first.cycle)
        self.assertGreater(first.cycle[1], max(first.cycle[0], first.cycle[2]))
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
        np.testing.assert_array_equal(
            offsets(Marks(0.5, 0.1, 0.11), None), np.zeros(len(NAMES))
        )

    def test_repeat_gate_rejects_a_disagreeing_second_minimum_and_preserves_depth(self):
        setup = Marks(0.5, 0.10, 0.10)
        clean = offsets(setup, Marks(0.7, 0.30, 0.30))
        discordant = offsets(setup, Marks(0.7, 0.49, None))
        np.testing.assert_allclose(clean[:4], [0.0, -0.2, -0.2, -0.2])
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
        transient = cases["no sensor shift and the last full cycle was 0.18 higher"]
        self.assertAlmostEqual(transient["agreeing cycle landmarks"]["hold_mae"], 0.18)
        self.assertAlmostEqual(transient["two agreeing cycles"]["hold_mae"], 0.0)
        self.assertAlmostEqual(repeat_error["two agreeing cycles"]["hold_mae"], 0.18)

    def test_paired_check_rejects_a_change_in_breath_depth_only(self):
        pair = [NAMES.index("cycle midpoint"), NAMES.index("agreeing cycle landmarks")]
        setup = Marks(0.5, 0.20, 0.20, (0.20, 0.80, 0.20))
        displaced = Marks(0.75, 0.45, 0.45, (0.45, 1.05, 0.45))
        deeper = Marks(0.82, 0.45, 0.45, (0.45, 1.25, 0.45))
        np.testing.assert_allclose(offsets(setup, displaced)[pair], [-0.25, -0.25])
        np.testing.assert_allclose(offsets(setup, deeper)[pair], [-0.35, 0.0])

    def test_second_cycle_rejects_a_shift_only_supported_by_the_last_breath(self):
        earlier = (0.25, 0.75, 0.25)
        higher = (0.45, 0.95, 0.45)
        setup = Marks(0.50, 0.25, 0.25, earlier, (earlier, earlier))
        repeat = NAMES.index("two agreeing cycles")
        agreeing = Marks(0.70, 0.45, 0.45, higher, (higher, higher))
        self.assertAlmostEqual(offsets(setup, agreeing)[repeat], -0.20)
        changed = Marks(0.70, 0.45, 0.45, higher, ((0.25, 0.75, 0.45), higher))
        self.assertAlmostEqual(
            offsets(setup, changed)[NAMES.index("agreeing cycle landmarks")], -0.20
        )
        self.assertAlmostEqual(
            offsets(setup, changed)[NAMES.index("two-cycle mean midpoint")], -0.125
        )
        self.assertEqual(offsets(setup, changed)[repeat], 0.0)
        self.assertEqual(offsets(setup, Marks(0.70, 0.45, 0.45, higher))[repeat], 0.0)

    def test_prior_cycle_is_only_captured_when_both_intervals_have_one_peak(self):
        time = np.arange(201) / 10
        trace = 0.5 - 0.3 * np.cos(2 * np.pi * (time - 1) / 4)
        both = capture_mark(time, trace, start=0, stop=10, tracking_start=10)
        self.assertIsNotNone(both.cycle_pair)
        self.assertIsNotNone(both.cycle)
        last_only = capture_mark(time, trace, start=4, stop=10, tracking_start=10)
        self.assertIsNone(last_only.cycle_pair)
        self.assertIsNotNone(last_only.cycle)

    def test_cycle_requires_an_observed_peak_between_the_two_lows(self):
        time = np.arange(151) / 10
        trace = np.interp(time, [0, 3, 5, 7, 9, 12, 15], [1, 0, 1.3, 0.25, 1, 0, 1])
        capture = capture_mark(time, trace, start=0, stop=15, tracking_start=15)
        self.assertAlmostEqual(capture.cycle[1], 0.9625)
        no_complete_cycle = capture_mark(time, trace, start=0, stop=6, tracking_start=6)
        self.assertIsNone(no_complete_cycle.cycle)


if __name__ == "__main__":
    unittest.main()
