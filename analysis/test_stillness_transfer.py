import unittest

import numpy as np
from benchmark_stillness_transfer import (
    align_reference,
    frozen_levels,
    trailing_acceleration,
)


class StillnessTransferTest(unittest.TestCase):
    def test_acceleration_average_never_reads_a_future_row_or_bridges_a_gap(self):
        stamps = np.rint(np.arange(256) * 1000 / 256).astype(int)
        ticks = np.arange(200, 900, 100)
        acceleration = np.tile([0.0, 0.0, 1000.0], (len(stamps), 1))
        keep = (stamps < 500) | (stamps >= 590)
        expected = trailing_acceleration(stamps[keep], acceleration[keep], ticks)
        changed = acceleration.copy()
        changed[stamps > 700, 0] = 100
        rebuilt = trailing_acceleration(stamps[keep], changed[keep], ticks)
        np.testing.assert_array_equal(expected[ticks <= 700], rebuilt[ticks <= 700])
        self.assertTrue(np.isnan(expected[ticks == 600]).all())
        np.testing.assert_allclose(expected[-1], [0, 0, 1000])
        self.assertGreater(rebuilt[-1, 0], 0)

    def test_belt_rails_and_timestamp_gaps_are_missing_for_scoring(self):
        reference = align_reference(
            np.array([0, 40, 80, 120, 400, 440]),
            np.array([400, 440, 1023, 500, 300, 340]),
            np.array([20, 40, 60, 80, 140, 420]),
        )
        np.testing.assert_allclose(reference, [420, 440, np.nan, np.nan, np.nan, 320])

    def test_frozen_axis_keeps_a_held_level_beyond_the_setup(self):
        time = np.arange(600) / 10
        breathing = 0.015 * np.sin(2 * np.pi * 0.25 * time)
        sway = 0.05 * np.sin(2 * np.pi * 0.05 * time)
        source = np.vstack(
            (
                np.column_stack((breathing, sway, np.ones(len(time)))),
                np.repeat([[0.075, 0.12, 1], [-0.06, -0.12, 1]], 40, axis=0),
            )
        )
        setup = np.arange(len(source)) < len(time)
        outputs = frozen_levels(source, setup, np.array([1.0, 0.0, 0.0]))
        for curve in outputs.T:
            self.assertTrue(np.isnan(curve[setup]).all())
            self.assertGreater(abs(curve[600]), 0.5)
            self.assertGreater(abs(curve[640]), 0.5)
            self.assertLess(curve[600] * curve[640], 0)
            np.testing.assert_allclose(curve[600:640], curve[600])
            np.testing.assert_allclose(curve[640:680], curve[640])

        # A pure breathing-direction change should survive the sway screen.
        source[600:, 1] = 0
        contrast = frozen_levels(source, setup, np.array([1.0, 0.0, 0.0]))[:, -1]
        self.assertGreater(contrast[600], 0.5)
        self.assertLess(contrast[640], -0.5)


if __name__ == "__main__":
    unittest.main()
