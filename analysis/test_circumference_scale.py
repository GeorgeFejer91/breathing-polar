import unittest

import numpy as np

from benchmark_circumference_scale import (
    cycle_setup_scale,
    readouts,
    shared_multiplier_possible,
)
from benchmark_linkage_headroom import Drive


class CircumferenceScaleTest(unittest.TestCase):
    def test_scale_ignores_initial_rest_offset(self):
        time = np.arange(2000) / 100
        trace = np.sin(time * np.pi / 2)
        size, cycles = cycle_setup_scale(time, trace)
        shifted_size, shifted_cycles = cycle_setup_scale(time, trace + 30)
        self.assertGreaterEqual(cycles, 3)
        self.assertEqual(cycles, shifted_cycles)
        self.assertAlmostEqual(size, shifted_size)

    def test_incomplete_cycles_fall_back_to_the_recorded_span(self):
        time = np.arange(100) / 100
        size, cycles = cycle_setup_scale(time, time)
        self.assertEqual(cycles, 0)
        self.assertAlmostEqual(size, 0.891)

    def test_multiplier_must_fit_both_rises_and_falls_in_every_style(self):
        self.assertTrue(shared_multiplier_possible([0.6, 0.7, 0.8]))
        self.assertFalse(shared_multiplier_possible([0.45, 0.75, 0.9]))
        self.assertFalse(shared_multiplier_possible([0.0, 0.9]))

    def test_leads_stay_at_the_measured_level_through_steady_holds(self):
        drive = Drive(2, 2, 0, -2.5, 20)
        tape = np.repeat([0.0, 12.0, -9.0], 400)
        signals = readouts(drive, tape)
        for mode in ("180 ms half lead", "180 ms linear lead"):
            for plateau in (slice(436, 800), slice(836, 1200)):
                np.testing.assert_array_equal(
                    signals[mode][plateau], signals["180 ms"][plateau]
                )
                self.assertEqual(np.ptp(signals[mode][plateau]), 0)
