import unittest

import numpy as np
from benchmark_chest_array import hold_challenge, polar_rate_grid, timing_adjustments


class ChestArrayTimingTests(unittest.TestCase):
    def test_grid_reads_the_last_twelve_samples_of_only_complete_packets(self):
        source = np.arange(600, dtype=float)[:, None] / 5
        inference_ticks = (np.arange(1, 13) * 50 - 1) / 500
        clock, levels, (stamps, packets) = polar_rate_grid(
            source, 500, inference_ticks, packet_samples=36, quantized=False
        )
        self.assertAlmostEqual(clock[0], 0.398)
        self.assertAlmostEqual(stamps[0], 0.358)
        self.assertAlmostEqual(packets[0, 0], np.mean(source[124:180:5]))
        np.testing.assert_array_equal(levels[:3], np.repeat(packets[:1], 3, axis=0))
        changed = source.copy()
        changed[360:] += 1000
        cutoff = inference_ticks < 0.718
        _, perturbed, _ = polar_rate_grid(
            changed, 500, inference_ticks[cutoff], packet_samples=36, quantized=False
        )
        np.testing.assert_array_equal(perturbed, levels[: len(perturbed)])

    def test_timing_lead_stops_after_a_repeated_level_or_input_gap(self):
        stamps = np.array([0, 0.36, 0.72, 1.08, 3.0, 3.36, 3.72])
        values = np.array([0.3, 0.8, 1.7, 1.7, -0.5, -0.5, -0.5])[:, None]
        clock = np.array([-0.1, 0.76, 1.09, 1.35, 2.0, 3.02, 3.45])
        for setting, correction in timing_adjustments(clock, stamps, values):
            with self.subTest(setting=setting):
                self.assertTrue(np.isnan(correction[[0, 4]]).all())
                self.assertGreater(correction[1, 0], 0.0)
                np.testing.assert_array_equal(correction[[2, 3, 5, 6], 0], 0)
                shorter = dict(timing_adjustments(clock[:4], stamps[:4], values[:4]))
                np.testing.assert_array_equal(correction[:4], shorter[setting])

    def test_limit_reduces_entry_error_without_changing_settled_holds(self):
        challenge = hold_challenge()
        limit = challenge[str((3, 0.2, 0.25))]
        self.assertLess(
            limit["max_error_first_second_of_hold"],
            challenge["no lead"]["max_error_first_second_of_hold"],
        )
        self.assertLess(limit["max_error_after_first_second_of_hold"], 0.01)
