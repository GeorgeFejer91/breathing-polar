import unittest

import numpy as np
from benchmark_chest_array import (
    half_packet_proxy,
    hold_challenge,
    paired_depth_correlations,
    polar_rate_grid,
    terminal_hold_challenge,
    timing_adjustments,
)


class ChestArrayTimingTests(unittest.TestCase):
    def test_200_hz_releases_only_available_120_ms_at_both_source_rates(self):
        for hz in (500, 1000):
            source = np.arange(hz, dtype=float)[:, None]
            clock = np.arange(10) / 10
            ticks, held, (stamps, packets) = polar_rate_grid(
                source, hz, clock, packet_samples=36, quantized=False, native_hz=200
            )
            expected = (np.ceil(np.arange(13, 37) * hz / 200) - 1).mean()
            self.assertAlmostEqual(packets[0, 0], expected)
            self.assertAlmostEqual(stamps[0], (36 * hz / 200 - 1) / hz)
            self.assertEqual(ticks[0], 0.2)
            self.assertEqual(held[0, 0], packets[0, 0])
            changed = source.copy()
            changed[round(0.36 * hz) :] = -999
            _, _, (_, changed_packets) = polar_rate_grid(
                changed, hz, clock, packet_samples=36, quantized=False, native_hz=200
            )
            np.testing.assert_array_equal(changed_packets[:2], packets[:2])

    def test_half_packet_proxy_discards_a_nonadvancing_backdated_midpoint(self):
        times = np.r_[np.arange(36) / 100, 0.17 + np.arange(36) / 100]
        xyz = np.repeat(np.arange(72)[:, None], 3, axis=1)
        ends, means = half_packet_proxy(times, xyz, 100)
        np.testing.assert_allclose(ends, [0.17, 0.35, 0.52])
        np.testing.assert_allclose(means[:, 0], np.array([11.5, 29.5, 65.5]) / 1000)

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

    def test_terminal_averages_share_packet_release_times_at_200_hz(self):
        source = np.arange(600, dtype=float)[:, None]
        clock = np.arange(1, 13) / 10 - 1 / 500
        stamps = []
        for milliseconds, count in ((30, 6), (60, 12), (120, 24), (180, 36)):
            _, _, (times, packets) = polar_rate_grid(
                source,
                500,
                clock,
                packet_samples=36,
                quantized=False,
                native_hz=200,
                average_ms=milliseconds,
            )
            stamps.append(times)
            expected = (np.ceil(np.arange(37 - count, 37) * 2.5) - 1).mean()
            self.assertAlmostEqual(packets[0, 0], expected)
        for times in stamps[1:]:
            np.testing.assert_array_equal(times, stamps[0])

    def test_terminal_averages_preserve_both_over_range_holds_and_steps(self):
        for average, variants in terminal_hold_challenge().items():
            for name, result in variants.items():
                with self.subTest(average=average, method=name):
                    self.assertLess(result["max_late_hold_error"], 0.03)
                    self.assertGreater(result["minimum_adjustment_gain"], 0.90)

    def test_depth_agreement_compares_the_same_belt_turns_and_preserves_sign(self):
        extrema = [-0.3, 0.6, -0.2, 0.9, -0.4, 0.7, -0.1, 1.0, -0.35, 0.5, -0.2]
        ends = 20 * np.arange(len(extrema))
        reference = np.interp(np.arange(ends[-1] + 1), ends, extrema)
        np.testing.assert_allclose(
            paired_depth_correlations(reference, 0.5 * reference + 0.4),
            [1, 1],
        )
        np.testing.assert_allclose(
            paired_depth_correlations(reference, -0.5 * reference + 0.4),
            [-1, -1],
        )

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
