import unittest

import numpy as np
from benchmark_packet_location import (
    HUBER,
    MEAN,
    METHODS,
    RADIAL,
    SPATIAL,
    locations,
    readouts,
    simulated_steps,
    synthetic_inputs,
)
from benchmark_polar_only import align_packets
from reconstruct_pilot_feedback import PACKET_SAMPLES


class PacketLocationTests(unittest.TestCase):
    def test_exact_native_mean_packet_tail_and_incomplete_packet(self):
        rng = np.random.default_rng(413)
        stamps = np.arange(2 * PACKET_SAMPLES + 8) / 100
        raw = rng.integers(-1000, 1000, (len(stamps), 3))
        end, measures = locations(stamps, raw, 100)
        count = PACKET_SAMPLES * 2
        reference_end, reference = align_packets(stamps[:count], raw[:count], 100)
        np.testing.assert_array_equal(end, reference_end)
        np.testing.assert_array_equal(measures[MEAN], reference)
        before, partial = locations(stamps[: count - 1], raw[: count - 1], 100)
        np.testing.assert_array_equal(before, end[:1])
        altered = raw.copy()
        altered[:24] = 100000  # outside the most recent 120 ms
        _, changed = locations(stamps, altered, 100)
        for name in METHODS:
            np.testing.assert_array_equal(measures[name], changed[name])
            np.testing.assert_array_equal(measures[name][:1], partial[name])
        empty, missing = locations(stamps[:35], raw[:35], 100)
        self.assertEqual(len(empty), 0)
        self.assertTrue(all(v.shape == (0, 3) for v in missing.values()))

    def test_equal_norm_impulsive_rotation_is_visible_only_to_spatial_weights(self):
        stamps = np.arange(PACKET_SAMPLES) / 100
        raw = np.tile([0.0, 0.0, 1000.0], (len(stamps), 1))
        raw[-1] = [1000.0, 0.0, 0.0]
        _, values = locations(stamps, raw, 100)
        np.testing.assert_allclose(values[RADIAL], values[MEAN], atol=1e-14)
        self.assertGreater(np.linalg.norm(values[MEAN] - [0, 0, 1]), 0.10)
        for name in (HUBER, SPATIAL):
            self.assertLess(np.linalg.norm(values[name] - [0, 0, 1]), 0.001)
        rotation, _ = np.linalg.qr(np.random.default_rng(99).normal(size=(3, 3)))
        _, rotated = locations(stamps, raw @ rotation, 100)
        for name in METHODS:
            np.testing.assert_allclose(
                rotated[name], values[name] @ rotation, atol=1e-12
            )

    def test_end_to_end_cutoff_and_restart_after_missing_complete_packets(self):
        stamps, raw, args = synthetic_inputs()
        clock, range_period, rest, start = args
        packet, values = locations(stamps, raw, 100)
        full = readouts(packet, values, *args)
        # A partial in-flight packet cannot alter any prior inference tick.
        cutoff = 34.21
        ix = stamps <= cutoff
        received, prior = locations(stamps[ix], raw[ix], 100)
        earlier = readouts(
            received, prior, clock[clock <= cutoff], range_period, rest, start
        )
        keep = (packet < 38) | (packet >= 41)
        gapped = readouts(packet[keep], {k: v[keep] for k, v in values.items()}, *args)
        last, following = packet[packet < 38][-1], packet[packet >= 41][0]
        stale = (clock > last + 0.75) & (clock < following)
        first_valid = np.searchsorted(clock, following)
        self.assertGreater(int(stale.sum()), 12)
        for name in METHODS:
            np.testing.assert_allclose(
                earlier[name], full[name][clock <= cutoff], atol=1e-10, rtol=0
            )
            self.assertTrue(np.isnan(gapped[name][stale]).all())
            self.assertTrue(np.isfinite(gapped[name][first_valid]))
            self.assertTrue(np.isnan(full[name][clock < start + 20]).all())

    def test_signed_small_holds_outside_range_and_injected_impulses(self):
        scores = simulated_steps()
        for s in scores.values():
            self.assertGreater(s["small_rise_change"], 0.028)
            self.assertLess(s["small_fall_change"], -0.028)
            self.assertGreater(s["beyond_setup_high_low"][0], 1)
            self.assertLess(s["beyond_setup_high_low"][1], 0)
            self.assertLess(s["maximum_final_second_hold_width"], 0.001)
        for name in (HUBER, SPATIAL):
            self.assertLess(
                scores[name]["impulse_maximum_hold_error"],
                scores[MEAN]["impulse_maximum_hold_error"] / 50,
            )


if __name__ == "__main__":
    unittest.main()
