import unittest

import numpy as np
from benchmark_vibration_bands import features, matrices, packet_designs
from polar_vibration import VIBRATION_HZ, VIBRATION_PACKET_SAMPLES


class VibrationBandTests(unittest.TestCase):
    def test_quadrature_recovers_opposite_axis_delays_in_the_correct_band(self):
        phase = (
            2
            * np.pi
            * 6
            * np.arange(VIBRATION_PACKET_SAMPLES)
            / VIBRATION_PACKET_SAMPLES
        )
        x, y = 0.01 * np.sin(phase), 0.01 * np.cos(phase)
        zero = np.zeros_like(phase)
        raw = np.array([np.column_stack((x, sign * y, zero)) for sign in (-1, 1)])
        low, middle, high, highest, whole = matrices(raw, VIBRATION_HZ)
        middle_power = np.trace(middle[0]).real
        for other in (low, high, highest):
            self.assertLess(np.trace(other[0]).real, 0.02 * middle_power)
        values = features(middle, whole, "real + quadrature")
        self.assertAlmostEqual(values[0, 0], values[1, 0])
        self.assertAlmostEqual(values[0, 6], -values[1, 6])
        self.assertGreater(abs(values[0, 6]), 0.9)

    def test_packet_designs_are_causal_and_start_fresh_after_gaps(self):
        stamps = np.array([0, 0.36, 0.72, 4.0, 4.36])
        raw = np.random.default_rng(42).normal(
            0, 0.01, (len(stamps), VIBRATION_PACKET_SAMPLES, 3)
        )
        all_packets = packet_designs(stamps, raw, VIBRATION_HZ)
        prefix = packet_designs(stamps[:3], raw[:3], VIBRATION_HZ)
        after_gap = packet_designs(stamps[3:], raw[3:], VIBRATION_HZ)
        for recipe, features_at_packet in all_packets.items():
            np.testing.assert_array_equal(features_at_packet[:3], prefix[recipe])
            np.testing.assert_allclose(
                features_at_packet[3:], after_gap[recipe], atol=1e-12, rtol=0
            )


if __name__ == "__main__":
    unittest.main()
