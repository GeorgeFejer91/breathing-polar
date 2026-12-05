import unittest

import numpy as np
from benchmark_packet_kalman import emitted_levels, tail_variance


class PacketKalmanTests(unittest.TestCase):
    def test_only_completed_packets_influence_the_output(self):
        packet = np.array([0.00, 0.33, 0.72, 1.03, 1.39, 2.8, 3.11])
        values = np.array([0.4, 0.5, 0.8, 0.7, 0.2, 1.4, 1.2])
        noise = np.array([0.8, 0.5, 1.0, 6.0, 2.0, 1.5, 1.0])
        clock = np.arange(33) / 10
        prefix = clock < packet[5]
        earlier = emitted_levels(packet[:5], values[:5], noise[:5], clock[prefix])
        full = emitted_levels(packet, values, noise, clock)
        np.testing.assert_array_equal(earlier, full[prefix])
        stale = (clock > packet[4] + 0.75) & (clock < packet[5])
        self.assertTrue(np.all(np.isnan(full[stale])))
        np.testing.assert_array_equal(full[clock == 2.8], 1.4)

    def test_steady_readout_keeps_levels_outside_setup(self):
        packet = np.arange(35) * 0.36
        clock = np.arange(120) / 10
        for target in (-1.9, 0.3, 2.7):
            wave = emitted_levels(
                packet, np.full(len(packet), target), np.ones(len(packet)), clock
            )
            np.testing.assert_array_equal(wave, target)

    def test_packet_noise_does_not_count_a_linear_rise_as_error(self):
        x = np.arange(12.0)
        samples = np.stack((10 + 3 * x, 20 - 5 * x))
        np.testing.assert_array_equal(tail_variance(samples), 0)
        samples[0, 4] += 5.0
        self.assertGreater(tail_variance(samples)[0], 0)


if __name__ == "__main__":
    unittest.main()
