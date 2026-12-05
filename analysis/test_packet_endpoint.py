import unittest

import numpy as np
from benchmark_packet_endpoint import terminal_estimates, terminal_trace
from benchmark_linkage_packets import NS, replay_packets, simulated_packets


class PacketEndpointTest(unittest.TestCase):
    def test_constant_heights_and_linear_endpoint_are_preserved(self):
        rows = np.array([3.0, -70.0, 1000.0]) + np.arange(36)[:, None] * [4, -2, 0]
        fixed = np.repeat(rows[-1][None], 36, axis=0)
        measures = terminal_estimates(np.stack((rows, fixed)), 200)
        for value in measures.values():
            np.testing.assert_allclose(value[1], fixed[-1], atol=1e-10)
        np.testing.assert_allclose(measures["endpoint line 60 ms"][0], rows[-1])
        self.assertLess(measures["mean 30 ms"][0, 0], measures["ramp 30 ms"][0, 0])

    def test_baseline_matches_live_cadence_and_future_packets_change_nothing_earlier(
        self,
    ):
        rate = 200
        anchors = np.array([-4, 0, 4])
        calibration, stamps, packets = simulated_packets(
            4 * np.sin(np.arange(600) / 17), anchors, rate, 36, 0
        )
        stamps += NS
        packets = np.delete(packets, 5, axis=0)
        stamps = np.delete(stamps, 5)
        arrivals = stamps / NS - 1
        ticks = np.arange(361) / 100
        expected = replay_packets(
            calibration, rate, stamps, arrivals, packets, ticks, modes=("last 30 ms",)
        )[:, 0]
        result = terminal_trace(calibration, rate, stamps, arrivals, packets, ticks)
        np.testing.assert_allclose(result["mean 30 ms"], expected, atol=1e-12)
        cutoff = arrivals[9]
        limited = terminal_trace(
            calibration, rate, stamps[:9], arrivals[:9], packets[:9], ticks
        )
        for name, levels in result.items():
            np.testing.assert_array_equal(
                levels[ticks < cutoff], limited[name][ticks < cutoff]
            )
