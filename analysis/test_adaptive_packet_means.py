import unittest

import numpy as np
from benchmark_adaptive_packet_means import adaptive_trace, blend, signed_motion
from benchmark_linkage_packets import NS, simulated_packets


class AdaptivePacketMeansTest(unittest.TestCase):
    def test_motion_requires_two_agreeing_steps_within_the_packet(self):
        readings = np.array(
            [[0, 0.04, 0.05], [0, -0.02, -0.06], [0, 0.04, 0], [1, 1, 1.1]]
        )
        np.testing.assert_allclose(
            signed_motion(readings), [0.01, -0.02, 0, 0], atol=1e-12
        )

    def test_blend_holds_levels_beyond_setup_and_stays_between_the_averages(self):
        short = np.array([-0.5, 1.9, 0.9, 0.6])
        long = np.array([-0.5, 1.9, 0.7, 0.8])
        motion = np.array([0, 0, 0.02, -0.02])
        nominal = blend(short, long, motion, 0.02)
        uncertain = blend(short, long, motion, 0.06)
        np.testing.assert_allclose(nominal, [-0.5, 1.9, 0.8, 0.7])
        np.testing.assert_allclose(uncertain, [-0.5, 1.9, 0.75, 0.75])

    def test_confirmed_outputs_are_unchanged_when_later_packets_are_removed(self):
        rate = 200
        setup = np.array([-4, 0, 4])
        calibration, stamps, packets = simulated_packets(
            4 * np.sin(np.arange(600) / 17), setup, rate, 36, 0
        )
        stamps = np.delete(stamps, 5) + NS
        packets = np.delete(packets, 5, axis=0)
        receipts = stamps / NS - 1
        ticks = np.arange(600) / 100
        full = adaptive_trace(calibration, rate, stamps, receipts, packets, ticks)
        prefix = adaptive_trace(
            calibration, rate, stamps[:9], receipts[:9], packets[:9], ticks
        )
        before_cut = ticks < receipts[9]
        for name, levels in full.items():
            np.testing.assert_array_equal(levels[before_cut], prefix[name][before_cut])
            self.assertTrue(
                np.isnan(levels[(ticks >= receipts[5]) & (ticks < receipts[6])]).all()
            )
