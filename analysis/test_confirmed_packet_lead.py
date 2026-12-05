import unittest

import numpy as np
from benchmark_confirmed_packet_lead import packet_speeds, replay_confirmed_motion
from benchmark_linkage_packets import NS, simulated_packets


class LinearCalibration:
    def levels(self, xyz):
        return xyz[..., 0]


class ConfirmedPacketLeadTests(unittest.TestCase):
    def test_motion_needs_agreement_with_recent_samples_and_contiguous_packets(self):
        xyz = np.zeros((6, 36, 3))
        xyz[:, :, 0] = [np.linspace(i, i + 0.6, 36) for i in range(6)]
        xyz[3, :, 0] = np.linspace(3.2, 2.8, 36)
        xyz[5, :, 0] = 4.8
        stamps = np.array([1, 2, 3, 4, 6, 7]) * 180_000_000
        slope = packet_speeds(LinearCalibration(), 200, stamps, xyz, 90)
        self.assertEqual(slope[0], 0)
        self.assertGreater(slope[1], 0)
        self.assertGreater(slope[2], 0)
        self.assertEqual(slope[3], 0)
        self.assertEqual(slope[4], 0)
        self.assertEqual(slope[5], 0)

    def test_projection_stays_fixed_until_another_packet_and_clears_on_hold(self):
        travel = np.r_[np.linspace(0, 3, 180), np.full(360, 3)]
        calibration, clock_ns, packets = simulated_packets(
            travel, (-1, 0, 1), 200, 36, 0
        )
        keep = (clock_ns / NS < 1.8) | (clock_ns / NS >= 3.2)
        clock_ns, packets = clock_ns[keep], packets[keep]
        ticks = np.arange(540) / 100
        output = replay_confirmed_motion(
            calibration, 200, clock_ns + NS, clock_ns / NS, packets, ticks
        )
        knot = (ticks >= 1.84) & (ticks < 2.10)
        self.assertTrue(np.all(output[knot, -1] > output[knot, 2]))
        self.assertLess(float(np.ptp(output[knot, -1])), 1e-10)
        self.assertTrue(np.isnan(output[(ticks > 2.6) & (ticks < 3.2)]).all())
        np.testing.assert_array_equal(output[ticks > 4.3, -1], output[ticks > 4.3, 2])
        self.assertGreater(float(output[-1, -1]), 1.9)


if __name__ == "__main__":
    unittest.main()
