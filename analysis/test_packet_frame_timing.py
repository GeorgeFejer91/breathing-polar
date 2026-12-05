import unittest

import numpy as np
from benchmark_linkage_packets import NS, simulated_packets
from benchmark_packet_frame_timing import DISPLAY_HZ, displays, scheduling_delay
from benchmark_straight_back_packets import TRANSITION, score_transport


class PacketFrameTimingTest(unittest.TestCase):
    def test_packets_appear_only_on_frames_after_their_inference_time(self):
        calibration, sensor_ns, packets = simulated_packets(
            np.ones(150), np.array([-4, 0, 4]), 200, 36, 0
        )
        frames = np.arange(100) / DISPLAY_HZ
        receipts = sensor_ns[:2] / NS
        visible = displays(
            calibration, 200, sensor_ns[:2] + NS, receipts, packets[:2], frames
        )
        np.testing.assert_array_equal(np.isfinite(visible).argmax(axis=0), [27, 23, 22])
        self.assertTrue(np.allclose(visible[40], visible[41]))
        self.assertTrue(np.isnan(visible[-1]).all())
        self.assertAlmostEqual(visible[40, 0], visible[40, 2])

    def test_reversal_requires_same_sustained_duration_on_either_display_clock(self):
        for hz in (10, DISPLAY_HZ):
            clock = TRANSITION - 1 + np.arange(4 * hz) / hz
            held = np.zeros(len(clock))
            moved = held.copy()
            moved[hz : hz + hz // 5] = 0.6
            brief = score_transport(clock, moved, held, 1, update_hz=hz)
            self.assertIsNone(brief["response_s"])
            moved[hz:] = 0.6
            lasting = score_transport(clock, moved, held, 1, update_hz=hz)
            self.assertAlmostEqual(lasting["response_s"], 0.20)
            self.assertFalse(lasting["false_early"])

    def test_next_frame_shows_smallest_scheduling_delay(self):
        delays = scheduling_delay()
        self.assertLess(delays["next frame"]["median_ms"], delays["50 Hz"]["median_ms"])
        self.assertLess(delays["50 Hz"]["median_ms"], delays["10 Hz"]["median_ms"])
        self.assertLess(delays["next frame"]["p95_ms"], 1000 / DISPLAY_HZ)


if __name__ == "__main__":
    unittest.main()
