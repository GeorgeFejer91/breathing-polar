import unittest

import numpy as np
from benchmark_lower_site_pilot_replay import paced_sign_marks, replay_steps
from polar_packet_readout import LOWER_SITE_MODE, Packet, packet_readouts
from polar_voluntary_tracker import ThreeLevelCalibration


def gravity(angle):
    a = np.broadcast_to(np.asarray(angle, dtype=float), (36,))
    return 1000 * np.column_stack((np.sin(a), np.zeros_like(a), np.cos(a)))


class LowerSitePilotReplayTests(unittest.TestCase):
    def test_setup_marks_cannot_use_packets_from_later_trials(self):
        time = np.arange(60) * 0.36
        packets = [
            Packet(i + 1, stamp, gravity(np.sin(2 * np.pi * stamp / 10)))
            for i, stamp in enumerate(time)
        ]
        low, high = paced_sign_marks(packets, 0)
        packets[-1] = Packet(999, time[-1], gravity(3.0))
        low_again, high_again = paced_sign_marks(packets, 0)
        np.testing.assert_array_equal(low, low_again)
        np.testing.assert_array_equal(high, high_again)
        self.assertLess(float(np.median(low[:, 0])), 0)
        self.assertGreater(float(np.median(high[:, 0])), 0)

    def test_replay_never_uses_a_future_packet_and_marks_loss(self):
        model = ThreeLevelCalibration((0, 0, 1), (1, 0, 0), -0.05, 0.05)
        scales = {"60": model, "120": model}
        packets = [
            Packet((i + 1) * 360_000_000, i * 0.36, gravity(angle))
            for i, angle in enumerate((0.05, 0.08, 0.12, -0.10))
        ]
        ticks = np.array([0.3, 0.4, 0.8, 1.0, 1.1, 2.0])
        a = np.array(
            list(
                replay_steps(
                    packets, ticks, packet_readouts(scales, 100, LOWER_SITE_MODE)
                )
            ),
            dtype=float,
        )
        b = np.array(
            list(
                replay_steps(
                    packets[:-1],
                    ticks[:4],
                    packet_readouts(scales, 100, LOWER_SITE_MODE),
                )
            ),
            dtype=float,
        )
        np.testing.assert_allclose(a[:4], b, equal_nan=True)
        self.assertTrue(np.isnan(a[0]).all())
        self.assertTrue(np.isfinite(a[1:-1]).all())
        self.assertTrue(np.isnan(a[-1]).all())
        self.assertGreater(a[2, 0], 1)


if __name__ == "__main__":
    unittest.main()
