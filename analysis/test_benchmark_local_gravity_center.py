import unittest

import numpy as np
from benchmark_local_gravity_center import packet_centers, tangent_offsets


def arc(start, stop, count):
    angle = np.linspace(start, stop, count)
    return np.column_stack((np.sin(angle), np.zeros(count), np.cos(angle)))


class LocalGravityCenterTest(unittest.TestCase):
    def test_curved_known_gravity_can_recover_a_constant_tangent_shift(self):
        gravity = arc(-0.2, 0.2, 96)
        _, tangent = tangent_offsets(gravity[None] + [0.018, 0, 0], 1, 0.001)
        self.assertAlmostEqual(tangent[0, 0], 0.018, delta=0.001)
        np.testing.assert_allclose(
            tangent_offsets(gravity[None], 1, 0.001)[1], 0, atol=1e-12
        )

    def test_completed_packet_prefix_gap_and_steady_latch(self):
        span = np.r_[arc(-0.18, 0.12, 72), np.repeat(arc(0.12, 0.12, 1), 288, axis=0)]
        shifted = (span + [0.018, 0, 0]).reshape(-1, 36, 3)
        count = len(shifted)
        time = np.arange(count + 2) * 0.36
        time[-2:] += 1
        all_packets = np.concatenate((shifted, shifted[-2:]))
        full = packet_centers(time, all_packets, 1.0, 1, 0.001, 0.0)
        np.testing.assert_array_equal(
            full[:count], packet_centers(time[:count], shifted, 1.0, 1, 0.001, 0.0)
        )
        self.assertGreater(abs(full[count - 1, 0]), 0.01)
        np.testing.assert_array_equal(
            full[2:count], np.broadcast_to(full[1], full[2:count].shape)
        )
        np.testing.assert_array_equal(full[-2:], 0)
