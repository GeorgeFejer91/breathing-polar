import unittest

import numpy as np
from benchmark_packet_coupling import (
    describe,
    previous_contiguous,
    spectral_matrices,
    trailing_matrices,
)


class PacketCouplingTests(unittest.TestCase):
    def test_equal_axis_power_can_hide_opposite_motion_coupling(self):
        time = np.arange(36) / 100
        tone = 0.02 * np.sin(2 * np.pi * 15 * time)
        quiet = np.zeros_like(tone)
        same = np.column_stack((tone, tone, quiet))
        opposite = np.column_stack((tone, -tone, quiet))
        trend = np.column_stack((0.3 + time, -0.5 * time**2, 1 + time**2))
        features = describe(
            spectral_matrices(np.array([same + trend, opposite + trend]), 100)
        )
        np.testing.assert_allclose(features[0, :3], features[1, :3])
        self.assertGreater(features[0, 3], 0.9)
        self.assertLess(features[1, 3], -0.9)

    def test_coupling_history_uses_no_future_packets_and_resets_at_gaps(self):
        stamps = np.array([0.0, 0.36, 0.72, 4.0, 4.36])
        matrices = np.arange(5)[:, None, None] * np.eye(3)
        values = trailing_matrices(stamps, matrices, 3)
        np.testing.assert_allclose(
            values[:3], trailing_matrices(stamps[:3], matrices[:3], 3)
        )
        np.testing.assert_allclose(values[3], matrices[3])
        np.testing.assert_allclose(values[4], (matrices[3] + matrices[4]) / 2)
        np.testing.assert_array_equal(previous_contiguous(stamps, 2), [0, 0, 0, 3, 3])


if __name__ == "__main__":
    unittest.main()
