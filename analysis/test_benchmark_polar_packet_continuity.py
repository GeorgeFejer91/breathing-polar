import unittest

import numpy as np
from benchmark_polar_packet_continuity import continuity_features


class PacketContinuityTest(unittest.TestCase):
    def test_linear_trajectory_agrees_within_and_between_packets(self):
        stamps = np.arange(6) * 0.36
        times = stamps[:, None] + np.arange(-35, 1) * 0.01
        data = np.stack((0.2 * times, -0.02 * times, 0 * times), axis=-1)
        measured = continuity_features(stamps, data, 100, 4)
        np.testing.assert_allclose(measured[3:, :2], np.tile([0.2, 0.2], (3, 1)))
        np.testing.assert_allclose(measured[3:, 2:5], 0, atol=1e-12)
        np.testing.assert_allclose(
            continuity_features(stamps, data + 3.2, 100, 4), measured, atol=1e-12
        )

    def test_level_jumps_between_stationary_packets_have_no_supported_velocity(self):
        stamps = np.arange(7) * 0.36
        block = np.repeat(stamps[:, None], 36, axis=1)
        data = np.stack((block, 0 * block, 0 * block), axis=-1)
        measured = continuity_features(stamps, data, 100, 4)
        np.testing.assert_allclose(measured[3:, 0], 1)
        np.testing.assert_allclose(measured[3:, 1], 0)
        np.testing.assert_allclose(measured[3:, 3], 0.36)

    def test_future_and_pre_gap_packets_do_not_affect_a_completed_fit(self):
        stamps = np.r_[np.arange(5) * 0.36, 5 + np.arange(5) * 0.36]
        data = np.random.default_rng(42).normal(size=(10, 36, 3))
        full = continuity_features(stamps, data, 100, 4)
        np.testing.assert_array_equal(
            full[:5], continuity_features(stamps[:5], data[:5], 100, 4)
        )
        np.testing.assert_array_equal(
            full[5:], continuity_features(stamps[5:], data[5:], 100, 4)
        )
