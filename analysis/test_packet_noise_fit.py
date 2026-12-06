import unittest

import numpy as np
from benchmark_packet_noise_fit import (
    NAMES,
    endpoint_weights,
    readouts,
    simulated_holds,
)
from scipy.linalg import toeplitz


class PacketNoiseFitTests(unittest.TestCase):
    def test_covariance_changes_weights_and_reproduces_endpoint_polynomial(self):
        times = np.array([3.2, 3.5, 3.9, 4.1, 4.5, 4.8])
        covariance = toeplitz(0.7 ** np.arange(len(times)))
        plain = endpoint_weights(times, np.eye(len(times)), 2)
        weighted = endpoint_weights(times, covariance, 2)
        self.assertGreater(np.linalg.norm(plain - weighted), 0.01)
        np.testing.assert_allclose(
            weighted @ np.stack((times**0, times, times**2)).T,
            [1, 4.8, 4.8**2],
            atol=1e-12,
        )

    def test_prefix_is_independent_of_future_and_missing_packet_resets_fit(self):
        packet_time = np.arange(24) * 0.36
        packets = np.repeat(np.r_[0:12, 14:24], 3)
        levels = np.sin(packet_time[packets] * 2.4)
        covariance = toeplitz(0.5 ** np.arange(8))
        readout = readouts(levels, packets, packet_time, covariance, 0.05**2)
        changed = levels.copy()
        changed[40:] += 30
        altered = readouts(changed, packets, packet_time, covariance, 0.05**2)
        np.testing.assert_array_equal(readout[:40], altered[:40])
        np.testing.assert_array_equal(
            readout[36:39], np.broadcast_to(levels[36:39, None], (3, len(NAMES)))
        )

    def test_clean_holds_and_small_reversals_keep_their_scale(self):
        for result in simulated_holds().values():
            self.assertLess(result["worst_clean_last_second_error"], 1e-10)
            np.testing.assert_allclose(result["small_adjustment_gain"], 1, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
