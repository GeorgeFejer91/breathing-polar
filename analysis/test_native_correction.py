import unittest

import numpy as np
from benchmark_native_correction import (
    local_motion,
    motion_bank,
    packet_motion,
    ridge_coefficients,
)
from benchmark_polar_only import packet_grid


class NativeMotionTest(unittest.TestCase):
    def test_signed_contrasts_and_static_output(self):
        time = (np.arange(36) - 17.5) / 100
        velocity = np.array([3, -2, 0.1])
        curvature = np.array([1.5, 0, -0.5])
        trajectory = (
            [2, -3, 5] + time[:, None] * velocity + time[:, None] ** 2 * curvature / 2
        )
        np.testing.assert_allclose(
            local_motion(trajectory[None], 100)[0],
            np.r_[velocity, curvature],
            atol=1e-12,
        )
        packets = np.tile([0.03, -0.04, 1.0], (7, 36, 1))
        bank = motion_bank(np.arange(7) * 0.36, packets[:, -1], packets, 100)
        for values in bank.values():
            np.testing.assert_array_equal(values, 0)
            coeff = ridge_coefficients(values, np.linspace(-1, 1, len(values)), 1)
            np.testing.assert_array_equal(values @ coeff, 0)

    def test_packet_changes_reset_at_gap_and_native_detail_waits_for_receipt(self):
        ends = np.array([1.00, 1.36, 1.72, 4.00, 4.36])
        native = np.zeros((len(ends), 36, 3))
        native[2, -12:, 0] = np.arange(12) * 0.01
        native[3:, :, 0] = 8.0
        mean = native[:, -12:, :].mean(axis=1)
        history = packet_motion(ends, mean)
        np.testing.assert_array_equal(history[3:], 0)
        query = [1.71, 1.72, 2.50, 4.00]
        grid, fresh, _ = packet_grid(ends, local_motion(native, 100), np.array(query))
        np.testing.assert_array_equal(fresh, [True, True, False, True])
        self.assertEqual(grid[0, 0], 0)
        time = (np.arange(36) - 17.5) / 100
        _, slope, _ = np.polynomial.polynomial.polyfit(time, native[2, :, 0], 2)
        self.assertAlmostEqual(grid[1, 0], slope)
        np.testing.assert_array_equal(grid[3], 0)


if __name__ == "__main__":
    unittest.main()
