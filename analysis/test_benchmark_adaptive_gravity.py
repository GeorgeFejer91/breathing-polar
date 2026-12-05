import unittest

import numpy as np
from benchmark_adaptive_gravity import correct_direction, simulations
from benchmark_packet_coupling import trailing_matrices


class TestAdaptiveGravity(unittest.TestCase):
    def test_exact_gravity_preserves_held_and_beyond_setup_angles(self):
        angles = np.radians([-2, 0, 0.1, 7])
        xyz = np.column_stack((np.sin(angles), np.zeros_like(angles), np.cos(angles)))
        direction = np.array([0.6, 0.0, 0.8])
        covariance = np.broadcast_to(np.outer(direction, direction) * 0.01, (4, 3, 3))
        np.testing.assert_array_equal(correct_direction(xyz, covariance, 1, 0.001), xyz)

    def test_covariance_stops_at_packet_gaps_and_ignores_future_packets(self):
        matrices = np.arange(36).reshape(4, 3, 3)
        packet = np.array([0, 0.36, 1.50, 1.86])
        pooled = trailing_matrices(packet, matrices, 5)
        np.testing.assert_array_equal(pooled[2], matrices[2])
        np.testing.assert_array_equal(
            pooled[:3], trailing_matrices(packet[:3], matrices[:3], 5)
        )

    def test_simulation_separates_visible_and_tangential_interference(self):
        out = simulations()
        changing = out["changing_direction"]
        self.assertLess(
            changing["latest_packet_rmse"], changing["fixed_direction_rmse"]
        )
        self.assertLess(
            changing["latest_packet_rmse"], changing["uncorrected_rmse"] / 3
        )
        tangential = out["tangential_interference"]
        self.assertAlmostEqual(
            tangential["latest_packet_rmse"], tangential["uncorrected_rmse"]
        )
