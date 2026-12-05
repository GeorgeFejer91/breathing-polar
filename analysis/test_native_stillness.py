import unittest

import numpy as np
from benchmark_native_stillness import apply_gate, packet_detail, window_features


class NativeStillnessTest(unittest.TestCase):
    def test_equal_average_packet_can_contain_consistent_directional_motion(self):
        slow = np.linspace(-0.006, 0.006, 36)
        oscillation = np.tile([-0.003, 0.003, 0], 12)
        rows = np.zeros((3, 36, 3))
        rows[:, :, 2] = 1
        rows[1, :, 0] = slow
        rows[2, :, 0] = oscillation
        np.testing.assert_allclose(
            rows.mean(axis=1), np.tile([0, 0, 1], (3, 1)), atol=1e-12
        )
        detail = packet_detail(rows, np.array([0, 1, 0]), 100)
        self.assertGreater(detail[1, 0], detail[0, 0])
        self.assertEqual(detail[2, 0], detail[0, 0])

    def test_window_features_do_not_use_the_earlier_half_of_a_four_second_window(self):
        data = np.random.default_rng(42).normal(size=(2, 40, 12))
        shifted = data.copy()
        shifted[:, :20] += 999
        for key, value in window_features(data).items():
            np.testing.assert_array_equal(value, window_features(shifted)[key])

    def test_gate_cannot_shrink_a_direct_constant_level_or_limit_its_range(self):
        direct = np.array([-1.8, -1.6, 2.4, 2.6])
        np.testing.assert_array_equal(
            apply_gate(direct, direct, np.full(4, 0.8)), direct
        )
        np.testing.assert_allclose(
            apply_gate(direct, direct + 0.1, np.full(4, 0.8)), direct + 0.02
        )
