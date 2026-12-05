import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from benchmark_vibration_frame import (
    covariance_in_gravity_frame,
    descriptor_bank,
    spectral_change,
)


class VibrationFrameTest(unittest.TestCase):
    def test_known_rotation_preserves_gravity_frame_covariance(self):
        covariance = np.array([[4.0, 0.3, 0.9], [0.3, 2.0, 0.2], [0.9, 0.2, 1.0]])
        rotation = Rotation.from_rotvec(
            [[0, 0, 0], [0, 30, 0], [0, -40, 0]], degrees=True
        )
        rotation = rotation.as_matrix()
        observed = rotation @ covariance @ rotation.transpose(0, 2, 1)
        received_gravity = rotation @ [0, 0, 1]
        aligned = covariance_in_gravity_frame(observed, received_gravity, [0, 1, 0])
        np.testing.assert_allclose(aligned, np.broadcast_to(covariance, aligned.shape))
        self.assertGreater(np.max(abs(observed - covariance)), 1.0)

    def test_change_never_advances_an_unchanged_or_first_packet(self):
        times = np.array([0.0, 0.36, 0.72, 1.8, 2.16])
        descriptors = np.array([[1.0, 2], [3, 5], [3, 5], [9, 4], [9, 4]])
        np.testing.assert_allclose(
            spectral_change(times, descriptors),
            [[0, 0], [2, 3], [0, 0], [0, 0], [0, 0]],
        )

    def test_future_packets_cannot_change_a_descriptor_already_emitted(self):
        rng = np.random.default_rng(42)
        samples = rng.normal(0, 0.002, (12, 36, 3)) + [0, 0, 1]
        times = 0.36 * np.arange(len(samples))
        original = descriptor_bank(times, samples, [0, 1, 0])
        changed = samples.copy()
        changed[6:] = [0.4, 0, 0.93] + 10 * (changed[6:] - [0, 0, 1])
        amended = descriptor_bank(times, changed, [0, 1, 0])
        for key in original:
            np.testing.assert_array_equal(original[key][:6], amended[key][:6])


if __name__ == "__main__":
    unittest.main()
