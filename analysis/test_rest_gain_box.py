import unittest

import numpy as np
from verify_rest_gain_live import box_hold, box_vectors


class RestGainBoxTest(unittest.TestCase):
    def test_linear_angular_ramps_and_stationary_four_second_holds(self):
        pitch = np.deg2rad(3)
        low = np.array([-np.sin(pitch), 0, np.cos(pitch)])
        high = np.array([np.sin(pitch), 0, np.cos(pitch)])
        t = np.arange(-4 * 10, 16 * 10 + 1) / 10
        # A known respiratory angular trajectory fixes both the sign and physical span.
        for factor in (0.5, 1, 2):
            with self.subTest(factor=factor):
                xyz = box_vectors(t, low, high, 1.02, factor)
                np.testing.assert_allclose(
                    np.linalg.norm(xyz, axis=1), 1.02, rtol=0, atol=1e-14
                )
                expected = np.select(
                    [t < 0, t < 4, t < 8, t < 12],
                    [-3.0, -3 + 1.5 * t, 3.0, 3 - 1.5 * (t - 8)],
                    default=-3.0,
                )
                angles = np.rad2deg(np.arctan2(xyz[:, 0], xyz[:, 2]))
                np.testing.assert_allclose(
                    angles, factor * expected, rtol=0, atol=1e-12
                )
                two_dims = box_vectors(t[:12].reshape(2, 6), low, high, 1.02, factor)
                np.testing.assert_allclose(two_dims.reshape(-1, 3), xyz[:12])
        # A readout can pass the band once, leave it, and then settle.
        level = np.r_[np.zeros(10), 1.4, 1.01, 1.3, 1.07, np.ones(37)]
        result = box_hold(level, 1.0, 10)
        self.assertAlmostEqual(result["absolute_change_4s"], 0.4)
        self.assertAlmostEqual(result["signed_change_4s"], -0.4)
        self.assertAlmostEqual(result["within_tenth_until_end_s"], 0.3)
        self.assertEqual(result["last_second_p95_minus_p05"], 0)
        level[-1] = 2.0
        self.assertIsNone(box_hold(level, 1.0, 10)["within_tenth_until_end_s"])


if __name__ == "__main__":
    unittest.main()
