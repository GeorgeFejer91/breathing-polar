import unittest

import numpy as np
from benchmark_packet_neighbors import K, choose, distances, features, score


class PacketNeighbors(unittest.TestCase):
    def test_native_rms_preserves_sample_order_and_removes_packet_offset(self):
        raw = np.zeros((3, 36, 3))
        raw[..., 2] = 1000
        wiggle = np.tile([2.0, -2.0], 18)
        raw[1, :, 0] = wiggle
        raw[2, :, 0] = -wiggle
        raw[2, :, 2] += 10
        inputs = features(raw, 100)
        result = distances(inputs, np.array([[0, 1], [0, 2]]))
        self.assertAlmostEqual(result["angle"][0, 1], 0)
        self.assertAlmostEqual(result["radius"][0, 1], 50)
        self.assertAlmostEqual(result["detail"][0, 1], 8)
        self.assertAlmostEqual(result["coarse"][0, 1], 0)
        with self.assertRaises(ValueError):
            features(raw, 200)

    def test_re_ranking_keeps_mask_and_excludes_sixth_neighbor(self):
        n = K + 2
        rank = np.arange(n)
        d = {
            "angle": (rank[:, None] - rank) ** 2.0,
            "radius": np.zeros((n, n)),
            "detail": np.full((n, n), 100.0),
            "coarse": np.zeros((n, n)),
        }
        d["longer"] = d["angle"].copy()
        d["detail"][0, 6] = 0
        d["detail"][0, 2] = 40
        valid = ~np.eye(n, dtype=bool)
        original = choose(
            d, valid, {k: 1.0 for k in ("angle", "radius", "detail", "coarse")}
        )
        self.assertEqual(original["tilt"][0], 1)
        self.assertEqual(original["tilt_radius_native_among_five"][0], 2)
        self.assertEqual(original["tilt_radius_native_unrestricted"][0], 6)
        valid[0, 2] = False
        masked = choose(
            d, valid, {k: 1.0 for k in ("angle", "radius", "detail", "coarse")}
        )
        self.assertNotEqual(masked["tilt_radius_native_among_five"][0], 2)
        valid[0, :] = False
        with self.assertRaises(ValueError):
            choose(d, valid, {k: 1.0 for k in ("angle", "radius", "detail", "coarse")})

    def test_missing_donor_does_not_change_query_denominator(self):
        inputs = {k: np.zeros((3, 3)) for k in ("angle", "radius", "detail")}
        scores = score(
            [True, True, False],
            np.array([2, 0, 1]),
            np.array([2, 0, 1]),
            np.arange(3),
            inputs,
            np.array([0.5, 0.7, np.nan]),
            np.array([0.2, -0.25, np.nan]),
        )
        self.assertEqual(scores["queries"], 2)
        self.assertEqual(scores["query_move_ge_0.10_abs"], 2)
        self.assertEqual(scores["with_measured_donor_move"], 1)
        self.assertEqual(scores["opposite_when_both_active"], 1)
        self.assertEqual(scores["level_pairs"], 1)


if __name__ == "__main__":
    unittest.main()
