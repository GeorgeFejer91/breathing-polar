import unittest

import numpy as np
from benchmark_polar_only import packet_grid
from benchmark_polar_quality import assess, packet_quality, window_report
from test_repeat_setup import gravity_fixture


def fixture_flags(**kwargs):
    packet, xyz, _, clock, _, raw = gravity_fixture(**kwargs)
    feat, thresholds, _ = packet_quality(packet, xyz, raw, 100, -30, 0)
    grid, fresh, _ = packet_grid(packet, feat / thresholds[0.95], clock)
    return clock, fresh & (np.max(grid, axis=1) > 1)


class QualityTests(unittest.TestCase):
    def test_true_box_holds_and_indistinguishable_in_plane_lean(self):
        clock, clean = fixture_flags()
        high, low = (clock >= 24) & (clock < 28), (clock >= 32) & (clock < 36)
        self.assertEqual((high.sum(), low.sum()), (40, 40))
        self.assertFalse(clean[high | low].any())
        _, noisy = fixture_flags(noisy=True)
        self.assertEqual((noisy[high].sum(), noisy[low].sum()), (4, 0))
        _, along_breath = fixture_flags(pose_shift=0.12)
        _, across_breath = fixture_flags(roll_shift=0.12)
        onset = (clock >= 52) & (clock < 53)
        settled = (clock >= 53) & (clock < 58)
        self.assertEqual(along_breath[onset].sum(), 4)
        self.assertFalse(along_breath[settled].any())
        self.assertTrue(across_breath[settled].all())

    def test_setup_and_past_features_ignore_future_packets(self):
        packet, xyz, _, _, _, raw = gravity_fixture(noisy=True)
        f, limits, n = packet_quality(packet, xyz, raw, 100, -30, 0)
        last = np.searchsorted(packet, 10)
        f2, limits2, n2 = packet_quality(
            packet[:last], xyz[:last], raw[: 36 * last], 100, -30, 0
        )
        self.assertEqual(n, n2)
        for quantile in limits:
            np.testing.assert_array_equal(limits[quantile], limits2[quantile])
        np.testing.assert_allclose(f[:last], f2, rtol=0, atol=1e-14)
        # All rows must be contained in the setup. Actual boundary packets are excluded.
        self.assertEqual(n, np.count_nonzero((packet - 0.35 >= -30) & (packet < 0)))

    def test_flagged_unflagged_and_missing_remain_in_the_denominators(self):
        error = np.array([0.1, 0.6, 0.5, 1.2, 0.7, np.nan])
        relative = np.array([[0, 0], [1, 0], [0, 2], [4, 2], [np.nan, 3], [0, 1]])
        r = assess(error, relative)
        self.assertEqual(
            (r["ticks"], r["paired_ticks"], r["classifiable_paired_ticks"]), (6, 5, 4)
        )
        self.assertEqual(
            (
                r["unclassified"]["ticks"],
                r["flagged"]["ticks"],
                r["unflagged"]["ticks"],
            ),
            (1, 2, 2),
        )
        self.assertAlmostEqual(r["large_error_recall"], 2 / 3)
        self.assertAlmostEqual(r["flagged"]["mae"], 0.85)
        self.assertAlmostEqual(r["unflagged"]["mae"], 0.35)
        self.assertAlmostEqual(r["all"]["mae"], 0.62)
        self.assertAlmostEqual(r["small_error_flag_fraction"], 0)
        all_flagged = window_report(error, np.ones_like(relative) * 2)
        self.assertIsNone(all_flagged["unflagged"]["rmse"])
        self.assertIsNone(all_flagged["score_vs_absolute_error_spearman"])


if __name__ == "__main__":
    unittest.main()
