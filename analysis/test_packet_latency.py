import unittest

import numpy as np
from benchmark_packet_latency import motion_gate, rebundle


class PacketLatencyTest(unittest.TestCase):
    def test_shorter_bundles_keep_sample_order_without_carrying_across_a_gap(self):
        starts = np.array([0, 0.29, 2.0])
        stamps = (starts[:, None] + np.arange(36) / 100).ravel()
        raw = np.tile(np.arange(108)[:, None], (1, 3)).astype(float)
        ends, means, grouped = rebundle(stamps, raw, 36)
        np.testing.assert_array_equal(ends, stamps[35::36])
        np.testing.assert_allclose(
            means, raw.reshape(3, 36, 3)[:, -12:].mean(axis=1) / 1000
        )
        self.assertEqual(grouped, 0)

        shorter, values, grouped = rebundle(stamps, raw, 6)
        self.assertGreater(grouped, 0)
        self.assertTrue((np.diff(shorter) > 0).all())
        # A co-timed release retains the later observations in acquisition order.
        tie = int(np.searchsorted(shorter, ends[0]))
        self.assertEqual(shorter[tie], ends[0])
        np.testing.assert_allclose(values[tie], raw[30:42].mean(axis=0) / 1000)
        self.assertAlmostEqual(shorter[np.searchsorted(shorter, 2)], 2.05)
        np.testing.assert_allclose(
            values[np.searchsorted(shorter, 2)], raw[72:78].mean(axis=0) / 1000
        )
        for original_end in ends:
            self.assertIn(original_end, shorter)

        spread, _, grouped = rebundle(stamps, raw, 6, spread_overlaps=True)
        self.assertEqual(len(spread), 18)
        self.assertEqual(grouped, 0)
        for original_end in ends:
            self.assertIn(original_end, spread)
        self.assertGreater(spread[6], ends[0])
        self.assertLess(spread[6], stamps[41] + 0.1)

    def test_motion_gate_suppresses_reversals_and_resets_after_a_gap(self):
        ends = np.array([0, 0.36, 0.72, 1.08, 1.44, 3.0, 3.36])
        measured = np.array([0, 1, 2, 1, 1, 9, 10], dtype=float)
        expected = [0, 1, 1, 0, 0, 0, 1]
        np.testing.assert_array_equal(motion_gate(ends, measured, 2, 0), expected)
        np.testing.assert_array_equal(
            motion_gate(ends[:4], measured[:4], 2, 0), expected[:4]
        )
        self.assertGreater(motion_gate(ends[:2], np.array([0.0, 0.001]), 1, 0.02)[1], 0)


if __name__ == "__main__":
    unittest.main()
