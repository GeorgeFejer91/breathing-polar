import unittest

import numpy as np
from benchmark_adaptive_feedback import BASE, NAMES, choose, filter_bank


class AdaptiveFeedbackTest(unittest.TestCase):
    def test_prefix_and_offset_invariance_and_missing_input_reset(self):
        x = np.r_[np.linspace(-2, 4, 85), np.nan, np.linspace(2.4, -0.5, 65)]
        y = x + 0.1 * np.sin(np.arange(len(x)))
        filtered = filter_bank(x, y)
        np.testing.assert_array_equal(filtered[:92], filter_bank(x[:92], y[:92]))
        np.testing.assert_allclose(
            filtered + 0.4, filter_bank(x + 0.4, y + 0.4), atol=1e-13, rtol=0
        )
        self.assertTrue(np.isnan(filtered[85]).all())
        np.testing.assert_array_equal(filtered[86], filter_bank(x[86:], y[86:])[0])

    def test_constant_levels_and_small_moves_beyond_setup_survive(self):
        x = np.repeat([-3.0, -2.96, 4.0, 0.2], 260)
        filtered = filter_bank(x, x)
        for i, target in enumerate((-3.0, -2.96, 4.0, 0.2)):
            part = filtered[260 * i : 260 * (i + 1)]
            difference = np.diff(np.abs(part - target), axis=0)
            self.assertTrue((difference <= 1e-12).all())
            np.testing.assert_allclose(part[-3:], target, atol=1e-7, rtol=0)

    def test_hindsight_filter_cannot_be_selected(self):
        baseline = {
            "paced": {
                "r": 0.8,
                "plv": 0.9,
                "level_rmse": 0.2,
                "depth_ratio_at_vernier_turns": 0.9,
                "return_ratio_at_vernier_turns": 0.9,
            },
            "quiet": 1,
            "median_quiet_width": 0.1,
            "uncued": {"small": {"correct": 5}, "large": {"correct": 5}},
        }
        development = {name: baseline for name in NAMES}
        development["zero-phase feedback 0.25 Hz"] = {**baseline, "quiet": 7}
        self.assertEqual(choose(development)[0], BASE)


if __name__ == "__main__":
    unittest.main()
