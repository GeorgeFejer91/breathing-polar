import unittest

import numpy as np
from benchmark_quiet_medians import (
    Observation,
    active_pairs,
    causal_median,
    simulated_response,
)


class QuietMedianTests(unittest.TestCase):
    def test_packet_median_is_trailing_coordinatewise_and_restarts(self):
        t = np.array([0, 0.35, 0.72, 1.05, 2.2, 2.55, 2.9])
        x = np.array([[1, 8], [5, 2], [3, 5], [8, 1], [4, 9], [4, 9], [4, 9]])
        got = causal_median(x, 3, t)
        np.testing.assert_array_equal(got[[2, 3, 6]], [[3, 5], [5, 2], [4, 9]])
        self.assertTrue(np.isnan(got[[0, 1, 4, 5]]).all())
        np.testing.assert_array_equal(causal_median(x[:3], 3, t[:3]), got[:3])
        series = np.array([3, 3, 3, np.nan, -2, -2, -2.0])
        np.testing.assert_equal(
            causal_median(series, 3), [np.nan, np.nan, 3, np.nan, np.nan, np.nan, -2]
        )

    def test_matching_uses_unfiltered_size_and_cannot_reuse_active_control(self):
        def row(name, size, filtered):
            return Observation(
                name,
                0,
                -0.1,
                0.04,
                np.array([size, filtered]),
                0.3,
                np.ones(2),
                np.ones(2),
            )

        quiet = [row("q1", 0.5, 0), row("q2", 0.9, 0), row("q3", 2, 4)]
        candidates = [row("a1", 0.45, 8), row("a2", 1, 7), row("far", 4, 0)]
        pairs = active_pairs(quiet, candidates)
        self.assertEqual(
            [(a.block, b.block) for a, b in pairs], [("q1", "a1"), ("q2", "a2")]
        )

    def test_medians_preserve_static_levels_but_delay_signed_step(self):
        results = simulated_response()
        base = results["unchanged"]
        for name, result in results.items():
            self.assertAlmostEqual(result["steady_step"], base["steady_step"], places=7)
            if name != "unchanged":
                self.assertGreater(result["rise_half_step_s"], base["rise_half_step_s"])
                self.assertGreater(result["fall_half_step_s"], base["fall_half_step_s"])


if __name__ == "__main__":
    unittest.main()
