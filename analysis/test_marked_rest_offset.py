import unittest

import numpy as np
from benchmark_marked_rest_offset import anchor_level, compare, error_power


class MarkedRestOffsetTest(unittest.TestCase):
    def test_only_preceding_half_open_rest_determines_anchor(self):
        clock = np.arange(400) / 10
        x = clock.copy()
        # A later posture displacement or missing future samples cannot change this median.
        x[200:] = np.nan
        self.assertAlmostEqual(anchor_level(x, clock, 10, 20, 20), 14.95)
        with self.assertRaises(ValueError):
            anchor_level(x, clock, 10, 20, 19.9)
        with self.assertRaises(ValueError):
            anchor_level(x, clock, 10, 19.7, 20)
        for missing in (100, 145, 199):
            keep = np.arange(len(clock)) != missing
            with self.subTest(missing=missing), self.assertRaises(ValueError):
                anchor_level(x[keep], clock[keep], 10, 20, 21)
        x[145] = np.nan
        with self.assertRaises(ValueError):
            anchor_level(x, clock, 10, 20, 21)

    def test_one_constant_corrects_height_but_preserves_gains_and_time_agreement(self):
        reference = 0.5 + np.sin(np.arange(400) * 2 * np.pi / 80)
        old, new = compare(reference, reference + 1.7, -1.7)["methods"].values()
        for key in (
            "upper_mae_at_vernier_peak",
            "lower_mae_at_vernier_trough",
            "level_rmse",
        ):
            self.assertAlmostEqual(old[key], 1.7)
            self.assertAlmostEqual(new[key], 0)
        for key in (
            "r",
            "plv",
            "depth_ratio_at_vernier_turns",
            "return_ratio_at_vernier_turns",
        ):
            self.assertAlmostEqual(old[key], new[key])
            self.assertAlmostEqual(new[key], 1)

    def test_decomposition_weights_unequal_slots_by_ticks(self):
        error = np.array([3, 5, 4, 0, 2])
        parts = error_power(error, np.array([0, 0, 0, 1, 1]))
        self.assertAlmostEqual(parts["block_offset"], 2.8**2)
        self.assertAlmostEqual(parts["within_10s"], 4 / 5)
        self.assertAlmostEqual(sum(parts.values()), np.mean(error**2))

    def test_gain_around_the_recent_rest_recovers_variable_depth(self):
        y = 0.1 + np.sin(np.arange(400) * 2 * np.pi / 80)
        recent_rest = 0.75
        x = recent_rest + (y - 0.1) / 1.4
        result = compare(y, x, 0.1 - recent_rest, rest_level=recent_rest, gain=1.4)[
            "methods"
        ]
        self.assertAlmostEqual(
            result["rest_offset"]["depth_ratio_at_vernier_turns"], 1 / 1.4
        )
        self.assertAlmostEqual(result["rest_offset_and_gain"]["level_rmse"], 0)
        self.assertAlmostEqual(
            result["rest_offset_and_gain"]["return_ratio_at_vernier_turns"], 1
        )


if __name__ == "__main__":
    unittest.main()
