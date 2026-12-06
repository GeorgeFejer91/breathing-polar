import unittest

import numpy as np
from benchmark_stillness_history import (
    GAIN_FLOOR,
    WIDTHS,
    differences,
    earlier_half_transfer,
    fit,
    simulation,
)


class StillnessHistoryTests(unittest.TestCase):
    def test_past_differences_reset_at_gaps_and_ignore_future_samples(self):
        levels = np.array([[0.0], [1.0], [2.0], [np.nan], [10.0], [11.0], [12.0]])
        result = differences(levels, (-1, -3))
        expected = [
            [0, 0],
            [-1, -1],
            [-1, -2],
            [np.nan, np.nan],
            [0, 0],
            [-1, -1],
            [-1, -2],
        ]
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(result[:5], differences(levels[:5], (-1, -3)))

    def test_fit_uses_only_training_wearers_and_keeps_positive_direct_gain(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(500, 4))
        y = -x[:, 0] + x[:, 1]
        records = {"a": (x, y), "b": (x, y * 100)}
        original = fit(records, ("a",), 4)
        records["b"] = (x, -y * 100)
        np.testing.assert_array_equal(fit(records, ("a",), 4), original)
        self.assertAlmostEqual(original[0], GAIN_FLOOR)
        self.assertGreater(original[1], 0.9)

    def test_earlier_half_transfer_keeps_fitted_polarity_on_later_breaths(self):
        time = np.arange(600) / 10
        x = np.cos(time)[:, None]
        matching = 2 * x[:, 0] + 1
        changed = np.where(time < 30, matching, -matching)
        self.assertAlmostEqual(earlier_half_transfer(x, matching), 1.0)
        self.assertAlmostEqual(earlier_half_transfer(x, changed), -1.0)

    def test_step_heights_persist_and_remain_responsive_beyond_setup(self):
        weights = [np.full(width, GAIN_FLOOR) for width in WIDTHS]
        report = simulation(weights)
        self.assertEqual(report["settled_width"], [0, 0, 0, 0])
        self.assertEqual(report["fourth_second_max_height_error"], [0, 0, 0, 0])
        self.assertGreater(report["first_second_max_height_error"][-1], 0)
        self.assertEqual(report["repeat_high_difference"], [0, 0, 0, 0])
        self.assertEqual(report["repeat_low_difference"], [0, 0, 0, 0])
        for key in ("gain_on_small_low_change", "gain_on_small_high_change"):
            np.testing.assert_allclose(report[key], [1, *([GAIN_FLOOR] * len(WIDTHS))])


if __name__ == "__main__":
    unittest.main()
