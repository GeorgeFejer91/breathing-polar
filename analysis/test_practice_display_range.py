import tempfile
import unittest
from pathlib import Path

import numpy as np
from benchmark_practice_display import (
    fit_practice_scale,
    polar_practice_values,
    screen_score,
)


class PracticeDisplayRangeTest(unittest.TestCase):
    def test_bounds_cover_early_levels_and_stay_fixed_for_later_frames(self):
        practice = np.r_[np.linspace(-1.32, 2.71, 500), np.nan]
        scale = fit_practice_scale(practice)
        self.assertEqual((scale.lower, scale.upper, scale.margin), (-1.5, 3.0, 1.5))
        self.assertEqual(scale.shown_level(2.6), 2.6)
        self.assertLess(scale.shown_level(8), scale.shown_level(8.1))
        self.assertEqual((scale.lower, scale.upper), (-1.5, 3.0))

    def test_practice_reads_only_polar_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "practice.csv"
            path.write_text(
                "time_s,source,level,clipped\n0,polar,-1.3,\n0,vernier,900,\n"
                "1,polar,,\n2,polar,2.8,\n2,display,900,0\n",
                encoding="utf-8",
            )
            np.testing.assert_array_equal(polar_practice_values(path), [-1.3, 2.8])
        with self.assertRaisesRegex(ValueError, "at least two finite Polar"):
            fit_practice_scale([np.nan])

    def test_level_changes_across_missing_samples_or_block_edges_are_excluded(self):
        scale = fit_practice_scale(np.linspace(-1.32, 2.71, 500))
        waves = [np.array([2.35, 2.45, np.nan, 2.9]), np.array([-1.3, -1.4])]
        windows = [
            ("reserved", str(i), np.arange(len(y)) / 10, 0, y, y)
            for i, y in enumerate(waves)
        ]
        score = screen_score(windows, scale)
        self.assertEqual(score["paired_ticks"], 5)
        self.assertEqual(score["changed_steps_at_least_0_1"], 2)
        self.assertEqual(score["changed_steps_below_one_logical_pixel_at_400"], 0)
        self.assertEqual(score["p90_absolute_display_distortion"], 0)
        self.assertAlmostEqual(score["median_displayed_gain"], 1)
