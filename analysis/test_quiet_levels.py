import unittest

import numpy as np
from benchmark_quiet_levels import (
    Window,
    coverage,
    group_quiet,
    level_windows,
    representative,
)


class QuietLevelTests(unittest.TestCase):
    def setUp(self):
        self.time = np.arange(120) / 10 + 0.034
        self.stamps = np.arange(-1, 13, 0.1)
        self.belt = np.repeat([-0.25, 0.5, 1.15], 40)
        self.polar = self.belt + 0.45
        self.polar[:40] += np.linspace(-0.2, 0.2, 40)

    def windows(self, **args):
        defaults = {
            "block": "test",
            "duration": 12.02,
            "time": self.time,
            "belt": self.belt,
            "polar": self.polar,
            "force_stamps": self.stamps,
            "packets": self.stamps,
            "stride_ticks": 40,
        }
        return level_windows(**(defaults | args))

    def test_true_signed_level_motion_and_error_are_distinct(self):
        rows = self.windows()
        self.assertEqual([r.start_s for r in rows], [0, 4, 8])
        out = group_quiet(rows, 0.1)
        self.assertEqual(out["belt_quiet"], 3)
        low, middle, high = [out[k] for k in ("low", "middle", "high")]
        self.assertEqual(
            (
                low["polar_also_quiet"],
                middle["polar_also_quiet"],
                high["polar_also_quiet"],
            ),
            (0, 1, 1),
        )
        self.assertAlmostEqual(low["median_polar_motion"], 0.36)
        self.assertAlmostEqual(high["median_window_mae"], 0.45)
        self.assertAlmostEqual(high["median_polar_level"], 1.6)
        self.assertEqual(len(self.windows(stride_ticks=1)), 81)

    def test_bad_output_does_not_remove_a_quiet_reference_or_change_selection(self):
        x = self.polar.copy()
        x[7] = np.nan
        rows = self.windows(polar=x)
        self.assertEqual(
            coverage(rows), {"possible": 3, "belt": 3, "polar": 2, "paired": 2}
        )
        low = group_quiet(rows, 0.1)["low"]
        self.assertEqual((low["belt_quiet"], low["polar_covered"]), (1, 0))
        self.assertIsNone(low["median_window_mae"])
        self.assertIs(representative(rows), rows[0])
        self.assertIsNone(representative(rows[1:]))

    def test_gaps_in_timestamps_and_sensor_sources(self):
        short = np.ones(120, dtype=bool)
        short[57] = False
        rows = self.windows(
            time=self.time[short], belt=self.belt[short], polar=self.polar[short]
        )
        self.assertTrue(np.isnan(rows[1].belt_motion))
        gap = self.stamps[(self.stamps < 1.5) | (self.stamps > 2.6)]
        rows = self.windows(force_stamps=gap)
        self.assertEqual(
            coverage(rows), {"possible": 3, "belt": 2, "polar": 3, "paired": 2}
        )
        rows = self.windows(packets=gap)
        self.assertEqual(
            coverage(rows), {"possible": 3, "belt": 3, "polar": 2, "paired": 2}
        )
        self.assertEqual(group_quiet(rows, 0.1)["low"]["belt_quiet"], 1)
        self.assertEqual(len(self.windows(duration=11.99)), 2)

    def test_figure_uses_earliest_tied_belt_motion_across_blocks(self):
        rows = [
            Window("first", 0, 0, 0.1, 0.01, 4, 0.9, 4),
            Window("first", 4, 40, 0.1, 0.06, -1, 0.1, 1),
            Window("second", 0, 0, 0.1, 0.04, 0.1, 0.001, 0),
            Window("second", 4, 40, 0.1, 0.08, 0.2, 0.17, 0.1),
        ]
        self.assertIs(representative(rows), rows[1])


if __name__ == "__main__":
    unittest.main()
