import json
import unittest

import numpy as np
from benchmark_display_range import ROOT, SCALES, meter_positions, report, summarize


class DisplayRangeTests(unittest.TestCase):
    def test_pins_include_bounds_but_overrange_requires_strict_inequality(self):
        belt = np.array([1.8, 1.9, 2.2, 2.15, 2.3, 2.1, 1.8, np.nan])
        polar = np.array([1.9, 2.0, 2.1, 2.3, 2.2, 2.0, 1.9, np.nan])
        clock = 50.03 + np.arange(len(belt)) / 10
        run = summarize([("test", "trace", clock, 50.0, belt, polar)])
        p = run["polar"]
        self.assertEqual(
            (p["ticks"], p["above"], p["collapsed_changed_above"]), (7, 3, 4)
        )
        self.assertEqual(p["collapsed_direction_reversals"], 1)
        self.assertEqual((p["edge_entries"], p["edge_exits"]), (1, 1))
        longest = p["longest_pin"]
        self.assertEqual(longest["ticks"], 5)
        self.assertAlmostEqual(longest["first_to_last_s"], 0.4)
        self.assertEqual(longest["nominal_tick_coverage_s"], 0.5)
        self.assertAlmostEqual(longest["first_from_marker_s"], 0.13)
        self.assertEqual(
            run["overlap"]["clip"]["crossings_coincident_at_both_ticks"], 2
        )
        self.assertEqual(
            run["overlap"]["compressed"]["crossings_coincident_at_both_ticks"], 0
        )
        self.assertEqual(
            p["positions"]["compressed"]["changed_steps_at_identical_position"], 0
        )
        old, new = (
            abs(np.diff(meter_positions([0.0, 1.0], SCALES[k]))[0])
            for k in ("clip", "compressed")
        )
        self.assertAlmostEqual(old, 131.4666666667)
        self.assertAlmostEqual(new, old / 2)

    def test_missing_values_and_window_boundaries_do_not_extend_pin(self):
        windows = []
        for marker in (0.0, 10.0):
            values = np.array([-2.2, np.inf, -2.1, -2.0])
            windows.append(
                (
                    "test",
                    str(marker),
                    marker + np.arange(4) / 10,
                    marker,
                    values,
                    np.full(4, np.nan),
                )
            )
        result = summarize(windows)
        self.assertEqual(result["vernier"]["longest_pin"]["ticks"], 2)
        self.assertEqual(result["vernier"]["below"], 6)
        self.assertEqual(result["vernier"]["changed_steps"], 2)
        self.assertIsNone(result["polar"]["raw_range"])
        self.assertIsNone(result["polar"]["longest_pin"])
        json.dumps(result, allow_nan=False)

    def test_native_archives_preserve_all_slots_and_known_longest_pins(self):
        data = ROOT / "data/xdf-csv"
        if not list(data.glob("*/metadata.json")):
            self.skipTest("Original pilot exports unavailable")
        observed = report(data, ROOT / "docs/replay")["pilots"]
        for p, (ticks, n, window) in enumerate(
            ((9294, 447, "after_27"), (9288, 75, "after_9")), 1
        ):
            r = observed[p]
            self.assertEqual(
                [r[k]["windows"] for k in ("reserved", "breaks", "final")], [12, 3, 1]
            )
            self.assertEqual(r["all"]["paired_ticks"], ticks)
            self.assertEqual(r["all"]["polar"]["longest_pin"]["ticks"], n)
            self.assertEqual(r["all"]["polar"]["longest_pin"]["window"], window)
            self.assertEqual(
                r["all"]["polar"]["positions"]["compressed"][
                    "changed_steps_at_identical_position"
                ],
                0,
            )


if __name__ == "__main__":
    unittest.main()
