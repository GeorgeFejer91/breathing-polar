import unittest

import numpy as np
from benchmark_curved_setup import (
    block_changes,
    change_size,
    examples,
    name,
    readouts,
    sideways_basis,
    summarize,
)
from test_stage_centers import fixture


class CurvedSetupTests(unittest.TestCase):
    def test_slope_regions_join_and_extrapolate_without_saturating(self):
        y = np.array([-100.0, -2.0, -1.0, 0.0, 1.0, 2.0, 100.0])
        knots = [-1.0, 1.0]
        features = sideways_basis(y, knots)
        np.testing.assert_array_equal(features.sum(axis=1), y)
        levels = features @ [2.0, 0.3, -1.5]
        np.testing.assert_allclose(
            np.diff(levels) / np.diff(y), [2.0, 2.0, 0.3, 0.3, -1.5, -1.5]
        )
        for value, expected in (
            (0.049, "below"),
            (-0.05, "small"),
            (0.1999, "small"),
            (-0.2, "large"),
        ):
            self.assertEqual(change_size(value), expected)

    def test_same_stage_geometry_causal_prefix_and_four_second_control(self):
        packet, xyz, anchors, clock, rest, start = fixture()
        for second, angle in (
            (20, 0),
            (26, 0.0035),
            (30, 0),
            (34, -0.0035),
            (38, 0),
            (42, 0.12),
            (46, -0.12),
            (50, 0),
        ):
            xyz[packet >= second] = [np.sin(angle), 0.0, np.cos(angle)]
        recipes = ((0, 0.0), (2, 0.10))
        bank, params = readouts(packet, xyz, anchors, clock, rest, start, recipes)
        for origin in ("cue", "range"):
            np.testing.assert_allclose(
                bank[name(0, 0.0, origin)], bank[f"stage {origin}"], rtol=0, atol=1e-12
            )
        key = name(2, 0.10, "cue")
        subset, fit = readouts(
            packet[packet <= 40.35],
            xyz[packet <= 40.35],
            anchors,
            clock[clock <= 40.35],
            rest,
            start,
            recipes,
        )
        self.assertEqual(params, fit)
        np.testing.assert_allclose(
            bank[key][clock <= 40.35], subset[key], rtol=0, atol=1e-12
        )
        settled = []
        for end in (26, 30, 34, 38, 42, 46, 50):
            last = bank[key][(clock >= end - 1) & (clock < end)]
            self.assertLess(np.ptp(last), 1e-4)
            settled.append(np.median(last[-5:]))
        np.testing.assert_allclose([settled[2], settled[4]], settled[0], atol=1e-5)
        np.testing.assert_allclose(
            np.array([settled[1], settled[3]]) - settled[0],
            [0.02988, -0.02988],
            atol=1e-4,
        )
        self.assertGreater(settled[5], 1)
        self.assertLess(settled[6], 0)

    def test_opportunities_use_belt_only_and_keep_bad_signs_and_source_gaps_visible(
        self,
    ):
        time = 0.02 + np.arange(160) / 10
        belt = np.concatenate(
            [np.linspace(0.0, d, 40) for d in (0.5, 0.10, -0.10, -0.5)]
        )
        polar = np.column_stack((-2 * belt, 0.5 * belt))
        stamped = np.arange(-0.5, 16.51, 0.1)
        force = stamped[(stamped < 13) | (stamped >= 14)]  # final reference invalid
        packets = stamped[(stamped < 5) | (stamped >= 6)]  # second H10 interval invalid
        rows = block_changes(1, 18, 0.0, 16.0, time, belt, polar, force, packets)
        result = summarize(rows, ["opposite", "half"])
        self.assertEqual(
            (result["possible"], result["reference"], result["paired"]), (4, 3, 2)
        )
        self.assertEqual(
            result["reference_counts"]["small"],
            {"vernier": 2, "paired": 1, "low_quiet_overlap": 2},
        )
        self.assertEqual(
            result["changes"]["opposite"]["large"]["rise"],
            {"windows": 1, "same_direction": 0, "median_signed_gain": -2.0},
        )
        self.assertEqual(
            result["changes"]["half"]["small"]["fall"],
            {"windows": 1, "same_direction": 1, "median_signed_gain": 0.5},
        )
        first = examples(rows, ["opposite", "half"])
        self.assertEqual(
            [(r["size"], r["start_s"]) for r in first], [("large", 0.0), ("small", 8.0)]
        )
        self.assertAlmostEqual(first[1]["first_tick_s"], 8.02)
        self.assertAlmostEqual(first[1]["last_tick_s"], 11.92)


if __name__ == "__main__":
    unittest.main()
