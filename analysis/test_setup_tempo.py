import unittest

import numpy as np
from benchmark_setup_tempo import (
    EXTEND,
    FILTERS,
    MID,
    PAUSE,
    SCALINGS,
    filtered_readouts,
    level_maps,
    readouts,
    scale_readouts,
    simulated,
    simulated_box,
)
from polar_setup_tempo import HOLD, METHODS
from test_stage_centers import fixture


class SetupTempoTests(unittest.TestCase):
    def test_middle_anchor_and_positive_linear_tails_preserve_endpoint_order(self):
        x = np.array([-1.0, -0.2, 1.0])
        target = np.array([0.25, 0.5, 0.75])
        points = np.array([-10, -1, -0.8, -0.2, 0.5, 1, 25.0])
        mapped = level_maps(points, x, target, 0.25, 0)
        for name, levels in mapped.items():
            self.assertTrue((np.diff(levels) > 0).all(), name)
            self.assertLess(levels[0], 0)
            self.assertGreater(levels[-1], 1)
            if name in (MID, EXTEND):
                np.testing.assert_allclose(levels[[1, 3, 5]], target)
        np.testing.assert_allclose(mapped[MID][[0, -1]], mapped[PAUSE][[0, -1]])
        self.assertNotEqual(mapped[EXTEND][-1], mapped[MID][-1])
        flat = level_maps(points, [-1.0, -0.999, 1.0], target, 0.25, 0)
        for levels in flat.values():
            np.testing.assert_array_equal(levels, mapped[PAUSE])
        # A monotone map must preserve the direction between two five-sample medians,
        # even when the size of the original change and the two slopes differ.
        original = np.array([-0.8, -1.0, -0.2, 0.5, 0.4, 25.0, -0.2, 0.2, -0.8, 1.0])
        for y in level_maps(original, x, target, 0.25, 0).values():
            self.assertEqual(np.sign(np.median(y[5:]) - np.median(y[:5])), 1)

    def test_all_training_variants_are_prefix_invariant(self):
        packet, xyz, anchors, clock, rest, start = fixture()
        keep = packet < 39
        prefix = clock < 39
        for estimator, names in (
            (readouts, METHODS),
            (scale_readouts, SCALINGS),
            (filtered_readouts, FILTERS),
        ):
            full = estimator(packet, xyz, anchors, clock, rest, start)
            short = estimator(
                packet[keep], xyz[keep], anchors, clock[prefix], rest, start
            )
            self.assertEqual(tuple(full), names)
            for name in names:
                self.assertTrue(np.isnan(full[name][clock < 20]).all())
                np.testing.assert_allclose(
                    full[name][prefix], short[name], rtol=0, atol=1e-12
                )

    def test_graded_held_levels_and_box_pace_independence(self):
        levels = simulated()[HOLD]
        ordered = [
            levels[label]["last_level"]
            for label in ("low", "small_down", "middle", "small_up", "high")
        ]
        self.assertLess(ordered[0], 0)
        self.assertGreater(ordered[-1], 1)
        self.assertTrue((np.diff(ordered) > 0.05).all())
        self.assertLess(max(v["last_second_spread"] for v in levels.values()), 1e-5)
        box = simulated_box()
        self.assertEqual(set(box), {2, 4, 6})
        for label in ("high", "low"):
            values = [b[HOLD][label] for b in box.values()]
            self.assertLess(np.ptp([v["last_level"] for v in values]), 1e-7)
            self.assertLess(max(v["last_second_spread"] for v in values), 1e-5)
            for v in values:
                if label == "high":
                    self.assertGreater(v["last_level"], 1)
                else:
                    self.assertLess(v["last_level"], 0)
