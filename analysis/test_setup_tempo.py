import unittest

import numpy as np
from benchmark_setup_tempo import readouts, simulated, simulated_box
from polar_setup_tempo import HOLD, METHODS
from test_stage_centers import fixture


class SetupTempoTests(unittest.TestCase):
    def test_all_training_variants_are_prefix_invariant(self):
        packet, xyz, anchors, clock, rest, start = fixture()
        full = readouts(packet, xyz, anchors, clock, rest, start)
        keep = packet < 39
        prefix = clock < 39
        short = readouts(packet[keep], xyz[keep], anchors, clock[prefix], rest, start)
        self.assertEqual(tuple(full), METHODS)
        for name in METHODS:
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
