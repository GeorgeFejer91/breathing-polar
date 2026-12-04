import unittest

import numpy as np
from benchmark_reference_endpoints import (
    PRIMARY,
    Observation,
    native_endpoints,
    summarize,
)


class ReferenceEndpointsTests(unittest.TestCase):
    def test_irregular_source_timestamps_and_half_open_edges(self):
        time = np.array(
            [
                -0.002,
                0.02,
                0.10,
                0.45,
                0.5,
                1.2,
                1.8,
                2.2,
                2.7,
                3.20,
                3.50,
                3.85,
                3.99,
                4.0,
            ]
        )
        force = time.copy()
        force[[0, -1]] = 900
        endpoints, counts, shape, turns = native_endpoints(time, force, 0.25)
        self.assertEqual(counts[PRIMARY], (3, 3))
        self.assertAlmostEqual(endpoints[PRIMARY], 3.85 - 0.10)
        self.assertAlmostEqual(
            endpoints["0.5s mean"], (3.50 + 3.85 + 3.99 - 0.02 - 0.10 - 0.45) / 3
        )
        self.assertEqual((shape, turns), ("both_halves_follow_net", 0))

        endpoints, _, shape, _ = native_endpoints(
            time[time < 3.5], force[time < 3.5], 0.25
        )
        self.assertTrue(np.isnan(endpoints[PRIMARY]))
        self.assertEqual(shape, "missing")

    def test_net_increase_with_material_reversal_and_missing_polar(self):
        t = np.arange(0.04, 4, 0.1)
        force = np.interp(t, [0, 1.9, 2.1, 4], [0, 0.4, 0.4, 0.1])
        original = 0.12
        ends, counts, shape, turns = native_endpoints(t, force, original)
        self.assertEqual((shape, turns), ("material_reversal", 1))
        row = Observation(original, -0.1, ends, counts, shape, turns)
        untracked = Observation(original, np.nan, ends, counts, shape, turns)
        result = summarize([row, untracked], "small")
        self.assertEqual(
            result["stable_all_six"],
            {"windows": 2, "polar_covered": 1, "polar_correct": 0},
        )
        native = result["native"][PRIMARY]
        self.assertEqual(
            (native["covered"], native["sign_same"], native["polar_covered"]), (2, 2, 1)
        )
        self.assertEqual(result["shape"]["material_reversal"]["windows"], 2)
