import unittest

import numpy as np
from benchmark_torso_span_placement import MARKERS, SPANS, estimate, mix, spans


class TorsoSpanPlacementTests(unittest.TestCase):
    def test_four_sided_loop_uses_same_side_flanks(self):
        xyz = {marker: np.zeros((1, 3)) for marker in MARKERS}
        xyz.update(
            {
                "L4_3": np.array([[-100.0, 0, 0]]),
                "L7_3": np.array([[100.0, 0, 0]]),
                "L13_4": np.array([[-100.0, 160, 0]]),
                "L11_4": np.array([[100.0, 160, 0]]),
            }
        )
        tracks = mix(spans(xyz))
        np.testing.assert_array_equal(tracks["paired_flanks"], [160])
        np.testing.assert_array_equal(tracks["four_sided_loop"], [180])
        rotated = {
            key: points[:, (1, 0, 2)] * [-1, 1, 1] + [10, 20, -40]
            for key, points in xyz.items()
        }
        for key, value in mix(spans(rotated)).items():
            np.testing.assert_array_equal(value, tracks[key])

    def test_positive_mixture_keeps_changes_from_an_individual_flank(self):
        direct = {name: np.full(3, 200.0) for name in SPANS}
        direct["left_flank"] = np.array([200.0, 204, np.nan])
        tracks = mix(direct)
        np.testing.assert_array_equal(tracks["middle_back"], [200, 200, 200])
        np.testing.assert_array_equal(tracks["back_and_flanks_50"], [200, 201, np.nan])

    def test_settled_levels_stay_steady_and_preserve_both_directions_beyond_setup(self):
        values = np.repeat([200.0, 213, 192, 220], 200)
        output = estimate({"middle_back": values}, {"middle_back": (200.0, 4.0)})
        signal = output["middle_back"]
        for index, expected in enumerate((0, 13, -8, 20)):
            tail = signal[200 * index + 150 : 200 * (index + 1)]
            self.assertLess(float(np.ptp(tail)), 1e-8)
            self.assertAlmostEqual(float(np.median(tail)), expected, delta=0.25)
