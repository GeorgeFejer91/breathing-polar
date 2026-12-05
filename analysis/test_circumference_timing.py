import unittest

import numpy as np

from benchmark_circumference_timing import (
    aeration_breaths,
    compare_fixed_gain,
    matched_cycle_ratios,
    packet_prediction,
    reference_balance,
)


class CircumferenceTimingTest(unittest.TestCase):
    def test_prediction_consumes_only_complete_packets(self):
        x = np.arange(60) / 100
        lead = packet_prediction(x, 10, "linear")
        self.assertTrue(np.isnan(lead[:9]).all())
        np.testing.assert_allclose(lead[9:19], 0.14)
        changed = x.copy()
        changed[20:] += 1
        np.testing.assert_array_equal(
            lead[:29], packet_prediction(changed, 10, "linear")[:29]
        )

    def test_both_predictors_keep_a_held_level_without_a_ceiling_or_decay(self):
        x = np.repeat([-4.0, 0.3, 5.2, 5.4, -4.1], 500)
        for mode in ("linear", "consistent"):
            result = packet_prediction(x, 36, mode)
            for start in range(0, len(x), 500):
                np.testing.assert_array_equal(
                    result[start + 100 : start + 500], x[start]
                )

    def test_aeration_has_its_own_turns_and_needs_no_flow_labels(self):
        t = np.arange(5500) / 100
        v = 1 - np.cos(2 * np.pi * t / 4)
        v[t < 2] = np.nan
        rows, scale = aeration_breaths(t, v)
        self.assertEqual(len(rows), 7)
        self.assertGreater(scale, 1.8)
        result = reference_balance(rows, scale)
        self.assertEqual(result["balanced"], result["total"])
        self.assertAlmostEqual(result["median_fall_to_rise"], 1.0, delta=0.01)

    def test_population_gain_uses_development_wearers_only(self):
        labels = ("flow", "aeration -0.25", "aeration 0", "aeration 0.25")
        recordings = [
            {
                "subject": index,
                **{
                    key: {"100 ms latest": {"rise_gain": gain, "fall_gain": gain}}
                    for key in labels
                },
            }
            for index, gain in ((3, 0.8), (6, 0.8), (7, 0.67), (8, 0.32))
        ]
        result = compare_fixed_gain(recordings)
        self.assertEqual(result["gain"], 1.25)
        self.assertEqual(result["reserved_people"], 2)

    def test_comparison_uses_overlapping_breaths_with_separate_reference_levels(self):
        flow = np.r_[np.linspace(0, 1, 150), np.linspace(1, 0.5, 150)]
        aeration = np.r_[np.linspace(0, 2, 150), np.linspace(2, 0, 150)]
        result = matched_cycle_ratios(
            [(100, 400, flow)], [(120, 420, aeration), (420, 720, aeration)]
        )
        self.assertEqual(result, [[0.5, 1.0]])


if __name__ == "__main__":
    unittest.main()
