import unittest

import numpy as np
from benchmark_paired_breaths import (
    STAGE_COMPARISON,
    paired_observations,
    representative_depth_pair,
    summary,
)


class PairedBreathsTests(unittest.TestCase):
    def setUp(self):
        self.times = [np.arange(400) / 10 + offset for offset in (0.02, 0.08)]
        self.belts = [
            0.5 + amp * np.sin((time - delay) * 2 * np.pi / 10)
            for time, amp, delay in zip(
                self.times, [0.35, 0.19], [0.6, 0.0], strict=True
            )
        ]

    def test_signed_changes_on_two_native_clocks_and_missing_output(self):
        rows = paired_observations(self.times, self.belts, self.belts)
        result = summary(rows)
        self.assertEqual(result["all_four_other_landmarks_within_1s"], 4)
        for row in rows:
            np.testing.assert_array_equal(row["at_own_turns"], row["reference"])
            self.assertAlmostEqual(row["at_belt_turns"], 0.32, places=2)
            self.assertAlmostEqual(row["reference"][1], 0.6, delta=0.08)
            np.testing.assert_array_equal(
                row["matched_using_belt"], row["at_own_turns"]
            )
        missing = [self.belts[0], np.full(400, np.nan)]
        none = summary(paired_observations(self.times, self.belts, missing))
        marks = none["at_own_turns"]["depth"]
        self.assertEqual(marks["material_reference_pairs"], 4)
        self.assertEqual(marks["material_available"], 0)
        self.assertEqual(marks["material_correct_and_resolved"], 0)
        self.assertIsNone(marks["slope"])

    def test_extra_peak_counts_as_ambiguous_and_keeps_reference_denominator(self):
        x = self.belts[0].copy()
        x += 0.7 * np.exp(-0.5 * ((self.times[0] - 15.6) / 0.25) ** 2)
        rows = paired_observations(self.times, self.belts, [x, self.belts[1]])
        self.assertEqual(rows[1]["own_status"], ("multiple turns", "unique"))
        self.assertNotIn("at_own_turns", rows[1])
        self.assertIn("matched_using_belt", rows[1])
        self.assertAlmostEqual(rows[1]["at_belt_turns"], rows[1]["reference"][0])
        counts = summary(rows)
        self.assertEqual(counts["at_own_turns"]["depth"]["available_pairs"], 3)
        self.assertEqual(counts["matched_using_belt"]["depth"]["available_pairs"], 4)

    def test_representative_tie_uses_belt_and_trial_order_even_when_polar_is_missing(
        self,
    ):
        complete = paired_observations(
            self.times, self.belts, self.belts, retain_depths=True
        )
        missing = [self.belts[0], np.full(400, np.nan)]
        absent = paired_observations(
            self.times, self.belts, missing, retain_depths=True
        )
        for i, d in enumerate((0.1, 0.2, 0.4, 0.9)):
            for rows in (complete, absent):
                rows[i]["reference"][0] = d
                rows[i]["belt_depths"] = [0.5 + d, 0.5]
        # .2 and .4 lie equally close to the median .3. Trial 12 comes first.
        keys = [
            {"trial5": trial, "slot": i + 1} for i, trial in enumerate((31, 32, 12, 14))
        ]
        parent, pause = STAGE_COMPARISON
        chosen = representative_depth_pair(keys, {parent: complete, pause: absent})
        self.assertEqual(
            (chosen["trial5"], chosen["slot"], chosen["belt_delta"]), (12, 3, 0.4)
        )
        self.assertEqual(chosen["belt_depths"], [0.9, 0.5])
        self.assertIsNone(chosen["methods"][pause]["at_own_delta"])
        self.assertIsNone(chosen["methods"][pause]["at_belt_delta"])


if __name__ == "__main__":
    unittest.main()
