import unittest

import numpy as np
from benchmark_polar_cycle_offsets import (
    HZ,
    candidate_offset,
    cycle_offset,
    episode_bank,
    oracle_offsets,
    simulation,
)


class PolarCycleOffsetTests(unittest.TestCase):
    def test_swing_check_preserves_a_peak_only_change(self):
        baseline = np.array([[0.2, 0.9], [0.0, 0.0]])
        changed = baseline + [[0.0, 1.0], [1.0, 1.0]]
        self.assertIsNone(
            candidate_offset(baseline, changed, 0.8, 0.45, match_swing=True)
        )
        self.assertEqual(
            candidate_offset(baseline, changed, 0.8, 0.45, match_swing=False), 0.8
        )

    def test_holds_keep_the_offset_and_gap_requires_new_baseline(self):
        start = np.array([[0.25, 0.9], [0.0, 0.0]])
        leaned = start + [[0.8, 0.8], [1.0, 1.0]]
        farther = leaned + [[0.8, 0.8], [1.0, 1.0]]
        offset, updates = cycle_offset(
            90,
            [(10, 1, start), (20, 1, leaned), (79, 2, farther)],
            0.8,
            0.45,
        )
        self.assertEqual(updates, [20])
        np.testing.assert_array_equal(offset[:20], 0)
        np.testing.assert_array_equal(offset[20:], 0.8)

    def test_later_samples_do_not_change_previously_emitted_levels(self):
        time = np.arange(600) / HZ
        depth = 0.5 + 0.34 * np.sin(time)
        side = np.interp(time, [20, 34, 60], [0, 1.2, 1.2])
        height = depth + 0.8 * side
        cutoff = 420
        full, _, available = episode_bank(time, height, side, 0, 0.8)
        prefix, _, first = episode_bank(
            time[:cutoff], height[:cutoff], side[:cutoff], 0, 0.8
        )
        np.testing.assert_array_equal(full[:cutoff], prefix)
        self.assertEqual(
            first,
            {
                kind: [tick for tick in ticks if tick < cutoff]
                for kind, ticks in available.items()
            },
        )

    def test_simulation_exposes_the_posture_ambiguity_and_preserves_a_held_rise(self):
        cases = simulation()
        name = "matched swing · 0.45 · 1.00"
        lean = cases["gradual lean"][name]
        deliberate = cases[
            "deliberate shift with an indistinguishable sideways change"
        ][name]
        self.assertAlmostEqual(lean["later_held_median_error"], 0)
        self.assertAlmostEqual(deliberate["later_held_median_error"], -0.96)
        self.assertAlmostEqual(lean["deliberate_held_rise"], 0.12)
        self.assertAlmostEqual(deliberate["deliberate_held_rise"], 0.12)
        self.assertEqual(lean["later_held_width"], 0)
        self.assertAlmostEqual(lean["low_held_median_error"], 0)
        self.assertEqual(lean["low_held_width"], 0)

    def test_oracle_offsets_can_remove_exactly_a_known_piecewise_bias(self):
        truth = np.array([0.0, 0.5, 1.0, 0.5, 0.0, 0.5, 1.0, 0.5])
        polar = truth + np.repeat([0.0, 0.4], 4)
        self.assertAlmostEqual(oracle_offsets(polar, truth, [4]), 1)
        self.assertAlmostEqual(
            oracle_offsets(polar, truth, []), np.corrcoef(polar, truth)[0, 1]
        )


if __name__ == "__main__":
    unittest.main()
