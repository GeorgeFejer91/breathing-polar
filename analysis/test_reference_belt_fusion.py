import unittest

import numpy as np
from benchmark_reference_belt_fusion import (
    DELAYS,
    WEIGHTS,
    choose_recipe,
    correlation_grid,
    fuse,
    quiet_sections,
    split_people,
)


class ReferenceBeltFusionTests(unittest.TestCase):
    def test_grid_recovers_known_mix_of_current_and_delayed_samples(self):
        rng = np.random.default_rng(42)
        signals = rng.normal(size=(90, 2))
        first = max(DELAYS)
        recipe = (0.25, 4, 1)
        reference = (
            0.25 * signals[first - 4 : -4, 0] + 0.75 * signals[first - 1 : -1, 1]
        )
        scores = correlation_grid(reference, signals)
        self.assertEqual(choose_recipe(scores), recipe)
        self.assertAlmostEqual(np.max(scores), 1.0)
        np.testing.assert_allclose(fuse(signals, recipe), reference)

    def test_altered_later_input_never_changes_an_earlier_output(self):
        signals = np.full((110, 2), 1.8)
        signals[40:] = -0.65
        revised = signals.copy()
        revised[70:] = 99
        recipe = (0.25, 4, 1)
        before, after = (fuse(x, recipe) for x in (signals, revised))
        np.testing.assert_array_equal(before[:60], after[:60])
        np.testing.assert_allclose(before[:30], 1.8)
        np.testing.assert_allclose(before[34:], -0.65)
        self.assertIn(0.25, WEIGHTS)

    def test_quiet_sections_keep_complete_high_and_low_windows_once(self):
        reference = np.r_[np.ones(41), np.full(120, 0.5), np.zeros(80)]
        self.assertEqual(
            quiet_sections(reference),
            # The percentile span can tolerate the first two transition ticks.
            {"high": [slice(0, 40)], "low": [slice(159, 199), slice(199, 239)]},
        )

    def test_split_is_deterministic_stratified_and_disjoint(self):
        people = [f"{g}_P_{i}" for g in ("A", "P") for i in range(1, 13)]
        development, reserve = split_people(reversed(people))
        self.assertEqual(
            development, [f"{g}_P_{i}" for g in ("A", "P") for i in (3, 6, 9, 12)]
        )
        self.assertEqual(set(reserve), set(people) - set(development))
