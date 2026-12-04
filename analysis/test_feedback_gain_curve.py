import unittest

import numpy as np
from benchmark_feedback_gain_curve import (
    apply_curve,
    fit_normal_breaths,
    gain_curve,
    monotone_ceiling,
)
from scipy.optimize import nnls


class FeedbackGainCurveTests(unittest.TestCase):
    def test_only_the_two_setup_breaths_determine_the_frozen_gain(self):
        clock = np.arange(600) / 10
        level = 0.6 + 0.2 * np.sin(0.2 * np.pi * clock)
        window = (2, "normal", 1, 10.0, 50.0)
        expected = fit_normal_breaths(clock, level, window, affine=True)
        self.assertAlmostEqual(expected["tail_slope"], 1.25)
        level[(clock < 10) | (clock >= 30)] = np.nan
        self.assertEqual(
            fit_normal_breaths(clock, level, window, affine=True), expected
        )
        keep = clock != 15
        with self.assertRaises(ValueError):
            fit_normal_breaths(clock[keep], level[keep], window, affine=True)

    def test_setup_freezes_positive_slopes_and_uncapped_holds(self):
        phase = np.arange(200) * np.pi / 50
        cue = 0.5 + 0.25 * np.sin(phase)
        level = 0.7 + 0.25 * np.sin(phase) ** 3
        fit = gain_curve(level, cue)
        slopes = np.diff(fit["y"]) / np.diff(fit["x"])
        self.assertTrue(np.all((slopes >= 0.5 - 1e-12) & (slopes <= 2 + 1e-12)))
        self.assertAlmostEqual(apply_curve(fit["x"][2], fit), 0.5)
        for start in [-5.0, 3.0]:
            held = apply_curve(np.repeat([start, start + 1], 40), fit)
            self.assertAlmostEqual(held[-1] - held[0], 1)
            self.assertEqual(np.ptp(held[:40]), 0)
            self.assertEqual(np.ptp(held[40:]), 0)
        affine = gain_curve(2 * cue + 1, cue, affine=True)
        np.testing.assert_allclose(apply_curve(2 * cue + 1, affine), cue, atol=1e-13)
        for x, y in ((level[1:], cue[1:]), (level * np.nan, cue), (np.ones(200), cue)):
            with self.assertRaises(ValueError):
                gain_curve(x, y)

    def test_monotone_bound_with_ties_matches_independent_step_basis(self):
        rng = np.random.default_rng(763)
        x = rng.integers(0, 11, 34)
        steps = (x[:, None] >= np.unique(x)[None, 1:]).astype(float)
        steps -= steps.mean(axis=0)
        for y in (rng.normal(size=x.size), x + rng.normal(size=x.size), -x, x**3):
            centered = y - np.mean(y)
            weights, _ = nnls(steps, centered)
            fitted = steps @ weights
            expected = (
                np.corrcoef(fitted, y)[0, 1]
                if np.any(weights)
                else max(np.corrcoef(column, y)[0, 1] for column in steps.T)
            )
            self.assertAlmostEqual(monotone_ceiling(x, y), expected)
        self.assertLess(monotone_ceiling(x, -x), 0.0)
        self.assertEqual(monotone_ceiling([0, 0, 1, 1], [1, -1, 1, -1]), 0.0)
        for level, belt in (
            ([], []),
            ([1, 1], [2, 3]),
            ([1, 2], [3, 3]),
            ([1, 2], [2]),
            ([1, np.nan], [3, 4]),
        ):
            with self.assertRaises(ValueError):
                monotone_ceiling(level, belt)
