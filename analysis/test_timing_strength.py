import unittest
from types import SimpleNamespace

import numpy as np
from benchmark_quiet_components import DIRECT, NORMAL, decompose, direct_levels
from benchmark_timing_strength import (
    PRIMARY,
    RETEST,
    best_correlations,
    fit_strength,
    setup_variants,
)
from polar_stage_centers import PauseSetupTracker, components
from test_stage_centers import fixture


class TimingStrengthTests(unittest.TestCase):
    def test_setup_fits_two_cycles_independently_of_their_baselines(self):
        x = np.cos(np.arange(200) * np.pi / 50)
        d = np.linspace(0.1, 0.9, 200)
        y = d + 0.25 * x + np.repeat([3.0, -5.0], 100)
        fit = fit_strength(d, x, y)
        self.assertAlmostEqual(fit["strength"], 0.25)
        np.testing.assert_allclose(fit["by_breath"], [0.25, 0.25])
        self.assertEqual(fit_strength(d, x * 0, y)["strength"], 1.0)
        self.assertEqual(fit_strength(d, x, d - x)["strength"], 0)
        self.assertEqual(fit_strength(d, x, d + 3 * x)["strength"], 1)
        for bad in (x[:-1], np.where(np.arange(200) == 27, np.nan, x)):
            with self.assertRaises(ValueError):
                fit_strength(d, bad, y)

    def test_signed_hindsight_bounds_against_independent_dense_search(self):
        rng = np.random.default_rng(42)
        d, t, noise = rng.normal(size=(3, 60))
        grid = np.r_[np.linspace(-8, 8, 8001), -1e8, 1e8]
        for y in (d + 0.433 * t, d - 2 * t, -(d + t), t, noise):
            bounded, free = best_correlations(d, t, y)
            levels = d + grid[:, None] * t
            levels -= levels.mean(axis=1, keepdims=True)
            independent = np.sum(levels * (y - y.mean()), axis=1) / (
                np.linalg.norm(levels, axis=1) * np.linalg.norm(y - y.mean())
            )
            for bound, samples in (
                (bounded, independent[(grid >= 0) & (grid <= 1)]),
                (free, independent),
            ):
                self.assertGreaterEqual(bound + 1e-12, max(samples))
                self.assertLess(bound - max(samples), 3e-6)
        self.assertAlmostEqual(best_correlations(d, t, d - 2 * t)[1], 1)
        bounded, free = best_correlations(np.full_like(t, 0.1), t, -t)
        np.testing.assert_allclose([bounded, free], [-1, 1])
        np.testing.assert_allclose(best_correlations(d, np.zeros_like(t), -d), [-1, -1])
        for inputs in (
            (d, t, np.full_like(d, 0.1)),
            (d[:1], t[:1], d[:1]),
            (d * 0, t * 0, d),
        ):
            with self.assertRaises(ValueError):
                best_correlations(*inputs)

    def test_calibration_freezes_before_scoring_and_survives_future_changes(self):
        clock = np.arange(1200) / 10
        windows = [(i + 1, "normal", 1, t, t + 22) for i, t in enumerate((0, 30, 60))]
        d = np.sin(clock * 0.43)
        t = 0.12 * np.cos(clock * 0.71)

        def replay(clock, windows, direct, timing):
            return setup_variants(
                SimpleNamespace(clock=clock, windows=windows),
                {DIRECT: direct, NORMAL: direct + timing},
            )

        waves, fits = replay(clock, windows, d, t)
        cut = clock < 88
        truncated, same = replay(clock[cut], windows, d[cut], t[cut])
        self.assertEqual(fits, same)
        for meth, end in ((PRIMARY, 52), (RETEST, 82)):
            self.assertTrue(np.isnan(waves[meth][clock < end]).all())
            self.assertTrue(np.isfinite(waves[meth][clock >= end]).all())
            np.testing.assert_allclose(waves[meth][cut], truncated[meth])
        # A different third setup may change the third-trial estimate, never the second.
        change = d + np.where(clock >= 60, 2 * t, 0)
        changed, newfits = replay(clock, windows, change, t)
        self.assertEqual(fits[PRIMARY], newfits[PRIMARY])
        np.testing.assert_allclose(
            changed[PRIMARY][clock < 60], waves[PRIMARY][clock < 60]
        )
        with self.assertRaises(ValueError):
            replay(clock, windows[:2], d, t)

    def test_all_timing_strengths_keep_static_high_and_low_levels_on_xyz(self):
        packet, xyz, anchors, clock, rest, start = fixture()
        tracker = PauseSetupTracker.fit(packet, xyz, anchors, clock, rest, start)
        points, history = components(tracker, packet, xyz, clock)
        terms, _ = decompose(
            points, history, tracker.direction, tracker.pause_taps, tracker.pause_gain
        )
        full = 0.5 + terms.sum(axis=1) - tracker.pause_gain * tracker.pause_center
        direct = direct_levels(full, terms)
        for gain in (0, 0.123, 0.591, 1):
            wave = direct + gain * (full - direct)
            for begin, direction in ((26, 1), (38, -1)):
                mask = (clock >= begin) & (clock < begin + 4)
                np.testing.assert_allclose(wave[mask], full[mask], rtol=0, atol=1e-8)
                self.assertLess(np.ptp(wave[mask]), 1e-8)
                self.assertTrue(
                    (wave[mask] > 1).all() if direction > 0 else (wave[mask] < 0).all()
                )
