import unittest

import numpy as np
from benchmark_pilot_baselines import (
    baseline_intervals,
    baseline_setup_readouts,
    measure,
    range_only,
    scaled_belt,
)


def axes(angle):
    return np.column_stack((-np.sin(angle), np.zeros_like(angle), np.cos(angle)))


class PilotBaselineTests(unittest.TestCase):
    def test_baselines_require_unique_ordered_markers_and_no_cue(self):
        labels = [
            "pre_baseline_start",
            "pre_baseline_end",
            "post_baseline_start",
            "post_baseline_end",
        ]
        stamps = np.array([3.0, 183.0, 510.0, 690.0])
        self.assertEqual(
            baseline_intervals(stamps, labels, np.array([183, 270, 509.9, 690])),
            {"pre_baseline": (3, 183), "post_baseline": (510, 690)},
        )
        for cue_time in (3.0, 85.0, 510.0, 689.99):
            with self.assertRaisesRegex(ValueError, "Target samples"):
                baseline_intervals(stamps, labels, np.array([cue_time]))
        for malformed in (labels[:-1], [labels[0], labels[0], *labels[2:]]):
            with self.assertRaisesRegex(ValueError, "Expected one ordered"):
                baseline_intervals(stamps[: len(malformed)], malformed, np.empty(0))
        with self.assertRaisesRegex(ValueError, "overlap"):
            baseline_intervals(stamps[[0, 2, 1, 3]], labels, np.empty(0))

    def test_scaled_belt_interpolates_valid_samples_and_preserves_overrange(self):
        times = np.array([1.0, 1.25, 2.0, 2.25])
        force = np.array([-3.0, 1.0, 3.0, 5.0])
        clock = np.array([0.99, 1.0, 1.125, 1.25, 1.251, 1.999, 2.0, 2.125, 2.25, 2.26])
        calibration = {"center_n": 1.0, "display_min_n": -1.0, "display_max_n": 3.0}
        expected = [np.nan, -0.5, 0.0, 0.5, np.nan, np.nan, 1.0, 1.25, 1.5, np.nan]
        np.testing.assert_allclose(
            scaled_belt(clock, times, force, calibration), expected
        )

    def test_fixed_projections_preserve_headroom_and_stop_on_dropouts(self):
        clock = np.arange(901) / 10
        setup = axes(0.06 * np.sin(np.arange(300) / 10))
        tilt = np.interp(
            clock,
            [0, 5, 18, 19, 40, 45, 70, 90],
            [0, 0.35, 0.35, -0.30, -0.30, 0, 0.02, 0.02],
        )
        keep = (clock < 55.0) | (clock > 60.0)
        waves = range_only(clock[keep], axes(tilt)[keep], setup, clock)
        for y in waves.values():
            upper = y[(clock >= 9) & (clock <= 18)]
            lower = y[(clock >= 24) & (clock <= 40)]
            self.assertGreater(upper.min(), 1)
            self.assertLess(lower.max(), 0)
            self.assertLess(np.ptp(upper), 1e-8)
            self.assertLess(np.ptp(lower), 1e-8)
            self.assertTrue(np.all(np.isnan(y[(clock >= 56) & (clock <= 60)])))
        # Truncation mid-ramp cannot change outputs that were already visible.
        cutoff = 18.6
        for name, shortened in range_only(
            clock[clock < cutoff],
            axes(tilt[clock < cutoff]),
            setup,
            clock[clock < cutoff],
        ).items():
            np.testing.assert_allclose(
                shortened, waves[name][clock < cutoff], rtol=0, atol=1e-12
            )

    def test_baseline_trained_axes_are_hidden_until_setup_and_fixed_after_it(self):
        clock = np.arange(1000) / 10
        initial = axes(0.07 * np.sin(2 * np.pi * 0.18 * clock))
        initial[:, 1] = 0.01 * np.cos(2 * np.pi * 0.12 * clock)
        setup = axes(0.06 * np.sin(np.arange(300) / 10))
        original = baseline_setup_readouts(clock, initial, setup, clock, 0)
        changed = initial.copy()
        changed[clock > 78, :] = axes(np.full(sum(clock > 78), 0.45))
        varied = baseline_setup_readouts(clock, changed, setup, clock, 0)
        for name, y in original.items():
            self.assertTrue(np.isnan(y[clock < 60]).all())
            self.assertTrue(np.isfinite(y[clock >= 60]).all())
            np.testing.assert_array_equal(y[clock <= 78], varied[name][clock <= 78])
            self.assertGreater(
                np.max(np.abs(y[clock > 81] - varied[name][clock > 81])), 1.0
            )
        # An acquisition gap inside the first minute cannot supply a valid setup.
        keep = (clock < 6) | (clock > 8)
        with self.assertRaisesRegex(ValueError, "continuous"):
            baseline_setup_readouts(clock[keep], initial[keep], setup, clock, 0)

    def test_scoring_does_not_join_separated_segments(self):
        clock = np.arange(800) / 10
        reference = 0.5 + 0.3 * np.sin(clock)
        estimates = reference[:, None].copy()
        estimates[390:409] = np.nan
        with self.assertRaisesRegex(ValueError, "continuous shared"):
            measure(reference, estimates)
        estimates[:409] = np.nan
        summary, scores = measure(reference, estimates)
        self.assertEqual(summary["shared_ticks"], 391)
        self.assertEqual(summary["ticks"], 800)
        self.assertAlmostEqual(scores[0]["r"], 1.0)


if __name__ == "__main__":
    unittest.main()
