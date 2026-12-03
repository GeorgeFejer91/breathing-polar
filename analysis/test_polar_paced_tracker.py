import unittest

import numpy as np
from benchmark_polar_correlation import NAMES, ROOT, load_trials, setup_features
from benchmark_polar_only import signals
from polar_paced_tracker import (
    HarmonicReadout,
    PolarTiltViews,
    paced_setup_cue,
    setup_fit,
)
from polar_signal_processing import recursive_tangent_projection, trailing_mean


class CausalPacedTrackerTest(unittest.TestCase):
    def test_packet_views_match_batch_including_reset_and_packet_tail(self):
        rng = np.random.default_rng(42)
        xyz = np.array([-0.31, 0.75, 0.58]) + rng.normal(0, 0.04, (500, 3))
        setup = xyz[:300]
        views = PolarTiltViews()
        views.fit_uncued(setup)

        def tangent(orientation):
            return recursive_tangent_projection(orientation, np.array([-1.0, 0.0, 0.0]), 4, 8)

        span = max(0.005, 1.4 * np.ptp(np.quantile(tangent(signals(setup)[0]), [0.05, 0.95])))
        self.assertAlmostEqual(views.span, span)
        for rows in (xyz[300:450], xyz[450:]):
            orientation = signals(rows)[0]
            expected = (
                np.column_stack(
                    (
                        (trailing_mean(orientation, 60)[:, 0] - orientation[:, 0]) / 0.04,
                        tangent(orientation) / span,
                    )
                )
                + 0.5
            )
            actual = []
            for row in rows:
                packet = np.tile(row * 1000, (36, 1))
                packet[:24] = rng.normal(0, 1000, (24, 3))
                actual.append(views.step(packet, 0.75))
            np.testing.assert_allclose(actual, expected, atol=1e-10)
            self.assertTrue(np.isnan(views.step(None, 0.751)).all())
        with self.assertRaises(ValueError):
            views.step(np.zeros((36, 3)), -0.001)

    def test_reference_roles_prefix_invariance_and_sensor_phase(self):
        n = np.arange(600)
        phase = 2 * np.pi * 0.1 * n / 10
        setup = 0.5 + 0.2 * np.column_stack((np.sin(phase[:200]), np.cos(phase[:200])))
        setup[:3] = np.nan

        readout = HarmonicReadout()
        readout.fit_paced(setup)
        weights = readout.weights.copy()
        for phase_offset in (0.0, np.pi, 1.15):
            levels = 0.5 + 0.2 * np.column_stack((np.sin(phase + phase_offset), np.cos(phase + phase_offset)))
            readout.reset()
            whole = np.array([readout.step(row) for row in levels])
            self.assertGreater(np.corrcoef(whole[300:], np.sin(phase[300:] + phase_offset))[0, 1], 0.9)
            self.assertTrue(np.isnan(readout.step([np.nan, 0.5])))
            np.testing.assert_array_equal(whole[:71], [readout.step(row) for row in levels[:71]])
        readout.reset()
        np.testing.assert_array_equal([readout.step([0.6, 0.7]) for _ in range(400)], 0.5)
        np.testing.assert_array_equal(readout.weights, weights)

    def test_setup_fit_and_streaming_scores_match_released_inputs(self):
        trials = load_trials(ROOT / "docs/replay", include_setup=True)
        for pilot in (1, 2):
            setup, later = [t for t in trials if t.pilot == pilot][:2]
            names = ("fixedX", "uncuedPCA")
            columns = [NAMES.index(n) for n in names]
            features = setup_features(setup, names, 0.1, 20.0, 0.20, False)
            readout = HarmonicReadout(motion_guard=False)
            readout.fit_paced(setup.inputs[:200, columns], first_tick_s=setup.elapsed_ms[0] / 1000)
            batch_weights = setup_fit(features, paced_setup_cue(setup.elapsed_ms / 1000), 200, 0.003)
            np.testing.assert_allclose(readout.weights, batch_weights, atol=1e-10)
            stream = np.array([readout.step(v) for v in later.inputs[:, columns]])
            features = setup_features(later, names, 0.1, 20.0, 0.20, False)
            proj = features @ batch_weights
            cos, sin = np.hsplit(features, 2)
            wc, ws = np.split(batch_weights, 2)
            expected = 0.5 + 0.20 * proj / np.maximum(0.10, np.hypot(proj, sin @ wc - cos @ ws))
            np.testing.assert_allclose(stream, expected, atol=1e-10)

            # Remove Vernier, the recorded target and every paired-calibration
            # projection. Setup weights and every emitted sample must survive.
            for trial in (setup, later):
                trial.references[:] = np.nan
                trial.inputs[:, [i for i in range(len(NAMES)) if i not in columns]] = np.nan
            stripped = HarmonicReadout(motion_guard=False)
            stripped.fit_paced(setup.inputs[:200, columns], first_tick_s=setup.elapsed_ms[0] / 1000)
            np.testing.assert_array_equal(stripped.weights, readout.weights)
            np.testing.assert_array_equal([stripped.step(v) for v in later.inputs[:, columns]], stream)

    def test_motion_guard_settles_and_off_rate_fallback_follows_input(self):
        from benchmark_polar_correlation import packet_challenge

        rows = packet_challenge()
        for row in rows:
            if row["fallback"] and row["bpm"] > 6:
                self.assertGreater(row["target_r"], 0.65)
            if row["guard"] and row["noise_mg"] == 0.2:
                self.assertLess(row["hold_peak_20_to_40s"], 0.02)


if __name__ == "__main__":
    unittest.main()
