from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from benchmark_polar_only import cued_waveforms, lag_diagnostic, packet_grid, waveform_bank


class PolarOnlyReplayTest(unittest.TestCase):
    def test_packets_are_never_used_early_and_go_stale(self):
        time = np.arange(60) / 10
        x = np.arange(9).reshape(3, 3).astype(float)
        grid, fresh, updates = packet_grid(np.array([.36, .72, 3.14]), x, time, .45)
        np.testing.assert_array_equal(grid[3], 0)
        np.testing.assert_array_equal(grid[4], x[0])
        np.testing.assert_array_equal(grid[7], x[0])
        np.testing.assert_array_equal(grid[8], x[1])
        self.assertFalse(fresh[12])
        self.assertTrue(updates[32])

    def test_all_acc_only_waves_have_invariant_prefixes(self):
        t = np.arange(600) / 10
        xyz = [.1, -.2, .95] + np.sin(t * .6)[:, None] * [.04, -.03, .02]
        xyz += np.random.default_rng(42).normal(0, .001, xyz.shape)
        fresh = np.ones(len(xyz), dtype=bool)
        fresh[235:248] = False
        variant = xyz.copy()
        variant[312:] *= -5
        for setup in (None, xyz[:150]):
            waves = waveform_bank(xyz, fresh, setup)
            prefix = waveform_bank(xyz[:312], fresh[:312], setup)
            modified = waveform_bank(variant, fresh, setup)
            self.assertTrue(waves)
            self.assertEqual(waves.keys(), prefix.keys())
            for key, wave in waves.items():
                with self.subTest(key=key):
                    np.testing.assert_allclose(wave[:312], prefix[key], rtol=1e-8, atol=1e-9)
                    np.testing.assert_allclose(wave[:312], modified[key][:312], rtol=1e-8, atol=1e-9)
                    self.assertTrue(np.all(np.isnan(wave[~fresh])))

    def test_paced_setup_ignores_all_later_cues_and_publishes_only_after_setup(self):
        t = np.arange(600) / 10
        cue = np.sin(t * .6)
        xyz = [.1, -.2, .95] + cue[:, None] * [.04, -.03, .02]
        fresh = np.ones(len(xyz), dtype=bool)
        setup = np.arange(len(t)) < 200
        altered = cue.copy()
        altered[~setup] = 50
        variants = [cued_waveforms(xyz, fresh, altered, setup),
                    cued_waveforms(xyz, fresh, 3 * cue + 7, setup),
                    cued_waveforms(xyz[:400], fresh[:400], cue[:400], setup[:400])]
        waves = cued_waveforms(xyz, fresh, cue, setup)
        self.assertTrue(waves)
        for key, wave in waves.items():
            for variant in variants:
                np.testing.assert_allclose(wave[:len(variant[key])], variant[key], atol=1e-10)
            self.assertTrue(np.isnan(wave[setup]).all())

    def test_positive_lag_means_the_polar_estimate_is_later(self):
        angle = np.arange(400) * .06
        self.assertAlmostEqual(lag_diagnostic(np.sin(angle), np.sin(angle - .42), np.ones(400, bool)), .7)
