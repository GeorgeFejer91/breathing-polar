import unittest

import numpy as np
from benchmark_blind_axes import blind_readouts, joint_rotation, sobi_axis
from benchmark_pilot_baselines import baseline_setup_readouts


class BlindAxesTests(unittest.TestCase):
    def test_joint_rotation_recovers_three_common_covariance_axes(self):
        rng = np.random.default_rng(42)
        basis, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        matrices = np.array(
            [
                basis @ np.diag(row) @ basis.T
                for row in [[1, -0.5, 0.1], [0.2, 0.9, 0.3], [0.35, -0.6, 0.4]]
            ]
        )
        rot = joint_rotation(matrices)
        rotated = rot.T @ matrices @ rot
        np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(
            rotated[:, np.triu_indices(3, 1)[0], np.triu_indices(3, 1)[1]], 0, atol=1e-9
        )

    def test_selector_extracts_breathing_band_from_a_nonorthogonal_mixture(self):
        t = np.arange(600) / 10
        sources = np.column_stack([np.sin(2 * np.pi * f * t) for f in (0.20, 1.1, 2.0)])
        mixing = np.array([[0.7, 0.2, -0.6], [0.2, 1.5, 0.8], [0.1, -0.8, 1.4]])
        data = sources @ mixing
        axis, diagnostic = sobi_axis(data)
        self.assertGreater(abs(np.corrcoef(data @ axis, sources[:, 0])[1, 0]), 0.999)
        self.assertGreater(
            diagnostic["band_power_shares"][diagnostic["selected"]], 0.999
        )
        with self.assertRaisesRegex(ValueError, "little setup movement"):
            sobi_axis(np.zeros_like(data))

    def test_fixed_levels_survive_holds_gaps_and_future_packet_changes(self):
        clock = np.arange(1450) / 10
        t = clock
        quiet = 0.025 * np.sin(2 * np.pi * 0.2 * t)
        angle = np.where(t < 64, quiet, np.where(t < 90, 0.24, -0.25))
        # Two independent small nuisance axes during setup keep the three-channel
        # covariance full rank. The scored plateaus use constant physical vectors.
        sideways = np.where(t < 60, 0.003 * np.sin(2 * np.pi * 1.4 * t), 0)
        radius = np.where(t < 60, 1 + 0.0007 * np.sin(2 * np.pi * 2 * t), 1)
        xyz = (
            np.column_stack((-np.sin(angle), sideways, np.cos(angle))) * radius[:, None]
        )
        keep = (t < 110) | (t >= 114)
        args = (clock[keep], xyz[keep], xyz[:300], clock, 0)
        waves, selector = blind_readouts(*args)
        published = baseline_setup_readouts(*args)
        np.testing.assert_allclose(
            waves["band_pca_tilt_1"], published["band_range_scale"]
        )
        cutoff = 100
        past = t[keep] <= cutoff
        prefix, shortened_selector = blind_readouts(
            args[0][past], args[1][past], args[2], clock[clock <= cutoff], 0
        )
        self.assertEqual(selector, shortened_selector)
        for name, wave in waves.items():
            np.testing.assert_allclose(
                prefix[name], wave[clock <= cutoff], atol=0, rtol=0
            )
            self.assertTrue(np.all(np.isnan(wave[t < 60])))
            high, low = wave[(t >= 68) & (t < 89)], wave[(t >= 94) & (t < 109)]
            self.assertGreater(np.min(high), 1)
            self.assertLess(np.max(low), 0)
            self.assertLess(np.ptp(high), 1e-7)
            self.assertLess(np.ptp(low), 1e-7)
            self.assertTrue(np.isnan(wave[(t >= 111) & (t < 114)]).all())
            self.assertAlmostEqual(wave[t == 114].item(), low[-1], places=7)
        for mode in ("tilt", "xyz"):
            base, high_gain = [waves[f"sobi_{mode}_{gain}"] for gain in ("1", "1.4")]
            np.testing.assert_allclose(high_gain - 0.5, 1.4 * (base - 0.5))
        missing_setup = (t < 30) | (t > 32)
        with self.assertRaisesRegex(ValueError, "continuous"):
            blind_readouts(
                clock[missing_setup], xyz[missing_setup], xyz[:300], clock, 0
            )


if __name__ == "__main__":
    unittest.main()
