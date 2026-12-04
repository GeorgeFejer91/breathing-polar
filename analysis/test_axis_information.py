import unittest
from types import SimpleNamespace

import numpy as np
from benchmark_axis_information import (
    bases,
    fit_models,
    lagged,
    linear_ceiling,
    phase_controls,
    projection_scores,
    training_split,
)


class AxisInformationTests(unittest.TestCase):
    def test_linear_ceiling_equals_affine_correlation_even_with_duplicate_columns(self):
        rng = np.random.default_rng(413)
        x = rng.normal(size=(500, 3))
        y = 0.4 * x[:, 0] - 0.8 * x[:, 2] + rng.normal(3, 0.2, size=len(x))
        design = np.c_[x, x[:, 1], np.ones(len(x))]
        coef = np.linalg.lstsq(design, y, rcond=None)[0]
        result = linear_ceiling(design, y, 27)
        self.assertAlmostEqual(result["r"], np.corrcoef(y, design @ coef)[0, 1])
        self.assertEqual(result["design_rank"], 3)
        self.assertGreater(result["r"], 0.95)
        self.assertLess(result["phase_randomized_p95_r"], 0.25)
        constant = linear_ceiling(np.full((len(y), 1), 0.1), y, 27)
        self.assertEqual(constant["design_rank"], 0)
        self.assertEqual(constant["r"], 0)

    def test_synthetic_known_projection_and_independent_noise(self):
        rng = np.random.default_rng(113)
        x = rng.normal(size=(4000, 3))
        v = np.array([-0.7, 0.3, 0.2])
        y = 5 + x @ v
        whole = {"same": [(x[:1000], y[:1000]), (x[1000:2000], y[1000:2000])]}
        paired = {"same": [(x[1000:2000] - x[:1000], y[1000:2000] - y[:1000])]}
        for fit in fit_models(whole, paired).values():
            good = projection_scores(fit, x[2000:], y[2000:])
            bad = projection_scores(fit, x[2000:], rng.normal(5, 0.8, len(x) - 2000))
            self.assertGreater(good["r"], 0.999)
            self.assertLess(good["level_rmse"], 0.03)
            self.assertLess(abs(bad["r"]), 0.10)
            dx = x[2000:3000] - x[3000:]
            dy = y[2000:3000] - y[3000:]
            self.assertGreater(
                projection_scores(fit, dx, dy, difference=True)["r"], 0.999
            )
        spectrum = np.abs(np.fft.rfft(y - y.mean()))
        null = phase_controls(y, 66)
        np.testing.assert_allclose(
            np.abs(np.fft.rfft(null, axis=0)),
            np.repeat(spectrum[:, None], null.shape[1], axis=1),
            rtol=0,
            atol=1e-10,
        )

    def test_bases_only_use_completed_packets_and_clear_gaps(self):
        n = 400
        p = np.arange(n) * 0.36
        x = np.c_[np.sin(p), np.cos(p), np.ones(n)]
        setup = x[:25]
        t = np.arange(1400) / 10
        cut = 60.01
        full = bases(p, x, setup, t)
        limited = bases(p[p < cut], x[p < cut], setup, t[t < cut])
        for name, value in full.items():
            np.testing.assert_allclose(
                limited[name], value[t < cut], rtol=0, atol=1e-14
            )
        self.assertEqual(full["raw XYZ history"].shape, (len(t), 18))
        np.testing.assert_array_equal(full["raw XYZ"][:4], np.tile(x[0], (4, 1)))
        usable = np.ones(70, dtype=bool)
        usable[30] = False
        recent = lagged(np.arange(70)[:, None], usable)
        self.assertTrue(np.isnan(recent[:20]).all())
        self.assertTrue(np.isnan(recent[30:51]).all())
        np.testing.assert_array_equal(recent[51], [51, 47, 43, 39, 35, 31])

    def test_chronological_fit_excludes_late_training_repeats(self):
        rows = [
            SimpleNamespace(repeat=r, number=i)
            for i, r in enumerate([1, 2, 3, 5, 4, 6], 1)
        ]
        nominal, causal, test = training_split(rows)
        self.assertEqual([t.number for t in nominal], [1, 2, 3, 5])
        self.assertEqual([t.number for t in causal], [1, 2, 3])
        self.assertEqual([t.number for t in test], [4, 6])


if __name__ == "__main__":
    unittest.main()
