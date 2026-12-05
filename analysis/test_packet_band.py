import unittest
from types import SimpleNamespace

import numpy as np
from benchmark_packet_band import band_fit, common_radius, minimum_radius
from benchmark_polar_correlation import CONDITIONS
from scipy.optimize import minimize


class PacketBandTests(unittest.TestCase):
    def test_varying_box_widths_match_an_independent_search(self):
        rng = np.random.default_rng(16)
        midpoint = rng.normal(size=16)
        radius = rng.uniform(0, 0.6, len(midpoint))
        radius[0] = 0
        reference = 0.5 * midpoint + rng.normal(size=len(midpoint))
        r, witness, certificate = band_fit(midpoint, reference, radius)
        direct = minimize(
            lambda v: -np.corrcoef(v, reference)[0, 1],
            midpoint,
            method="SLSQP",
            bounds=list(zip(midpoint - radius, midpoint + radius, strict=True)),
            options={"ftol": 1e-13, "maxiter": 300},
        )
        self.assertTrue(direct.success)
        self.assertAlmostEqual(r, -direct.fun, places=9)
        self.assertTrue(np.all(abs(midpoint - witness) <= radius + 1e-12))
        self.assertLess(max(certificate.values()), 1e-8)

    def test_projection_matches_direct_search_over_each_tick(self):
        rng = np.random.default_rng(42)
        static = rng.normal(size=16)
        belt = 0.6 * static + rng.normal(size=len(static))
        radius = 0.23
        r, witness, certificate = band_fit(static, belt, radius)
        # A separate optimizer works in the original 16 coordinates and
        # maximizes correlation directly; it has no affine parameters.
        direct = minimize(
            lambda v: -np.corrcoef(v, belt)[0, 1],
            static,
            method="SLSQP",
            bounds=list(zip(static - radius, static + radius, strict=True)),
            options={"ftol": 1e-13, "maxiter": 300},
        )
        self.assertTrue(direct.success)
        self.assertAlmostEqual(r, -direct.fun, places=9)
        self.assertLessEqual(np.max(abs(witness - static)), radius + 1e-12)
        self.assertLess(max(certificate.values()), 1e-8)
        target = 0.97
        self.assertLess(r, target)
        minimum = minimum_radius(static, belt, target)
        self.assertGreater(minimum, radius)
        self.assertAlmostEqual(band_fit(static, belt, minimum)[0], target, places=8)
        self.assertLess(band_fit(static, belt, minimum - 1e-5)[0], target)
        self.assertAlmostEqual(
            band_fit(static * 3 - 10, belt * 4 + 0.5, 3 * radius)[0], r
        )
        # A second wearer's setup spans are twice as large here. The common
        # width is fitted to their mean maximum, not the mean of the two radii.
        trials = [
            SimpleNamespace(pilot=p, condition=c) for p in (1, 2) for c in CONDITIONS
        ]
        samples = [(t.pilot * static, belt) for t in trials]
        width = common_radius(
            samples, trials, list(range(len(trials))), 2 * minimum + 1e-7, target
        )
        self.assertAlmostEqual(
            (band_fit(static, belt, width)[0] + band_fit(2 * static, belt, width)[0])
            / 2,
            target,
            places=8,
        )

    def test_constant_perfect_and_wrong_sign_inputs(self):
        belt = np.arange(10.0)
        constant = np.full(10, 0.1)
        with self.assertRaises(ValueError):
            band_fit(belt, constant, 0.1)
        with self.assertRaises(ValueError):
            band_fit(belt, belt, -1.0)
        for static in (constant, -belt):
            r, witness, _ = band_fit(static, belt, 6.0)
            self.assertEqual(r, 1.0)
            self.assertAlmostEqual(np.corrcoef(witness, belt)[0, 1], 1)
            self.assertTrue(np.all(abs(witness - static) <= 6.0))
        self.assertIsNone(band_fit(constant, belt, 0)[0])
        self.assertIsNone(minimum_radius(constant, belt))
        self.assertAlmostEqual(band_fit(-belt, belt, 0)[0], -1.0)
        self.assertIsNone(band_fit(-belt, belt, 0.01)[0])
        self.assertEqual(minimum_radius(belt, belt), 0)


if __name__ == "__main__":
    unittest.main()
