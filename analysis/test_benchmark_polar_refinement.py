import unittest

import numpy as np

from benchmark_polar_refinement import endpoint_speed, evidence_bank, guarded, qualifies


class PolarRefinementTest(unittest.TestCase):
    def test_quadratic_endpoint_derivative_uses_physical_units(self):
        time = np.arange(60) / 10
        wave = .2 + .3 * time + .1 * time ** 2
        speed = endpoint_speed(wave, 12, 2, .2)
        self.assertTrue(np.isnan(speed[:11]).all())
        np.testing.assert_allclose(speed[11:], .3 + .2 * (time[11:] + .2), atol=1e-10)

    def test_prefix_and_dropout_are_preserved_by_every_estimator_and_guard(self):
        rng = np.random.default_rng(42)
        wave = .5 + .18 * np.sin(np.arange(345) / 11) + rng.normal(0, .003, 345)
        wave[82:95] = np.nan
        full = dict(evidence_bank(wave))
        prefix = dict(evidence_bank(wave[:165]))
        self.assertTrue(full)
        self.assertEqual(full.keys(), prefix.keys())
        for key in full:
            with self.subTest(key=key):
                np.testing.assert_allclose(full[key][:165], prefix[key], atol=1e-10)
                self.assertTrue(np.isnan(full[key][82:95]).all())
                result = guarded(full[key], (.25, 2, 8, 15))
                np.testing.assert_array_equal(result[:165], guarded(prefix[key], (.25, 2, 8, 15)))
                self.assertTrue(np.all(result[82:95] == -1))

    def test_guardrails_reject_lost_coverage_and_extra_false_flips(self):
        base = dict(balanced_accuracy=.70, event_f1=.58, f1_1s=.40, extra_per_min=8.,
                    brief_per_min=2., coverage=1.)
        improved = dict(base, f1_1s=.45)
        self.assertTrue(qualifies(improved, base))
        self.assertFalse(qualifies(dict(improved, brief_per_min=2.6), base))
        self.assertFalse(qualifies(dict(improved, coverage=.92), base))
