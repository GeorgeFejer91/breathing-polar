import unittest

import numpy as np
from benchmark_circumference_setup_weights import setup_weights


class CircumferenceSetupWeightsTest(unittest.TestCase):
    def test_setup_balance_equalizes_the_two_motions_without_a_reference(self):
        time = np.arange(2000) / 100
        chest = np.sin(time * 2 * np.pi / 4)
        waist = 3 * chest
        weights, _ = setup_weights(time, np.column_stack((chest, waist)))
        self.assertAlmostEqual(weights["balanced setup spans"], 0.75)
        self.assertAlmostEqual(weights["half toward balance"], 0.50)

    def test_short_variability_fit_falls_back_when_setup_has_too_few_breaths(self):
        time = np.arange(200) / 100
        tapes = np.column_stack((time, 3 * time))
        weights, accepted = setup_weights(time, tapes)
        self.assertFalse(accepted)
        self.assertEqual(
            weights["short variability with fallback"], weights["25% chest"]
        )

    def test_frozen_balanced_weights_keep_a_constant_high_or_low_input(self):
        time = np.arange(2000) / 100
        chest = np.cos(time * 2 * np.pi / 4)
        weights, _ = setup_weights(time, np.column_stack((chest, 3 * chest)))
        w = weights["balanced setup spans"]
        holds = np.repeat([[-5, -12], [8, 24]], 400, axis=0) @ [w, 1 - w]
        self.assertTrue(np.all(holds[:400] == holds[0]))
        self.assertTrue(np.all(holds[400:] == holds[-1]))
        self.assertLess(holds[0], -2)
        self.assertGreater(holds[-1], 2)
