import unittest

import numpy as np
from benchmark_polar_coupling_transfer import agreed_coupling, best_columns


class PolarCouplingTransferTest(unittest.TestCase):
    def test_agreement_preserves_only_the_shared_sign_and_magnitude(self):
        self.assertEqual(agreed_coupling(0.35, 0.65), 0.35)
        self.assertEqual(agreed_coupling(-0.65, -0.35, -0.5), -0.35)
        self.assertEqual(agreed_coupling(-0.65, 0.35), 0)
        self.assertEqual(agreed_coupling(0.35, 0.0), 0)

    def test_hindsight_coupling_can_be_frozen_or_chosen_on_each_trial(self):
        correlation = np.array([[0.7, 0.9, 0.8], [0.7, 0.6, 0.9]])
        frozen, per_trial = best_columns(correlation)
        self.assertEqual(frozen, 2)
        np.testing.assert_array_equal(per_trial, [1, 2])
