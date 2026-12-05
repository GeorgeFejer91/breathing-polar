import unittest

import numpy as np
from scipy.signal import lfilter

from benchmark_cebs_coupling import inverse_highpass


class CebsCouplingTest(unittest.TestCase):
    def test_exact_inverse_retains_high_and_low_holds(self):
        levels = np.repeat([0.0, 1.5, -0.5], 40)
        alpha = np.exp(-2 * np.pi * 0.5 / 10)
        observed = lfilter([alpha, -alpha], [1, -alpha], levels)
        np.testing.assert_allclose(inverse_highpass(observed, 0), levels, atol=1e-12)

    def test_matching_a_nonzero_highpass_retains_decay(self):
        levels = np.repeat([0.0, 1.0], 40)
        alpha = np.exp(-2 * np.pi * 0.5 / 10)
        observed = lfilter([alpha, -alpha], [1, -alpha], levels)
        recovered = inverse_highpass(observed, 0.05)
        self.assertLess(recovered[-1], 0.4)
        self.assertGreater(recovered[40], 0.95)
