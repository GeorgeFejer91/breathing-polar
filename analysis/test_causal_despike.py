import unittest

import numpy as np
from benchmark_causal_despike import robust_endpoint, switch_isolated


class CausalDespikeTest(unittest.TestCase):
    def test_short_robust_fit_recovers_ramp_and_level_with_one_spike(self):
        rising = 1.2 + np.arange(30) * 0.2
        noisy = rising.copy()
        noisy[12] += 4
        np.testing.assert_allclose(
            robust_endpoint(noisy, 5)[4:], rising[4:], atol=1e-12
        )
        step = np.repeat([-0.7, 1.8, -0.5], 40)
        filtered = robust_endpoint(step, 7)
        self.assertTrue(np.all(filtered[46:80] == 1.8))
        self.assertTrue(np.all(filtered[86:] == -0.5))
        self.assertGreaterEqual(filtered.min(), -0.7)
        self.assertLessEqual(filtered.max(), 1.8)

    def test_spike_switch_preserves_sustained_steps_and_shallow_reversals(self):
        signal = np.array([-0.7, -0.7, 0.9, -0.7, -0.7, 1.8, 1.8, 1.75, 1.8, 1.8])
        filtered = switch_isolated(signal)
        expected = [-0.7, -0.7, -0.7, -0.7, -0.7, -0.7, 1.8, 1.8, 1.75, 1.8]
        np.testing.assert_allclose(filtered, expected)

    def test_prefix_and_dropout_do_not_borrow_samples_from_later_observations(self):
        first = np.array([-0.7, -0.6, 1.2, -0.6, -0.7, np.nan, 2.3, 2.3, 2.3])
        later = np.array([8.0, 1.0, -8.0, -3.0])
        for filter_signal in (lambda x: robust_endpoint(x, 5), switch_isolated):
            a = filter_signal(first)
            np.testing.assert_equal(a, filter_signal(np.r_[first, later])[: len(first)])
            self.assertTrue(np.isnan(a[5]))
            self.assertEqual(a[6], 2.3)


if __name__ == "__main__":
    unittest.main()
