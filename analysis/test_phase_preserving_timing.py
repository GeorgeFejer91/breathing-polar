import unittest

import numpy as np
from benchmark_phase_preserving_timing import (
    delayed_branch,
    reflected_filters,
    timing_branches,
)


class PhasePreservingTimingTest(unittest.TestCase):
    def test_components_reconstruct_the_original_linear_timing(self):
        rng = np.random.default_rng(42)
        points = rng.normal(size=(90, 2))
        history = rng.normal(size=(90, 10))
        taps = rng.normal(size=10)
        direction = np.array([1.0, -0.75])
        waves, _ = timing_branches(points, history, direction, taps)
        np.testing.assert_allclose(
            waves.sum(axis=1), points @ direction + history @ taps
        )

    def test_a_delay_uses_no_future_values_or_samples_before_a_gap(self):
        signal = np.array([2.0, 5.0, 6.0, np.nan, -2.0, -3.0, 7.0, 8.0, 8.0, 8.0])
        expected = [2.0, 2.0, 2.0, np.nan, -2.0, -2.0, -2.0, -3.0, 7.0, 8.0]
        np.testing.assert_equal(delayed_branch(signal, 2), expected)
        np.testing.assert_equal(delayed_branch(signal[:8], 2), expected[:8])

    def test_reflection_preserves_gain_stop_response_and_sign(self):
        # A first difference with one positive real zero and a complex pair.
        impulse = np.poly([1.0, 0.55, 0.3 + 0.4j, 0.3 - 0.4j]).real
        taps = np.arange(len(impulse))
        for transformed in reflected_filters(impulse):
            np.testing.assert_allclose(
                abs(np.fft.rfft(transformed, 256)),
                abs(np.fft.rfft(impulse, 256)),
                atol=1e-10,
            )
            self.assertAlmostEqual(transformed.sum(), 0)
            self.assertAlmostEqual(transformed @ taps, impulse @ taps)
            self.assertGreater(abs(np.roots(transformed)).max(), 1)
