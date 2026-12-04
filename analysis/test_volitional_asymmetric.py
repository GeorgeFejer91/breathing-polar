import unittest

import numpy as np
from benchmark_volitional_asymmetric import direction_shift, endpoint_curve


class AsymmetricTimingTests(unittest.TestCase):
    def test_quadratic_matches_an_ideal_curve_on_irregular_native_times(self):
        stamps = np.array([0.00, 0.29, 0.71, 0.96, 1.35, 1.81, 2.12])
        signal = 0.7 - 0.3 * stamps + 0.13 * stamps**2
        velocity, curvature, _ = endpoint_curve(stamps, signal, 5, 2)
        np.testing.assert_allclose(velocity[2:], -0.3 + 0.26 * stamps[2:], atol=1e-12)
        np.testing.assert_allclose(curvature[2:], 0.13, atol=1e-12)

    def test_a_steady_signal_uses_the_measured_level_and_dropout_is_explicit(self):
        stamps = np.array([0, 0.35, 0.70, 1.05, 1.40, 3.00, 3.35])
        signal = np.array([0.4, 0.8, 1.4, 1.4, 1.4, -0.68, -0.68])
        curve = endpoint_curve(stamps, signal, 5, 2)
        time = np.array([1.06, 1.5, 2.2, 3.0, 3.36])
        observed = direction_shift(
            stamps, signal, curve, time, (-0.35, 0.70), include_age=True
        )
        np.testing.assert_array_equal(observed, [1.4, 1.4, np.nan, -0.68, -0.68])

    def test_future_motion_leaves_the_prefix_and_the_turn_guard_intact(self):
        stamps = np.arange(12) * 0.34
        a = np.array([0.1, 0.3, 0.5, 0.7, 0.62, 0.62, 0.5, 0.35, 0.2, 0.2, 0.2, 0.2])
        b = a.copy()
        b[7:] += 10
        clock = np.arange(36) / 10
        horizons = (0.7, 0.35)
        first = direction_shift(
            stamps,
            a,
            endpoint_curve(stamps, a, 5, 1),
            clock,
            horizons,
            include_age=True,
        )
        changed = direction_shift(
            stamps,
            b,
            endpoint_curve(stamps, b, 5, 1),
            clock,
            horizons,
            include_age=True,
        )
        keep = clock < stamps[7]
        np.testing.assert_array_equal(first[keep], changed[keep])
        # A downward turn just appeared. The fitted slope from older points is
        # still upward, so the output uses the newest measured position.
        self.assertAlmostEqual(first[np.searchsorted(clock, stamps[4])], a[4])
