import unittest

import numpy as np

from validate_pilot_tilt import remove_tilt_baseline, signed_tilt


class PilotTiltTest(unittest.TestCase):
    def test_tilt_recovers_angle_and_ignores_magnitude_scaling(self):
        theta = np.linspace(-0.2, 0.2, 41)
        axes = np.column_stack((np.sin(theta), np.zeros_like(theta), np.cos(theta)))
        angle = signed_tilt(axes, axes)
        scaled = axes * np.linspace(0.8, 1.2, len(theta))[:, None]
        np.testing.assert_allclose(signed_tilt(scaled, axes), angle, atol=1e-12)
        np.testing.assert_allclose(abs(angle), abs(theta), atol=1e-12)
        self.assertLess(angle[0] * angle[-1], 0.)

    def test_trailing_tilt_baseline_is_causal_and_preserves_gaps(self):
        before = np.array([0.2, 0.2, np.nan, 0.3, 0.4])
        a = remove_tilt_baseline(np.r_[before, 0.5], 3)
        b = remove_tilt_baseline(np.r_[before, -1.], 3)
        np.testing.assert_allclose(a[:-1], b[:-1])
        np.testing.assert_allclose(a[:2], 0., atol=1e-12)
        self.assertTrue(np.isnan(a[2]))
        self.assertAlmostEqual(a[3], 0.05)


if __name__ == "__main__":
    unittest.main()
