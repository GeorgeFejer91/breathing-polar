import unittest

import numpy as np
from benchmark_lower_site_height_error import (
    apply_map,
    fit_center_locked_gain,
    fit_shared,
    hindsight,
)


class LowerSiteHeightErrorTests(unittest.TestCase):
    def test_learned_map_continues_past_setup_guides(self):
        x = np.linspace(-0.5, 0.5, 60)
        side = 0.08 * np.sin(np.arange(len(x)))
        features = np.column_stack((x, side))
        target = 0.6 + 0.9 * x - 0.4 * side
        fit = fit_shared([(target, features)], lateral=True)
        np.testing.assert_allclose(fit, [0.6, 0.9, -0.4])
        output = apply_map(np.array([[-1.2, 0.0], [1.2, 0.0]]), fit)
        np.testing.assert_allclose(output, [-0.48, 1.68])

    def test_oracle_shift_and_affine_fit_recover_a_known_delay_and_gain(self):
        reference = 0.5 + 0.3 * np.sin(np.arange(160) * 0.23)
        lag = 3
        source = np.r_[np.repeat(reference[0], lag), reference[:-lag]] * 1.2 + 0.15
        target, recorded, affine, shifted, selected = hindsight(reference, source)
        self.assertEqual(len(recorded), len(shifted))
        self.assertEqual(selected, lag)
        np.testing.assert_allclose(shifted, target, atol=1e-12)
        self.assertGreater(float(np.mean((affine - target) ** 2)), 0.01)

    def test_fitting_and_diagnostics_do_not_reverse_the_breath_axis(self):
        x = np.linspace(-1, 1, 60)
        fit = fit_shared([(-x, np.column_stack((x, 0 * x)))], lateral=False)
        self.assertGreater(fit[1], 0)
        self.assertAlmostEqual(fit[2], 0)

    def test_gain_adjustment_preserves_center_despite_prior_wearers_offsets(self):
        x = np.linspace(-1, 1, 61)
        features = np.column_stack((x, 0 * x))
        fit = fit_center_locked_gain(
            [(0.1 + 0.6 * x, features), (2.0 + 0.6 * x, features)]
        )
        np.testing.assert_allclose(fit, [0.5, 0.9, 0.0])
        self.assertAlmostEqual(apply_map(np.array([1.0, 0.0]), fit), 1.4)


if __name__ == "__main__":
    unittest.main()
