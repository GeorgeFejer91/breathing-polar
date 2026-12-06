import unittest

import numpy as np
from benchmark_polar_envelope_selector import (
    fit_selectors,
    impose_change_limits,
    polar_features,
    predict,
)
from threadpoolctl import threadpool_limits


class PolarEnvelopeSelectorTest(unittest.TestCase):
    def test_features_use_only_current_and_completed_ticks(self):
        rng = np.random.default_rng(42)
        bank = rng.normal(size=(38, 6))
        bank[16] = np.nan
        full = polar_features(bank, 2, history=True)
        np.testing.assert_array_equal(
            full[:16], polar_features(bank[:16], 2, history=True)
        )
        self.assertTrue(np.isnan(full[16]).all())
        np.testing.assert_array_equal(
            full[17:], polar_features(bank[17:], 2, history=True)
        )
        np.testing.assert_allclose(
            full, polar_features(bank + 2.4, 2, history=True), atol=1e-12
        )

    def test_changing_model_opinion_does_not_move_a_steady_input(self):
        stable = np.tile([1.3, 1.4, 1.5], (50, 1))
        desire = np.linspace(1.3, 1.5, len(stable))
        observed = impose_change_limits(stable, desire)
        np.testing.assert_allclose(observed, 1.3)

    def test_agreed_small_changes_pass_even_when_the_model_disagrees(self):
        true = np.repeat([1.4, 1.34, -0.5, -0.44], 40)
        bank = true[:, None] + [-0.05, 0, 0.05]
        desire = np.full(len(bank), 1.4)
        observed = impose_change_limits(bank, desire)
        np.testing.assert_allclose(observed, true)

    def test_fitted_selectors_preserve_common_level_shift_and_reset_after_gaps(self):
        rng = np.random.default_rng(42)
        bank = rng.normal(size=(500, 5))
        with threadpool_limits(1):
            models = fit_selectors({"one": [(bank, bank[:, 3], slice(None))]}, 0)
            withheld = rng.normal(size=(120, 5))
            withheld[65] = np.nan
            observed = predict(withheld, 0, 5, models)
            np.testing.assert_allclose(
                observed[:65], predict(withheld[:65], 0, 5, models)
            )
            self.assertTrue(np.isnan(observed[65]).all())
            np.testing.assert_allclose(
                observed[66:], predict(withheld[66:], 0, 5, models)
            )
            np.testing.assert_allclose(
                observed + 2.4, predict(withheld + 2.4, 0, 5, models), atol=1e-12
            )
