import unittest
from types import SimpleNamespace

import numpy as np
from benchmark_feedback_mix import combine, donor_weights


def trial(pilot, number, repeat, reference):
    y = np.asarray(reference, float)
    return SimpleNamespace(
        pilot=pilot,
        number=number,
        repeat=repeat,
        condition="normal",
        score_span=slice(None),
        references=np.column_stack((np.zeros_like(y), y)),
    )


class FeedbackMixTests(unittest.TestCase):
    def test_only_complete_donor_training_trials_enter_the_fit(self):
        y = np.linspace(0.2, 1.3, 40)
        rows = [
            trial(1, 1, 1, y),
            trial(1, 2, 2, y),
            trial(1, 3, 5, y),
            trial(1, 4, 4, y),
            trial(2, 1, 2, y),
        ]
        # 0.25*(y-3) + 0.75*(y+1) = y. Centering first would erase this calibration check.
        x = np.column_stack((y - 3, y + 1))
        bank = {(1, 1): np.full_like(x, np.nan), (1, 2): x, (1, 4): x}
        w, one, info = donor_weights(rows, bank, 1)
        np.testing.assert_allclose(w, [0.25, 0.75], atol=1e-8)
        np.testing.assert_array_equal(one, [0, 1])
        self.assertEqual(info["donor_trial_numbers"], [2, 4])
        self.assertLessEqual(info["donor_nmse_mix"], info["donor_nmse_single"])
        _, _, strict = donor_weights(rows, bank, 1, chronological=True)
        self.assertEqual(strict["donor_trial_numbers"], [2])
        # These arrays were never placed in the input bank; even their reference values are immaterial.
        rows[2].references[:] = np.nan
        rows[4].references[:] = np.nan
        np.testing.assert_array_equal(donor_weights(rows, bank, 1)[0], w)

    def test_common_change_and_gaps_are_preserved(self):
        x = np.array([[-2.0, -2.0, np.nan], [3.0, 3.0, 100.0], [np.nan, 2.0, 4.0]])
        w = np.array([0.2, 0.8, 0.0])
        np.testing.assert_allclose(combine(x, w), [-2, 3, np.nan])
        np.testing.assert_allclose(combine(x + 5, w), combine(x, w) + 5)
        np.testing.assert_array_equal(combine(x[:1], w), combine(x, w)[:1])
