import unittest

import numpy as np

from validate_pilot_breathing import phase_labels, phase_metrics, phase_rule, step_back, wave_metrics


class PilotValidationTest(unittest.TestCase):
    def test_plateau_requires_minimum_run_and_breaks_on_missing_reference(self):
        derivative = np.r_[1.0, np.zeros(7), -1.0, np.zeros(8), np.nan, np.zeros(4)]
        expected = np.r_[0, np.full(7, -1), 1, np.full(8, 2), np.full(5, -1)]
        np.testing.assert_array_equal(phase_labels(derivative, .1), expected)

    def test_causal_history_and_phase_rule_have_no_future_dependency(self):
        a = np.r_[np.arange(12.), np.full(14, 11.), np.zeros(9)]
        b = np.r_[a[:24], np.arange(100., 111.)]
        np.testing.assert_array_equal(step_back(a, 7)[:24], step_back(b, 7)[:24])
        np.testing.assert_array_equal(phase_rule(a, .1)[:24], phase_rule(b, .1)[:24])
        self.assertTrue(np.all(phase_rule(a, .1)[12:24] != 2))
        self.assertEqual(phase_rule(a, .1)[24], 2)

    def test_shape_correlation_does_not_imply_absolute_agreement(self):
        x = np.arange(1., 5.)
        metrics = wave_metrics(x, 2 * x + 3)
        self.assertAlmostEqual(metrics["pearson_r"], 1.)
        self.assertAlmostEqual(metrics["ccc"], 10 / 73)
        self.assertGreater(metrics["rmse"], 5)

    def test_unknown_and_wrong_outputs_count_as_phase_errors(self):
        metrics, cm = phase_metrics(np.array([0, 0, 1, 1, 2, 2]), np.array([0, -1, 1, 2, 2, -1]))
        self.assertEqual(cm[0, 3], 1)
        self.assertEqual(cm[1, 2], 1)
        self.assertAlmostEqual(metrics["direction_f1"], 2 / 3)
        self.assertAlmostEqual(metrics["plateau_precision"], .5)
        self.assertAlmostEqual(metrics["plateau_recall"], .5)


if __name__ == "__main__":
    unittest.main()
