import unittest

import numpy as np

from benchmark_polar_direction import decode, events, match_events, predictions, rate_transition_metrics, Ref


class DirectionBenchmarkTest(unittest.TestCase):
    def test_brief_opposite_run_is_rejected_without_backdating(self):
        evidence = np.r_[np.ones(8), -np.ones(2), np.ones(2), -np.ones(7)]
        result = decode(evidence, np.zeros(len(evidence)), dwell=3, lock=0, idle=0)
        np.testing.assert_array_equal(result[:3], [-1, -1, 0])
        np.testing.assert_array_equal(result[3:14], 0)
        np.testing.assert_array_equal(result[14:], 1)

    def test_idle_and_missing_samples_reset_and_require_new_evidence(self):
        evidence = np.r_[np.ones(4), np.zeros(4), -1., 1., np.nan, -1., -1.]
        result = decode(evidence, np.full(len(evidence), .1), dwell=2, lock=0, idle=3)
        np.testing.assert_array_equal(result, [-1, 0, 0, 0, 0, 0, -1, -1, -1, -1, -1, -1, 1])

    def test_changes_to_future_evidence_cannot_change_existing_output(self):
        evidence = np.sin(np.arange(100) / 5)
        threshold = np.full(100, .25)
        before = decode(evidence[:63], threshold[:63], dwell=3, lock=7, idle=15)
        after = decode(evidence, threshold, dwell=3, lock=7, idle=15)
        np.testing.assert_array_equal(before, after[:63])

    def test_events_account_for_direction_gaps_and_jitter(self):
        label = np.r_[np.zeros(6), [-1, -1], np.ones(6), np.zeros(2), np.ones(6)]
        self.assertEqual(events(label, minimum=5, gap=4, midpoint=True), [(7., 1)])
        self.assertEqual(events(label, minimum=1, gap=0, midpoint=False), [(14, 0), (16, 1)])
        self.assertEqual(match_events([(7., 1)], [(6., 0), (8., 1), (12., 1)]), [.1])
        ref = Ref(label, np.ones(len(label), bool), [(7., 1)])
        result = rate_transition_metrics(ref, label)
        self.assertEqual(result["brief"], 1.)
        self.assertEqual(result["matched"], 1.)
        self.assertEqual(result["predicted"], 3.)

    def test_sliding_regression_and_gate_use_only_the_waveform_prefix(self):
        rng = np.random.default_rng(42)
        wave = np.sin(np.arange(350) / 17) + rng.normal(0, .1, 350)
        wave[62:70] = np.nan
        recipes = [("linear", 10, 5, .15, 2, 8, 15), ("difference", 8, 3, 0., 1, 0, 0)]
        for (_, full), (_, prefix) in zip(predictions(wave, recipes), predictions(wave[:172], recipes), strict=True):
            np.testing.assert_array_equal(full[:172], prefix)
            self.assertTrue(np.all(full[62:70] == -1))
