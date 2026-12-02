import unittest

import numpy as np

from benchmark_feedback_agreement import (
    CONDITIONS, HZ, adr_candidates, balanced_scores, projected_candidates, rank_rows, score_block,
)


class FeedbackAgreementTest(unittest.TestCase):
    def test_condition_balance_and_joint_ranking_use_coverage(self):
        candidate = ("Candidate", "Full coverage")
        sparse = ("Candidate", "Sparse")
        groups = {name: {"display": {
            candidate: [tuple([float(i)] * 6)] * (i + 1),
            sparse: [(1., 1., 0., 1., 1., 0.)],
        }} for i, name in enumerate(CONDITIONS)}
        scores = balanced_scores(groups, "display")
        self.assertEqual(scores[candidate], (21, *([2.5] * 6)))
        ranked = rank_rows(scores, {candidate: 0, sparse: 1})
        self.assertEqual([row[-1] for row in ranked], [1., 2.])

    def test_imported_stream_mini_outputs_require_an_already_available_packet(self):
        times = np.array([1., 3., 4.])
        values = np.array([[.4, .3, .2], [.1, .2, .3], [.2, .4, .6]])
        output = adr_candidates((times, values), np.array([.5, 1., 1.6, 2.5, 3.2]))
        np.testing.assert_allclose(output["Polar Stream Mini", "Chest Motion"], [np.nan, .4, .4, np.nan, .1])

    def test_constant_phase_delay_separates_correlation_from_phase_locking(self):
        time = np.arange(600) / HZ
        reference = np.sin(2 * np.pi * .1 * time)
        shifted = np.cos(2 * np.pi * .1 * time)
        faster = np.sin(2 * np.pi * .2 * time)
        target_r, target_plv, target_rate_error, belt_r, belt_plv, _ = score_block(
            np.column_stack((reference, reference, shifted, faster)), 6
        )
        self.assertAlmostEqual(target_r[1], 0, places=10)
        self.assertGreater(target_plv[1], .97)
        self.assertLess(target_rate_error[1], .25)
        self.assertGreater(target_rate_error[2], 5.5)
        self.assertLess(target_plv[2], .25)
        np.testing.assert_array_equal(target_r, belt_r)
        np.testing.assert_array_equal(target_plv, belt_plv)

    def test_added_candidates_preserve_the_output_prefix(self):
        time = np.arange(700) / HZ
        signal = np.sin(.65 * time)
        axes = np.column_stack((signal, np.cos(.72 * time), 1 + .4 * np.sin(.8 * time)))
        calibration = (time >= 3) & (time < 18)
        original = projected_candidates(axes, signal, calibration)
        prefix = projected_candidates(axes[:500], signal[:500] + 20 * (time[:500] >= 18), calibration[:500])
        self.assertEqual(original.keys(), prefix.keys())
        self.assertGreaterEqual(len(original), 6)
        for method in original:
            with self.subTest(method=method):
                np.testing.assert_allclose(original[method][:500], prefix[method], atol=1e-10)
