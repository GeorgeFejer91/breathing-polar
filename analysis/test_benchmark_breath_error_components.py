import unittest

import numpy as np
from benchmark_breath_error_components import (
    error_terms,
    positive_affine,
    quiet_bounds,
    score_breaths,
)


class BreathErrorComponentsTest(unittest.TestCase):
    def test_components_sum_to_recorded_error_with_or_without_variation(self):
        angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        reference = np.sin(angles)
        source = 0.7 + 1.8 * reference + 0.2 * np.cos(angles)
        terms = error_terms(source, reference)
        self.assertAlmostEqual(terms[0], 0.49)
        self.assertGreater(terms[1], 0)
        self.assertGreater(terms[2], 0)
        self.assertAlmostEqual(terms.sum(), np.mean((source - reference) ** 2))
        constant = np.full_like(reference, 0.7)
        np.testing.assert_allclose(error_terms(constant, reference), [0.49, 0.5, 0])

    def test_fit_cannot_invert_a_breath(self):
        reference = np.array([0.0, 1.0, 0.0, -0.5, 0.0])
        np.testing.assert_allclose(
            positive_affine(2 * reference + 3, reference), reference, atol=1e-12
        )
        np.testing.assert_allclose(
            positive_affine(3 - 2 * reference, reference), reference.mean()
        )

    def test_later_sample_fit_recovers_delay_on_the_same_reference_ticks(self):
        time = np.arange(200) / 10
        reference = np.cos(np.pi * time / 2)
        source = 1.4 + 2 * np.cos(np.pi * (time - 0.8) / 2)
        result = score_breaths(time, reference, source)
        self.assertEqual(result["paired_cycles"], 4)
        self.assertEqual(result["shifts"], [[5, 8]] * 4)
        for fit in result["scores"].values():
            self.assertEqual(fit["matched_samples"], 160)
        self.assertAlmostEqual(result["scores"]["shift_1_s"]["level_rmse"], 0)
        self.assertGreater(result["scores"]["earlier_only_1_s"]["level_rmse"], 0.6)
        source[100] = (
            np.nan
        )  # A shared trough must be available to support both cycles.
        gap = score_breaths(time, reference, source)
        self.assertEqual(gap["reference_cycles"], 4)
        self.assertEqual(gap["paired_cycles"], 2)
        self.assertEqual(gap["scores"]["shift_1_s"]["matched_samples"], 80)

    def test_center_correction_changes_height_but_cannot_fix_false_motion(self):
        samples = np.zeros((2, 4, 2))
        samples[:, :, 1] = [[0.8, 0.8, 0.98, 0.98], [0.8, 0.8, 0.8, 0.8]]
        reference = np.full((2, 4), -0.5)
        bounds = quiet_bounds(
            [[{"quiet_samples": samples, "quiet_reference": reference}]]
        )
        self.assertEqual(bounds["height_pass"], 0)
        self.assertEqual(bounds["height_pass_with_best_offset"], 2)
        self.assertEqual(bounds["motion_pass"], 1)
        self.assertEqual(bounds["joint_pass_with_best_offset"], 1)


if __name__ == "__main__":
    unittest.main()
