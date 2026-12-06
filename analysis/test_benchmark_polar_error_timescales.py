import unittest

import numpy as np
from benchmark_polar_error_timescales import (
    block_average,
    block_selection,
    correlation_bound,
    error_power,
    height_error_floor,
)


class PolarErrorTimescalesTest(unittest.TestCase):
    def test_components_are_orthogonal_and_recover_exact_synthetic_powers(self):
        slow = np.full(40, 0.20)
        half = np.repeat([0.10, -0.10], 20)
        fast = np.tile([0.04, -0.04], 20)
        ground = slow + half + fast
        powers = error_power(ground)
        np.testing.assert_allclose(powers, [0.0016, 0, 0, 0.01, 0.04], atol=1e-14)
        self.assertAlmostEqual(sum(powers), np.mean(ground**2))

    def test_maximum_signed_correlation_is_achieved_by_a_fitting_fast_component(self):
        q = np.tile([-0.8, 0.8], 4)
        actual = np.repeat([-0.7, 0.0, 1.0, -0.3], 2)
        reference = np.repeat([-0.2, -0.8, 0.9, 0.5], 2) + q
        a = actual - actual.mean()
        b = block_average(reference - reference.mean(), 2)
        slope = (a @ b) / (a @ a)
        witness = actual + q / slope
        np.testing.assert_allclose(block_average(witness, 2), actual, atol=1e-14)
        self.assertAlmostEqual(
            correlation_bound(actual, reference, 2, preserve_means=True),
            np.corrcoef(witness, reference)[0, 1],
        )

    def test_slow_only_correction_can_recover_reference_if_fine_motion_matches(self):
        a = np.array([3.0, 3.2, 0.0, 0.2, 1.0, 1.2])
        b = np.array([0.5, 0.7, 0.2, 0.4, -0.2, 0.0])
        self.assertAlmostEqual(correlation_bound(a, b, 2, preserve_means=False), 1.0)
        self.assertLess(correlation_bound(a, b, 2, preserve_means=True), 0.8)

    def test_height_floor_is_attained_at_fixed_block_means(self):
        residual = np.array([0.26, -0.12, -0.20, -0.20, 0.12, 0.14])
        shifted_reference_level = block_average(residual, 2)
        self.assertAlmostEqual(height_error_floor(residual, 2), 0.4 / 3)
        self.assertAlmostEqual(
            height_error_floor(residual, 2), np.mean(abs(shifted_reference_level))
        )
        self.assertGreater(np.mean(abs(residual)), height_error_floor(residual, 2))

    def test_incomplete_or_gappy_blocks_are_excluded_without_splicing(self):
        clock = np.arange(127) / 10
        clock[77:] += 0.1
        reference = np.arange(len(clock), dtype=float)
        estimate = reference.copy()
        estimate[115] = np.nan
        indexes = block_selection(clock, reference, estimate, 0)
        self.assertEqual(len(indexes), 40)
        np.testing.assert_array_equal(indexes, np.arange(40))
        np.testing.assert_array_equal(
            block_selection(clock, reference, estimate, 10), np.arange(10, 50)
        )


if __name__ == "__main__":
    unittest.main()
