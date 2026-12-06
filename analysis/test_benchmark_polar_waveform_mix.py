import unittest

import numpy as np
from benchmark_polar_waveform_mix import (
    bounded_signed_weights,
    closest_height_weights,
    correlation_weights,
)


class PolarWaveformMixTest(unittest.TestCase):
    def test_complementary_motion_cancels_without_changing_gain(self):
        reference = np.array([0.0, 0.3, 0.9, 1.4, 1.4, 1.34, -0.5, -0.5])
        disturbance = np.array([0.2, 0.1, -0.4, 0.1, -0.6, -0.1, 0.3, 0.1])
        bank = np.column_stack((reference + disturbance, reference - 3 * disturbance))
        weights = correlation_weights(
            bank - bank.mean(axis=0), reference - reference.mean()
        )
        np.testing.assert_allclose(weights, [0.75, 0.25], atol=1e-10)
        np.testing.assert_allclose(bank @ weights, reference, atol=1e-10)

    def test_shape_fit_remains_signed_when_all_inputs_are_inverted(self):
        reference = np.array([-1.0, 0.0, 1.0])
        bank = np.column_stack((-reference, [-1.0, 3.0, -2.0]))
        np.testing.assert_array_equal(correlation_weights(bank, reference), [0, 1])

    def test_height_bound_does_not_add_an_offset_outside_the_bank(self):
        bank = np.column_stack((np.full(40, 0.2), np.full(40, 0.4)))
        reference = np.full(40, 0.75)
        weights = closest_height_weights(bank, reference)
        np.testing.assert_allclose(weights, [0.0, 1.0])
        self.assertAlmostEqual(np.mean(abs(bank @ weights - reference)), 0.35)

    def test_signed_correction_limits_subtraction_and_keeps_shared_levels(self):
        reference = np.array([-1.0, 0.0, 1.0])
        shape = np.array([0.0, 1.0, 0.0])
        bank = np.column_stack((shape, shape - 0.1 * reference))
        weights = bounded_signed_weights(bank, reference, np.array([1.0, 0.0]), 0.001)
        np.testing.assert_allclose(weights, [1.25, -0.25])
        np.testing.assert_allclose(np.full((40, 2), 1.4) @ weights, 1.4)

    def test_full_range_steadiness_is_a_separate_constraint(self):
        bank = np.tile([[0.0, 0.8], [0.2, 1.0]], (20, 1))
        reference = np.full(40, 0.5)
        self.assertIsNone(closest_height_weights(bank, reference, full_range=True))
