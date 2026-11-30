"""Focused tests for filter causality, fit isolation and scoring."""

import unittest

import numpy as np

from polar_signal_processing import (
    HZ, band, binary_metrics, calibrate, demodulate, recursive_tangent_projection,
    rolling_projection, taps, trailing_mean,
)


class PolarProcessingTest(unittest.TestCase):
    def test_causal_filters_and_taps_ignore_future(self):
        rng = np.random.default_rng(19)
        axes = rng.normal(size=(800, 3))
        changed = axes.copy()
        changed[600:] += 20 * rng.normal(size=changed[600:].shape)
        anchor = np.array([1.0, 0, 0])
        for operation in (
            lambda x: trailing_mean(x, 200),
            lambda x: band(x, 0.04, 0.45),
            lambda x: rolling_projection(x, anchor, 20 * HZ),
            lambda x: recursive_tangent_projection(x, anchor, 4, 20),
            lambda x: demodulate(x[:, 0], (0.09, 0.15), 2),
            lambda x: taps(x, (0, 4, 20)),
        ):
            np.testing.assert_allclose(operation(axes)[:600], operation(changed)[:600], atol=1e-10)

    def test_calibration_uses_only_marked_reference(self):
        values = np.linspace(-2, 2, 100)
        reference = 0.4 - 0.2 * values
        calibration = np.arange(len(values)) < 30
        changed = np.where(calibration, reference, 50)
        np.testing.assert_allclose(calibrate(values, changed, calibration, "ols"), reference)

    def test_missing_direction_is_counted_as_error(self):
        rows = binary_metrics(np.array([0, 0, 1, 1]), np.array([0, -1, 1, 0]))
        self.assertAlmostEqual(rows["balanced_accuracy"], 0.5)
        self.assertAlmostEqual(rows["macro_f1"], (0.5 + 2 / 3) / 2)
        self.assertAlmostEqual(rows["coverage"], 0.75)


if __name__ == "__main__":
    unittest.main()
