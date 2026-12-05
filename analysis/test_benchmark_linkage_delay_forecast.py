import unittest

import numpy as np
from benchmark_linkage_delay_forecast import Forecast, predict, receipt_age
from polar_packet_readout import LIMIT


class LinkageForecastTest(unittest.TestCase):
    def test_constant_holds_preserve_levels_beyond_setup(self):
        fixed = np.array([-1.35, 0.21, 1.77])
        samples = np.repeat(fixed[:, None], 36, axis=1)
        for order in ("linear", "braking"):
            result = predict(
                samples,
                fixed,
                np.arange(3),
                np.array([0.05, 0.2, 0.75]),
                Forecast(120, order, True),
            )
            np.testing.assert_array_equal(result, fixed)

    def test_braking_predicts_a_turn_without_inventing_a_reversal(self):
        t = np.arange(-35, 1) / 200
        samples = 2 + 0.9 * t - 6 * t**2
        prediction = predict(
            samples[None, :],
            np.array([2.0]),
            np.zeros(3, dtype=int),
            np.array([0.075, 0.12, 0.23]),
            Forecast(120, "braking", True),
        )
        np.testing.assert_allclose(prediction, 2.03375)

    def test_limit_applies_to_the_prediction_and_preserves_a_measured_offset(self):
        samples = np.linspace(-1, 0, 36)
        recipe = Forecast(120, "linear", True)
        for height in (-2.0, 2.0):
            result = predict(
                (height + samples)[None, :],
                np.array([height]),
                np.array([0]),
                np.array([0.18]),
                recipe,
            )
            np.testing.assert_allclose(result, height + LIMIT)

    def test_estimated_delay_uses_packets_that_have_arrived(self):
        stamps = np.array([180, 360, 540, 720]) * 1_000_000
        received = np.array([0.18, 0.41, 0.57, 0.98])
        ticks = np.array([0.49, 0.58, 0.8])
        shape = (len(stamps), 36, 3)
        before = receipt_age(stamps[:-1], received[:-1], np.zeros(shape)[:-1], ticks)
        after = receipt_age(stamps, received, np.zeros(shape), ticks)
        for earlier, later in zip(before, after, strict=True):
            np.testing.assert_array_equal(earlier, later)
        np.testing.assert_array_equal(after[0], [1, 2, 2])
        np.testing.assert_allclose(after[2], [0.04964, 0.02928, 0.02928])
