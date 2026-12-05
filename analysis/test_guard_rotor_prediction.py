import unittest

import numpy as np
from benchmark_guard_rotor_prediction import guarded_readouts


class RotorPredictionGuardTest(unittest.TestCase):
    def test_agreement_never_advances_farther_than_either_prediction(self):
        raw = np.array([[10, 12], [10, 12], [10, 8], [10, 10], [np.nan, np.nan]])
        corrected = np.array([[11, 12], [11, 10], [11, 8], [12, 12], [np.nan, np.nan]])
        other = np.array([[12, 12.5], [12, 13], [12, 11], [12, 12], [np.nan, np.nan]])
        guarded = guarded_readouts(raw, corrected, other, 8.0)
        np.testing.assert_equal(
            guarded["agree with motion fit"], [11, 10, 8, 10, np.nan]
        )
        np.testing.assert_equal(
            guarded["agree with both corrections"], [10.5, 10, 9, 10, np.nan]
        )

    def test_height_disagreement_attenuates_the_lead_only(self):
        raw = np.array([[-20, -19], [20, 21], [20, 20], [20, 21]])
        corrected = np.array([[-20, -19], [20.1, 21.1], [21, 21], [20.2, 21.2]])
        outputs = guarded_readouts(raw, corrected, corrected, 8.0)
        np.testing.assert_allclose(
            outputs["height disagreement 2.5%"], [-19, 20.5, 20, 20]
        )
