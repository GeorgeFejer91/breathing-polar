import unittest

import numpy as np
from benchmark_robust_posture_setup import fit_robust_posture_table
from benchmark_voluntary_anchors import posture_range_samples
from polar_voluntary_tracker import POSTURE_PROMPTS


def marks(level, size):
    return {
        key: posture_range_samples(
            level, side * size, "curved_shift", np.linspace(-0.0002, 0.0002, 24)
        )
        for key, side in zip(
            POSTURE_PROMPTS, (0.033, -0.033, 0.018, -0.018), strict=True
        )
    }


class RobustPostureSetupTest(unittest.TestCase):
    def test_one_bad_mark_does_not_reverse_order_or_cap_a_hold(self):
        anchors = (0, 0.5, 1)
        upright = [
            posture_range_samples(x, 0, "curved_shift", np.zeros(24)) for x in anchors
        ]
        near = [marks(level, 1) for level in anchors]
        far = [marks(level, 2) for level in anchors]
        cue = next(iter(POSTURE_PROMPTS))
        far[2][cue] = posture_range_samples(
            1, 0.066, "curved_shift", np.full(24, -0.031)
        )
        model = fit_robust_posture_table(upright, near, far)
        for side in (-0.11, -0.05, 0, 0.05, 0.11):
            low, middle, high = model.levels(
                posture_range_samples(
                    np.array([-0.25, 0.5, 1.25]), side, "curved_shift"
                )
            )
            self.assertLess(low, 0)
            self.assertGreater(high, 1)
            self.assertLess(low, middle)
            self.assertLess(middle, high)
        self.assertAlmostEqual(
            model.level(posture_range_samples(1, 0.045, "curved_shift")), 1, delta=0.07
        )

    def test_lean_captures_need_common_sideways_coverage(self):
        upright = [
            posture_range_samples(x, 0, "curved_shift", np.zeros(24))
            for x in (0, 0.5, 1)
        ]
        ambiguous = [{cue: rows for cue in POSTURE_PROMPTS} for rows in upright]
        with self.assertRaisesRegex(ValueError, "common sideways tilt"):
            fit_robust_posture_table(upright, ambiguous, ambiguous)
