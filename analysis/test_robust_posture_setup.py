import unittest
from unittest.mock import patch

import numpy as np
from benchmark_voluntary_anchors import posture_range_samples
from polar_depth_posture import (
    correction_can_still_pass,
    fit_robust_posture_table,
    fit_two_lean_sizes,
)
from polar_voluntary_tracker import POSTURE_PROMPTS, UPRIGHT_COMPARISON_MODE, arguments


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
    def test_live_fallback_uses_new_table_only_after_the_separate_check(self):
        anchors = (0, 0.5, 1)
        upright = [
            posture_range_samples(
                x, 0, "curved_shift", np.linspace(-0.0002, 0.0002, 24)
            )
            for x in anchors
        ]
        near, far, repeat_near, repeat_far = (
            [marks(level, size) for level in anchors] for size in (1, 2.2, 0.82, 1.82)
        )
        cue = next(iter(POSTURE_PROMPTS))
        clean_models, clean = fit_two_lean_sizes(
            upright, near, far, upright, repeat_near, repeat_far, robust_fallback=True
        )
        self.assertEqual(
            clean["robust_lean_fallback"]["status"], "ordinary_table_selected"
        )
        self.assertIsNotNone(clean_models["two_lean_sizes"])

        far[2][cue] = posture_range_samples(
            1, 0.033 * 2.2, "curved_shift", np.linspace(-0.0002, 0.0002, 24) - 0.018
        )
        _, standard = fit_two_lean_sizes(
            upright, near, far, upright, repeat_near, repeat_far
        )
        models, live = fit_two_lean_sizes(
            upright, near, far, upright, repeat_near, repeat_far, robust_fallback=True
        )
        self.assertEqual(standard["selected"], "direct")
        self.assertEqual(live["selected"], "two_lean_sizes")
        self.assertEqual(live["robust_lean_fallback"]["status"], "selected")
        self.assertTrue(
            live["validation"]["two_lean_sizes"]["repeat_constraints_passed"]
        )
        self.assertIsNotNone(models["two_lean_sizes"])
        self.assertIsNone(live["table_setup_error"])

        repeat_far[2][cue] = repeat_far[1][cue]
        _, rejected = fit_two_lean_sizes(
            upright, near, far, upright, repeat_near, repeat_far, robust_fallback=True
        )
        self.assertEqual(rejected["selected"], "direct")
        self.assertEqual(rejected["robust_lean_fallback"]["status"], "not_selected")
        self.assertFalse(
            rejected["robust_lean_fallback"]["validation"]["lean_depths_separated"]
        )

    def test_tracker_option_uses_existing_two_lean_size_modes(self):
        common = ["--stream", "Polar", "--csv", "polar.csv", "--robust-lean-fallback"]
        args = arguments(
            [*common, "--two-lean-sizes-setup", "--compare-upright-anchors"]
        )
        self.assertTrue(args.robust_lean_fallback)
        self.assertEqual(args.comparison_mode, UPRIGHT_COMPARISON_MODE)
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            arguments(common)

    def test_partial_check_continues_when_robust_fit_is_still_eligible(self):
        partial = {
            "validation": {
                "direct": {"repeat_constraints_passed": True},
                "two_lean_sizes": None,
            },
            "robust_lean_fallback": {
                "status": "not_selected",
                "validation": {"repeat_constraints_passed": True},
            },
        }
        self.assertTrue(correction_can_still_pass(partial))
        partial["robust_lean_fallback"]["validation"]["repeat_constraints_passed"] = (
            False
        )
        self.assertFalse(correction_can_still_pass(partial))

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
