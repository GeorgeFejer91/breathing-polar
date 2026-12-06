import unittest

import numpy as np
from benchmark_voluntary_anchors import posture_range_samples
from polar_upright_calibration import (
    fit_anchors,
    fit_setup_step,
    recheck_setup_endpoint,
)


def capture(level, forward=0, sideways=0):
    xyz = posture_range_samples(level, 0, "curved_shift", forward, sideways)
    return np.tile(xyz, (24, 1))


class OrderBalancedSetupTest(unittest.TestCase):
    def test_one_fresh_high_recapture_replaces_the_wrong_high_check(self):
        order = (0, 0.5, 1, 1, 0.5, 0)
        rows = [capture(level, 0.015 if i >= 2 else 0) for i, level in enumerate(order)]
        requested = []

        def recapture(endpoint):
            requested.append(endpoint)
            return 9, capture(endpoint, 0.015)

        model, decision = recheck_setup_endpoint(
            order,
            np.arange(6.0),
            rows,
            8,
            capture(0.5, 0.015),
            [(6, capture(0, 0.015)), (7, capture(1.4, 0.015))],
            recapture,
        )
        self.assertEqual(requested, [1])
        self.assertEqual(decision["chosen"], "original_after_repeat")
        self.assertAlmostEqual(model.level(capture(1.38, 0.015)[0]), 1.38)

    def test_extra_high_must_confirm_the_initial_reading_to_accept_a_step(self):
        order = (0, 0.5, 1, 1, 0.5, 0)
        rows = [capture(level, 0.015 if i >= 4 else 0) for i, level in enumerate(order)]
        answers = ((1, "step_confirmed"), (1.45, "unqualified"))
        for high, expected in answers:
            with self.subTest(high=high):

                def recapture(endpoint, high=high):
                    self.assertEqual(endpoint, 1)
                    return 9, capture(high, 0.015)

                model, decision = recheck_setup_endpoint(
                    order,
                    np.arange(6.0),
                    rows,
                    8,
                    capture(0.5, 0.015),
                    [(6, capture(0, 0.015)), (7, capture(1, 0.015))],
                    recapture,
                )
                self.assertEqual(decision["chosen"], expected)
                if expected == "step_confirmed":
                    self.assertEqual(decision["boundary"], 4)
                    self.assertAlmostEqual(
                        model.level(capture(1.38, 0.015)[0]), 1.38, places=2
                    )

    def test_reversing_the_depth_order_can_make_the_low_mark_informative(self):
        order = (1, 0.5, 0, 0, 0.5, 1)
        rows = [
            capture(level, -0.015 if i >= 2 else 0) for i, level in enumerate(order)
        ]

        def recapture(endpoint):
            self.assertEqual(endpoint, 0)
            return 9, capture(0, -0.015)

        model, decision = recheck_setup_endpoint(
            order,
            np.arange(6.0),
            rows,
            8,
            capture(0.5, -0.015),
            [(6, capture(-0.4, -0.015)), (7, capture(1, -0.015))],
            recapture,
        )
        self.assertEqual(decision["chosen"], "original_after_repeat")
        self.assertAlmostEqual(model.level(capture(-0.34, -0.015)[0]), -0.34)

    def test_setup_step_uses_fresh_endpoints_to_distinguish_two_possible_change_times(
        self,
    ):
        order = (0, 0.5, 1, 1, 0.5, 0)
        shift = 0.015
        checks = [capture(0, shift), capture(1, shift)]
        for first_shifted in (2, 4):
            with self.subTest(first_shifted=first_shifted):
                rows = [
                    capture(level, shift if i >= first_shifted else 0)
                    for i, level in enumerate(order)
                ]
                fit, chosen = fit_setup_step(order, rows, capture(0.5, shift), checks)
                self.assertEqual(chosen, first_shifted)
                self.assertAlmostEqual(
                    fit.level(capture(1.38, shift)[0]), 1.38, places=2
                )
                self.assertAlmostEqual(
                    fit.level(capture(-0.34, shift)[0]), -0.34, places=2
                )

    def test_setup_step_needs_two_marked_levels_and_an_independent_range_check(self):
        order = (0, 0.5, 1, 1, 0.5, 0)
        for first_shifted, fresh_high in ((5, 1), (2, 1.55)):
            with self.subTest(first_shifted=first_shifted, fresh_high=fresh_high):
                rows = [
                    capture(level, 0.015 if i >= first_shifted else 0)
                    for i, level in enumerate(order)
                ]
                self.assertEqual(
                    fit_setup_step(
                        order,
                        rows,
                        capture(0.5, 0.015),
                        [capture(0, 0.015), capture(fresh_high, 0.015)],
                    ),
                    (None, None),
                )

    def test_a_wrong_fresh_high_can_qualify_the_wrong_change_time(self):
        order = (0, 0.5, 1, 1, 0.5, 0)
        rows = [capture(level, 0.015 if i >= 2 else 0) for i, level in enumerate(order)]
        fit, chosen = fit_setup_step(
            order, rows, capture(0.5, 0.015), [capture(0, 0.015), capture(1.4, 0.015)]
        )
        self.assertEqual(chosen, 4)
        self.assertGreater(abs(fit.level(capture(1.38, 0.015)[0]) - 1.38), 0.3)

    def test_pooled_fit_gives_each_repeated_mark_equal_weight(self):
        order = (0, 0.5, 1, 1, 0.5, 0)
        depths = (0, 0.5, 1, 1.225, 0.5, -0.225)
        rows = [capture(depth) for depth in depths]
        high, low = (capture(level)[0] for level in (1.38, -0.34))
        results = []
        for longer in (slice(0, 3), slice(3, 6)):
            unequal = rows.copy()
            unequal[longer] = [np.vstack((mark, mark[0])) for mark in unequal[longer]]
            fits, _ = fit_anchors(order, np.arange(6.0), unequal, 6, capture(0.5))
            results.append(fits["pooled"].levels([high, low]))
        np.testing.assert_array_equal(*results)
        expected = 0.5 + (np.array([1.38, -0.34]) - 0.5) / 1.225
        np.testing.assert_allclose(results[0], expected, atol=0.0001)

    def test_correct_common_drift_before_fitting_the_depth_scale(self):
        order = (0, 0.5, 1, 1, 0.5, 0)
        times = np.arange(6.0)
        rows = [capture(depth, 0.004 * t, 0.002 * t) for t, depth in zip(times, order)]
        fits, accepted = fit_anchors(order, times, rows, 6, capture(0.5, 0.024, 0.012))
        self.assertTrue(accepted["pairs"])
        self.assertTrue(accepted["final"])
        high, low = capture(1.40, 0.024, 0.012), capture(-0.40, 0.024, 0.012)
        self.assertAlmostEqual(fits["checked"].level(high[0]), 1.40, places=2)
        self.assertAlmostEqual(fits["checked"].level(low[0]), -0.40, places=2)
        self.assertGreater(abs(fits["pooled"].level(high[0]) - 1.40), 0.25)

    def test_reversed_order_rejects_constant_second_pass_shift(self):
        time = np.arange(6.0)
        order = (0, 0.5, 1, 1, 0.5, 0)
        rows = [capture(depth, 0.014 if t >= 3 else 0) for t, depth in zip(time, order)]
        fits, accepted = fit_anchors(order, time, rows, 6, capture(0.5))
        self.assertFalse(accepted["pairs"])
        self.assertIs(fits["checked"], fits["pooled"])

    def test_middle_check_uses_first_pass_when_only_it_matches_the_final_mark(self):
        order = (0, 0.5, 1, 0, 0.5, 1)
        times = np.arange(6.0)
        rows = [
            capture(depth, 0.011 if t >= 3 else 0) for t, depth in zip(times, order)
        ]
        fits, accepted = fit_anchors(order, times, rows, 6, capture(0.5))
        self.assertTrue(accepted["pairs"])
        self.assertFalse(accepted["final"])
        self.assertEqual(accepted["fallback"], "first")
        self.assertAlmostEqual(fits["final_check"].level(capture(1.40)[0]), 1.40)

    def test_middle_check_cannot_select_when_the_passes_disagree_only_at_the_ends(self):
        order = (0, 0.5, 1, 1, 0.5, 0)
        times = np.arange(6.0)
        rows = [
            capture(depth + (0.25 * (depth - 0.5) if t >= 3 else 0))
            for t, depth in zip(times, order)
        ]
        fits, accepted = fit_anchors(order, times, rows, 6, capture(0.5))
        self.assertFalse(accepted["final"])
        self.assertEqual(accepted["fallback"], "pooled")
        self.assertIs(fits["final_check"], fits["pooled"])

    def test_fresh_low_and_high_select_the_pass_that_repeated_both(self):
        order = (0, 0.5, 1, 1, 0.5, 0)
        rows = [
            capture(0.5 + (depth - 0.5) * (1 if t < 3 else 1.45))
            for t, depth in enumerate(order)
        ]
        for expected, checked_levels in (
            ("first", (0, 1)),
            ("second", (-0.225, 1.225)),
            ("unqualified", (-0.1125, 1.225)),
        ):
            with self.subTest(expected=expected):
                fits, accepted = fit_anchors(
                    order,
                    np.arange(6.0),
                    rows,
                    8,
                    capture(0.5),
                    endpoint_checks=(
                        (6, capture(checked_levels[0])),
                        (7, capture(checked_levels[1])),
                    ),
                )
                self.assertEqual(accepted["endpoints"], expected)
                if expected == "first":
                    values = fits["endpoint_check"].levels(capture(1.40))
                    np.testing.assert_allclose(values, 1.40)
                if expected == "unqualified":
                    self.assertIs(fits["endpoint_check"], fits["final_check"])

    def test_a_real_drift_transports_fresh_endpoints_to_the_final_middle_time(self):
        order = (0, 0.5, 1, 1, 0.5, 0)
        drift = 0.004
        rows = [capture(depth, drift * t) for t, depth in enumerate(order)]
        fits, accepted = fit_anchors(
            order,
            np.arange(6.0),
            rows,
            8,
            capture(0.5, drift * 8),
            endpoint_checks=((6, capture(0, drift * 6)), (7, capture(1, drift * 7))),
        )
        self.assertEqual(accepted["endpoints"], "drift")
        self.assertIs(fits["endpoint_check"], fits["final_check"])

    def test_overlap_in_unadjusted_marks_does_not_skip_the_qualified_drift_fit(self):
        order = (0, 0.5, 1, 1, 0.5, 0)
        drift = 0.0045
        rows = [capture(depth, drift * t) for t, depth in enumerate(order)]
        fits, accepted = fit_anchors(
            order,
            np.arange(6.0),
            rows,
            8,
            capture(0.5, drift * 8),
            endpoint_checks=((6, capture(0, drift * 6)), (7, capture(1, drift * 7))),
        )
        self.assertIsNone(fits["pooled"])
        self.assertEqual(accepted["endpoints"], "drift")
        self.assertAlmostEqual(
            fits["endpoint_check"].level(capture(1.40, drift * 8)[0]), 1.40, places=2
        )
