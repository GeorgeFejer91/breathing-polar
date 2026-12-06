import unittest

import numpy as np
from benchmark_matched_polar_steps import (
    Step,
    compare_pair,
    match_steps,
    simulation,
    step_kind,
    window_steps,
)


def step(block, level, belt, *, direct=None, parent=None, spread=0.04):
    return Step(
        block,
        12.0,
        (
            level if direct is None else direct,
            level if parent is None else parent,
            level,
        ),
        belt,
        spread,
    )


class MatchedPolarStepsTest(unittest.TestCase):
    def test_requires_full_quiet_window_and_material_same_direction_change(self):
        self.assertEqual(step_kind(step("a", 0.2, 0.02)), "quiet")
        self.assertEqual(step_kind(step("a", -0.2, -0.16)), "matching")
        self.assertIsNone(step_kind(step("a", 0.2, 0.02, spread=0.33)))
        self.assertIsNone(step_kind(step("a", 0.2, -0.16)))
        self.assertIsNone(step_kind(step("a", 0.05, 0.0)))

    def test_matching_maximizes_distinct_eligible_controls_before_distance(self):
        quiet = [step("alpha", 0.2, 0.01), step("alpha", 0.343, 0.01)]
        agree = [step("beta", 0.201, 0.2), step("beta", 0.1, 0.12)]
        agree.extend((step("alpha", 0.343, 0.33), step("beta", -0.343, -0.33)))
        pairs = match_steps(quiet, agree, 0.15)
        self.assertEqual(pairs, [(quiet[0], agree[1]), (quiet[1], agree[0])])

    def test_pair_needs_a_shared_blend_only_when_inputs_allow_it(self):
        quiet = step("a", 0.18, 0, direct=0, parent=0.18)
        matching = step("b", 0.18, 0.18, direct=0, parent=0.18)
        pair = compare_pair(quiet, matching)
        self.assertTrue(pair["separate_blends_can_pass_both"])
        self.assertFalse(pair["same_three_way_blend"])
        matching_without_artifact = step("b", 0.18, 0.18)
        pair = compare_pair(quiet, matching_without_artifact)
        self.assertTrue(pair["same_direct_to_full_blend"])
        quiet_aligned = step("a", 0.18, 0.0)
        pair = compare_pair(quiet_aligned, matching_without_artifact)
        self.assertFalse(pair["separate_blends_can_pass_both"])

    def test_step_is_linear_in_the_two_endpoint_means(self):
        expected = np.array([0.3, -0.1, 0.0, 0.25])
        signal = np.repeat(np.linspace(0, 1, 40)[:, None], 4, axis=1) * expected
        signal[:5] = 0
        signal[-5:] = expected
        np.testing.assert_allclose(window_steps(signal[None])[0], expected)

    def test_identical_packets_allow_distinct_reference_steps_in_the_model(self):
        result = simulation()
        self.assertTrue(result["same_quantized_xyz"])
        self.assertAlmostEqual(
            result["minimax_endpoint_error_for_identical_input"], 0.09
        )
        self.assertFalse(result["one_common_output_step_can_pass"])


if __name__ == "__main__":
    unittest.main()
