import unittest

import numpy as np
from benchmark_reference_belts import (
    LENGTH,
    SETUP,
    compare_window,
    read_blocks,
    summarize,
)


class ReferenceBeltsTests(unittest.TestCase):
    def test_interrupted_tasks_are_not_concatenated(self):
        labels = ["Normal_Breathing"] * 9 + ["unknown"] + ["Normal_Breathing"] * 11
        labels += ["Controlled_Breathing "] * 17
        rows = [("ID", "PZT", "RIP", "Force", "Tasl", "Label")]
        rows.extend(
            ("x", 10 + k, 20 + k, 30 + k, task, 0) for k, task in enumerate(labels)
        )
        blocks = read_blocks(iter(rows))
        self.assertEqual(blocks["natural"].shape, (9, 3))
        self.assertEqual(blocks["controlled"].shape, (17, 3))
        np.testing.assert_array_equal(blocks["natural"][0], [30, 20, 10])

    def test_own_setup_scale_preserves_test_sign_and_depth(self):
        def breathe(n):
            t = np.arange(n) / 10
            return (1 + 0.3 * np.sin(t * 0.3)) * np.sin(t * 1.15)

        a = breathe(SETUP)
        b = breathe(LENGTH)
        setup = np.column_stack((a, 50 + 10 * a))
        same = compare_window(setup, np.column_stack((b, 50 + 20 * b)))
        self.assertAlmostEqual(same["r"], 1)
        self.assertAlmostEqual(same["at_belt_turns"]["rise"]["median_signed_gain"], 2)
        self.assertGreater(same["belt_cycles"], 5)
        self.assertEqual(same["matched_cycles"], same["belt_cycles"])
        reversed_signal = compare_window(setup, np.column_stack((b, 50 - 20 * b)))
        self.assertAlmostEqual(reversed_signal["r"], -1)
        self.assertAlmostEqual(
            reversed_signal["at_belt_turns"]["rise"]["median_signed_gain"], -2
        )
        self.assertEqual(
            reversed_signal["at_belt_turns"]["rise"]["correct_direction"], 0
        )
        missing = compare_window(setup, np.full((LENGTH, 2), np.nan))
        summary = summarize([same, reversed_signal, missing])
        self.assertEqual(summary["scored_people"], 2)
        self.assertEqual(sum(summary["excluded_people"].values()), 1)
        self.assertEqual(summary["r_ge_0.90_count"], 1)
        self.assertEqual(summary["r_positive_count"], 1)


if __name__ == "__main__":
    unittest.main()
