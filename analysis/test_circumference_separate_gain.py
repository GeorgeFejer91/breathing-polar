import unittest
from dataclasses import replace

import numpy as np
from benchmark_circumference_separate_gain import (
    FEATURES,
    HZ,
    TAPE_GAIN_FLOOR,
    Recording,
    best_common_gain,
    design_columns,
    fit,
    prepare_design,
    simulation,
)


class CircumferenceSeparateGainTests(unittest.TestCase):
    def test_best_gain_balances_the_farthest_amplitudes(self):
        result = best_common_gain(
            {"rise_gain": 0.5, "fall_gain": 0.6, "settled_change_gain": 1.0}
        )
        self.assertAlmostEqual(result["multiplier"], 4 / 3)
        self.assertAlmostEqual(result["worst_gain_error"], 1 / 3)
        self.assertAlmostEqual(result["scaled_gains"]["rise_gain"], 2 / 3)
        self.assertAlmostEqual(result["scaled_gains"]["settled_change_gain"], 4 / 3)

    def test_independent_inputs_keep_positive_gain_at_all_heights(self):
        tapes = np.array(
            [[-5.0, -4.0], [-4.0, -4.0], [4.0, -4.0], [4.0, -3.0], [4.0, 5.0]]
        )
        for family in FEATURES[1:]:
            design, floor = design_columns(tapes.mean(axis=1), tapes, family)
            self.assertTrue(np.all(np.diff(design, axis=0) >= 0))
            y = floor + design @ np.full(design.shape[1], 0.15)
            self.assertTrue(
                np.all(
                    np.diff(y)
                    >= TAPE_GAIN_FLOOR * np.diff(tapes, axis=0).sum(axis=1) - 1e-12
                )
            )

    def test_same_level_reached_from_opposite_directions_keeps_same_output(self):
        for family in FEATURES:
            sample = np.zeros((1, 2))
            columns, _ = design_columns(sample[:, 0], sample, family)
            scores = simulation(family, np.full(columns.shape[1], 0.15))
            self.assertEqual(scores["largest_held_drift"], 0)
            self.assertEqual(scores["repeat_high_disagreement"], 0)
            self.assertEqual(scores["repeat_low_disagreement"], 0)
            for key in (
                "high_chest_rise",
                "high_waist_rise",
                "low_chest_rise",
                "low_waist_rise",
            ):
                self.assertGreater(scores[key], 0)

    def test_setup_design_does_not_use_reference_or_later_readings(self):
        time = np.arange(600) / HZ
        tapes = np.column_stack((0.6 * np.sin(time), 0.4 * np.cos(time)))
        h = tapes.mean(axis=1)
        mask = np.ones(len(time), dtype=bool)
        record = Recording(1, time, h, tapes, np.zeros(len(time)), (), mask)
        extra = np.where(time[:, None] >= 23, 3.0, 0)
        changed = replace(
            record,
            tapes=tapes + extra,
            baseline=h + extra[:, 0],
            reference=np.sin(time),
        )
        for family in FEATURES:
            for before, after in zip(
                prepare_design(record, family),
                prepare_design(changed, family),
                strict=True,
            ):
                np.testing.assert_array_equal(before[: 23 * HZ], after[: 23 * HZ])

    def test_population_fit_ignores_records_outside_training(self):
        key = "separate linear"
        design = np.array([[0, 1], [1, 0], [2, 1]], dtype=float)
        target = design @ [0.2, 0.8]
        training = (
            None,
            None,
            None,
            (design, target),
            ((design, target), (design, target)),
        )
        prepared = {(0, key): training, (1, key): training}
        before = fit(prepared, [0], key, "level and changes")
        prepared[1, key] = (
            None,
            None,
            None,
            (design, -target),
            ((design, -target), (design, -target)),
        )
        np.testing.assert_array_equal(
            before, fit(prepared, [0], key, "level and changes")
        )


if __name__ == "__main__":
    unittest.main()
