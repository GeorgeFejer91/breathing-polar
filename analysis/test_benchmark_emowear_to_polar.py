import unittest

import numpy as np
from benchmark_emowear_to_polar import (
    STATIC_COLUMNS,
    design_history,
    emit,
    period_moments,
)


class EmoWearToPolarTests(unittest.TestCase):
    def test_steady_mapping_preserves_both_directions_beyond_setup(self):
        levels = np.array([-0.40, -0.34, 1.40, 1.34])
        base = np.repeat(levels, 40)
        inputs = np.column_stack((base, np.full(len(base), 0.2), np.zeros(len(base))))
        fields = design_history(inputs, 2)
        w = np.full(fields[0].shape[1], 0.5)
        w[:STATIC_COLUMNS] = [0.1, -0.5, 0.3, 0.2]
        output = emit(base, fields, w).reshape(4, 40)[:, 5:]
        self.assertTrue(np.all(np.ptp(output, axis=1) == 0))
        held = output[:, 0]
        self.assertLess(held[0], held[1])
        self.assertGreater(held[2], held[3])
        self.assertGreater(held[2], 1.4)

    def test_relative_fit_ignores_a_constant_reference_offset(self):
        x = np.arange(60, dtype=float)
        design = np.column_stack((np.ones(len(x)), np.cos(x)))
        error = np.sin(x)
        early = period_moments(design, error, "relative")
        shifted = period_moments(design, error + 3.2, "relative")
        np.testing.assert_allclose(early[0], shifted[0])
        np.testing.assert_allclose(early[1], shifted[1], atol=1e-14)

    def test_depth_fit_recovers_a_known_change_in_excursion(self):
        reference = 0.5 + 0.3 * np.sin(np.arange(160) / 10)
        column = reference - 0.5
        gram, rhs = period_moments(column[:, None], 0.25 * column, "depth", reference)
        self.assertAlmostEqual(float(np.linalg.solve(gram, rhs)[0]), 0.25)


if __name__ == "__main__":
    unittest.main()
