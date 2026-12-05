import unittest

import numpy as np
from benchmark_regional_hold_linkage import layouts, score_held_levels


class RegionalHoldLinkageTest(unittest.TestCase):
    def test_weighted_surface_measurement_is_unchanged_under_translation(self):
        z, x = np.indices((4, 4), dtype=float)
        grid = np.stack((x, z, np.zeros_like(x)), axis=-1)[None].repeat(2, axis=0)
        grid[1, 2:, :, 0] *= 2
        grid[1] += [15, 30, -10]
        signals = {name: length for name, length, _ in layouts(grid, None)}
        np.testing.assert_allclose(np.diff(signals["lower only"]), 3)
        np.testing.assert_allclose(np.diff(signals["25% upper"]), 2.25)

    def test_late_level_errors_are_visible_even_when_early_hold_passes(self):
        time = np.arange(240) / 10
        reference = np.interp(time, [0, 3, 5, 16, 18, 24], [0, 0, 1, 1, 0, 0])
        estimate = reference.copy()
        estimate[(time >= 10) & (time < 16)] = 0.3
        scores = score_held_levels(time, reference, estimate, 4, 17)
        self.assertTrue(scores["early"]["passes"])
        self.assertFalse(scores["late"]["passes"])
        self.assertTrue(scores["late"]["opposite_level"])
