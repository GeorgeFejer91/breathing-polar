import unittest

import numpy as np
from benchmark_depth_conditions import compare_conditions, cycle_excursions


class DepthConditionTests(unittest.TestCase):
    def test_signed_contrasts_do_not_follow_labels_or_trial_offsets(self):
        time = np.arange(400) * 100
        wave = np.sin(time * 2 * np.pi / 10000)
        slots = {}
        for name, gain in (("normal", 1.0), ("deep", 2.0), ("shallow", 0.5)):
            levels = np.column_stack((3 + gain * wave, -2 + wave / gain))
            slots[name] = cycle_excursions(time, levels)
        # A bad slot in one condition is excluded from all three summaries.
        slots["normal"][2, 0] = np.nan
        common, depth = compare_conditions(slots)
        np.testing.assert_array_equal(common, [True, True, False, True])
        np.testing.assert_allclose(depth[0], depth[2] * [4, 0.25])
        self.assertGreater(depth[0, 0] - depth[2, 0], 0)
        self.assertLess(depth[0, 1] - depth[2, 1], 0)
        slots["deep"][0, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "three comparable"):
            compare_conditions(slots)

    def test_internal_gap_cannot_extend_a_breath(self):
        ticks = np.arange(400) * 100
        data = np.column_stack((ticks, -ticks)).astype(float)
        data[160, 1] = np.nan
        depths = cycle_excursions(ticks, data)
        self.assertTrue(np.isnan(depths[1]).all())
        self.assertTrue(np.isfinite(depths[[0, 2, 3]]).all())


if __name__ == "__main__":
    unittest.main()
