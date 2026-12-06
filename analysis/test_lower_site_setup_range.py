import unittest

import numpy as np
from benchmark_lower_site_setup_range import FITS, fit_setup, gravity

AXIS = np.array([1.0, 0, 0])
LOW = gravity(np.full(20, -0.02))
HIGH = gravity(np.full(20, 0.02))


class LowerSiteSetupRangeTests(unittest.TestCase):
    def test_midpoint_preserves_span_and_is_unaffected_by_which_end_lasted_longer(self):
        setup = np.tile(np.repeat([-0.02, 0.02], [70, 30]), 3)
        midpoint = fit_setup(gravity(setup), AXIS, LOW, HIGH, FITS[1])
        self.assertAlmostEqual(midpoint.level(gravity(0)), 0.5)
        np.testing.assert_allclose(
            midpoint.levels(gravity([-0.04, -0.02, 0.02, 0.04])),
            [-0.5, 0, 1, 1.5],
            atol=1e-12,
        )

    def test_repeated_range_resists_one_deeper_block_and_preserves_marked_sign(self):
        setup = np.r_[np.tile([-0.02, 0.02], 100), np.tile([-0.08, 0.08], 50)]
        args = gravity(setup), AXIS, HIGH, LOW
        pooled = fit_setup(*args, FITS[1])
        repeated = fit_setup(*args, FITS[2])
        self.assertAlmostEqual(pooled.level(gravity(-0.02)), 0.625)
        self.assertAlmostEqual(repeated.level(gravity(-0.02)), 1.0)
        self.assertAlmostEqual(repeated.level(gravity(0.06)), -1.0)

    def test_repeated_range_cannot_calibrate_from_just_one_active_block(self):
        setup = np.r_[np.zeros(200), np.tile([-0.02, 0.02], 50)]
        with self.assertRaisesRegex(ValueError, "range in at least two"):
            fit_setup(gravity(setup), AXIS, LOW, HIGH, FITS[2])


if __name__ == "__main__":
    unittest.main()
