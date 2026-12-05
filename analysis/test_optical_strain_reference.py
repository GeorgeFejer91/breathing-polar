import unittest

import numpy as np
from audit_optical_strain_reference import (
    SOURCE_HZ,
    WINDOW_S,
    moving_flat_windows,
    shift_diagnostic,
)


class OpticalStrainReferenceTests(unittest.TestCase):
    def test_only_moving_complete_windows_with_two_optical_changes_are_flagged(self):
        n = WINDOW_S * SOURCE_HZ
        quiet = np.zeros(n)
        moving = np.linspace(0, 2, n)
        strain = np.concatenate([quiet, quiet, quiet, moving, quiet[: n - 1]])
        marker = np.concatenate([moving, quiet, moving, moving, moving[: n - 1]])
        strips = np.concatenate([moving, quiet, quiet, moving, moving[: n - 1]])
        self.assertEqual(moving_flat_windows(strain, marker, strips), (1, 4))

    def test_offline_timing_control_uses_the_same_reference_window(self):
        reference = np.random.default_rng(42).normal(size=100)
        estimate = np.r_[np.zeros(3), reference[:-3]]
        check = shift_diagnostic(reference, estimate)
        self.assertAlmostEqual(check["r_at_best"], 1)
        self.assertLess(check["r_at_zero"], 0.5)
        self.assertEqual(check["estimate_shift_s"], -0.3)


if __name__ == "__main__":
    unittest.main()
