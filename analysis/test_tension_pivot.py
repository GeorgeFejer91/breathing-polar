import unittest

import numpy as np
from benchmark_tension_pivot import apparent_support, lever_budget, score_pair


class TensionPivotTests(unittest.TestCase):
    def test_force_times_residual_arm_controls_steady_error(self):
        motion = np.zeros((300, 3))
        ramp = np.r_[np.linspace(0, 1, 26), np.ones(274)]
        low = apparent_support(motion, np.ones(300), ramp, 50, 5, 1)
        high = apparent_support(motion, np.full(300, 19.0), ramp, 50, 5, 1)
        reversed_arm = apparent_support(motion, np.full(300, 19.0), ramp, 50, 5, -1)
        np.testing.assert_allclose(high, -reversed_arm)
        np.testing.assert_allclose(high, 19 * low)
        self.assertAlmostEqual(
            lever_budget(50)["effective_arm_at_19n_um"], 4.94, places=2
        )

    def test_paired_score_requires_signed_step_and_correct_control_height(self):
        time = np.arange(-75, 200) / 50
        applied = np.where(time >= 0.5, 1.2, 1.0)
        good = score_pair(time, np.ones(len(time)), applied, 1.0, 1)
        self.assertTrue(good["paired_pass"])
        wrong_hold = score_pair(time, np.full(len(time), 1.2), applied, 1.0, 1)
        self.assertTrue(wrong_hold["quiet_control_at_wrong_level"])
        self.assertFalse(wrong_hold["paired_pass"])
        inverted = score_pair(time, np.ones(len(time)), 2 - applied, 1.0, 1)
        self.assertTrue(inverted["wrong_direction"])
        self.assertFalse(inverted["paired_pass"])


if __name__ == "__main__":
    unittest.main()
