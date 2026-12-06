import unittest

import numpy as np
from benchmark_standing_chest_depth import DT
from benchmark_weighted_translation import (
    SCENARIOS,
    apparent_angles,
    lateral_acceleration,
    select_mount,
)


class WeightedTranslationTest(unittest.TestCase):
    def test_derivative_recovers_signed_acceleration_and_omits_gaps(self):
        time = np.arange(120) * DT
        zeros = np.zeros_like(time)
        position = np.column_stack((2 * 9810 * time**2 / 2, 60 * time, zeros))
        position[60] = np.nan
        left = np.tile([1, 0, 0], (len(time), 1))
        result = lateral_acceleration(position, left, 25)
        support = np.zeros(len(time), dtype=bool)
        support[12:48] = True
        support[73:108] = True
        np.testing.assert_array_equal(np.isfinite(result), support)
        np.testing.assert_allclose(result[support], -2, rtol=1e-10)
        np.testing.assert_allclose(
            lateral_acceleration(position, left[:, [1, 0, 2]], 25)[support],
            0,
            atol=1e-12,
        )

    def test_same_measured_acceleration_affects_both_pivot_and_sensor(self):
        motion = np.tile([0.03, -0.02, -0.02], (100, 1))
        levels = dict(zip(SCENARIOS, apparent_angles(motion).T, strict=True))
        rigid_shift = levels["rigid with translation"] - levels["rigid roll only"]
        pivot_shift = (
            levels["light pivot with translation"] - levels["light pivot roll only"]
        )
        np.testing.assert_allclose(rigid_shift, np.arctan(0.02))
        np.testing.assert_allclose(pivot_shift, 0.08 * rigid_shift)

    def test_modeled_support_consumes_only_current_and_past_motion(self):
        motion = np.zeros((180, 3))
        motion[80:, 1:] = 0.02
        before = apparent_angles(np.zeros_like(motion))
        after = apparent_angles(motion)
        np.testing.assert_array_equal(before[:80], after[:80])
        self.assertGreater(np.max(abs(before[80:] - after[80:])), 0.01)

    def test_selects_mount_for_its_worst_motion_and_load_in_development(self):
        balanced = {
            "0.1": {
                "25 samples": {
                    "0.0": {"pairs_passing": 201},
                    "0.05": {"pairs_passing": 197},
                }
            }
        }
        high_average = {
            "0.1": {
                "25 samples": {
                    "0.0": {"pairs_passing": 228},
                    "0.05": {"pairs_passing": 190},
                }
            }
        }
        training = {"existing": high_average, "candidate": balanced}
        self.assertEqual(select_mount(training), "candidate")
        training["existing"] = balanced
        self.assertEqual(select_mount(training), "existing")


if __name__ == "__main__":
    unittest.main()
