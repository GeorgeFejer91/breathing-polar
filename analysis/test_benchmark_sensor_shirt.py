import unittest

import numpy as np
from benchmark_sensor_shirt import (
    PAIR_NAMES,
    frozen_candidates,
    paired_levels,
    task_windows,
)


def orientation(angle, yaw=0.0):
    return np.column_stack(
        (np.cos(yaw) * np.sin(angle), np.sin(yaw) * np.sin(angle), np.cos(angle))
    )


class SensorShirtTest(unittest.TestCase):
    def test_prefers_manual_walking_and_ignores_wrong_marker(self):
        labels = [
            "FAROS_Marker/Rest",
            "FAROS_Marker/Walking",
            "Manual/Walking",
            "FAROS_Marker/2-Back",
            "Manual/Wrong running program",
            "Manual/Running",
        ]
        windows = task_windows(np.array([0, 298, 300, 600, 800, 900]), labels, 1200)
        self.assertEqual(windows["rest"], (90, 210))
        self.assertEqual(windows["walk"], (390, 510))
        self.assertEqual(windows["uphill"], (990, 1110))

    def test_frozen_axis_keeps_a_held_level_above_setup_and_is_causal(self):
        time = np.arange(850) / 10
        angle = np.where(time < 65, 0.02 * np.sin(2 * np.pi * 0.2 * time), 0.06)
        xyz = 1000 * np.column_stack(
            (np.sin(angle), np.zeros_like(angle), np.cos(angle))
        )
        setup = (time >= 5) & (time < 65)
        baseline = frozen_candidates(time, xyz, setup)
        changed = xyz.copy()
        changed[time >= 75] = np.array([0, 400, 900])
        perturbed = frozen_candidates(time, changed, setup)
        sign = np.sign(np.corrcoef(angle[setup], baseline[setup, 3])[0, 1])
        level = baseline[:, 3] * sign
        self.assertGreater(
            np.min(level[(time >= 67) & (time < 75)]), level[setup].max()
        )
        self.assertLess(np.ptp(level[(time >= 67) & (time < 75)]), 1e-4)
        np.testing.assert_array_equal(baseline[time < 75], perturbed[time < 75])

    def test_paired_tilt_removes_aligned_sway_without_capping_held_depth(self):
        setup_tilt = 0.02 * np.sin(np.linspace(0, 8 * np.pi, 401))
        sway = np.r_[setup_tilt, [0.025, -0.035, 0.04, -0.04]]
        breath = np.r_[1.5 * setup_tilt, [0.08, 0.08, -0.07, -0.07]]
        first = orientation(sway + breath)
        second = orientation(sway, yaw=np.deg2rad(73))
        setup = np.arange(len(sway)) < len(setup_tilt)
        outputs = paired_levels(first, second, setup)
        height = outputs[:, PAIR_NAMES.index("subtract full · own scale")]
        # The sampled setup spans 0.05894 radians from the fifth to the 95th percentile.
        np.testing.assert_allclose(
            height[-4:], [1.3574, 1.3574, -1.1877, -1.1877], atol=0.0001
        )
        self.assertGreater(height[-3], height[setup].max())
        self.assertLess(height[-1], height[setup].min())

    def test_pairing_blanks_on_a_missing_sample_and_changes_no_earlier_values(self):
        angle = 0.04 * np.sin(np.linspace(0, 12 * np.pi, 200))
        first = orientation(angle)
        second = orientation(0.7 * angle, yaw=np.deg2rad(-110))
        setup = np.arange(len(angle)) < 100
        baseline = paired_levels(first, second, setup)
        second[150] = np.nan
        second[151:] = orientation(0.2 * angle[151:], yaw=0.0)
        changed = paired_levels(first, second, setup)
        np.testing.assert_array_equal(baseline[:150], changed[:150])
        self.assertTrue(np.isnan(changed[150]).all())


if __name__ == "__main__":
    unittest.main()
