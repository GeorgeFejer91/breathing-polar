import unittest

import numpy as np
from benchmark_sensor_shirt import frozen_candidates, task_windows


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


if __name__ == "__main__":
    unittest.main()
