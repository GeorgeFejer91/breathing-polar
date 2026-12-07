import unittest

import numpy as np
from benchmark_lower_site_stable_axis import generated_holds, stable_axis


class StableAxisTests(unittest.TestCase):
    def test_downweights_repeatable_sideways_noise(self):
        center = np.array([0.0, 0.0, 1.0])
        noise = np.tile([[-0.002, 0.016, 0], [0.002, -0.016, 0]], (16, 1))
        low = center + [-0.025, -0.01, 0] + noise
        high = center + [0.025, 0.01, 0] + noise
        chord = stable_axis(center, low, high, None)
        weighted = stable_axis(center, low, high, 0.25)
        self.assertGreater(weighted[0], 0)
        self.assertAlmostEqual(weighted @ center, 0)
        self.assertLess(abs(weighted @ noise[0]), 0.5 * abs(chord @ noise[0]))

    def test_identical_marks_reduce_to_their_chord(self):
        center = np.array([0.0, 0.0, 1.0])
        low = np.tile([-0.02, 0.0, 1.0], (18, 1))
        high = np.tile([0.02, 0.0, 1.0], (18, 1))
        np.testing.assert_allclose(stable_axis(center, low, high, 0.25), [1, 0, 0])

    def test_matched_noise_rejection_preserves_deliberate_held_steps(self):
        results = generated_holds()
        matched = results["same direction as setup"]
        weighted = matched["noise weighted"]
        self.assertLess(weighted["worst_mae"], matched["mark chord"]["worst_mae"])
        self.assertEqual(weighted["joint_passes"], 4)
        for gain in weighted["high_low_adjustment_gain"]:
            self.assertGreater(gain, 0.8)
            self.assertLess(gain, 1.2)
        self.assertEqual(
            results["breathing direction"]["noise weighted"]["joint_passes"], 0
        )


if __name__ == "__main__":
    unittest.main()
