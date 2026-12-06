import unittest

import numpy as np
from benchmark_aspen_posture import QUIET_TICKS, score_steady_windows, summarize_steady


class AspenSteadyLevelTests(unittest.TestCase):
    def test_requires_two_steady_bands_and_retains_missing_output(self):
        bands = np.repeat(
            [[-0.6, -0.5], [0.65, 0.7], [-0.6, -0.6], [0.55, -0.55], [-0.6, -1.0]],
            QUIET_TICKS,
            axis=0,
        )
        bands[2 * QUIET_TICKS : 3 * QUIET_TICKS, 1] += np.linspace(
            0.0, 0.3, QUIET_TICKS
        )
        levels = np.column_stack((bands[:, 0], bands[:, 0] + 0.25))
        levels[0, 1] = np.nan

        measured = score_steady_windows(bands, levels)
        self.assertEqual(len(measured["low"]), 2)
        self.assertEqual(len(measured["low with bands close"]), 1)
        self.assertEqual(len(measured["high"]), 1)
        self.assertEqual(len(measured["other"]), 1)
        np.testing.assert_allclose(measured["low"][0, 0], [0.0, 0.0])
        self.assertTrue(np.isnan(measured["low"][0, 1]).all())
        np.testing.assert_allclose(measured["high"][0, 1], [0.0, 0.25])

    def test_summary_separates_coverage_width_and_height(self):
        first = np.array([[[0.05, 0.06]], [[0.08, 0.20]], [[np.nan, np.nan]]])
        second = np.array([[[0.4, 0.10]]])
        result = summarize_steady([first, second], ("readout",))
        self.assertEqual(result["windows"], 4)
        self.assertEqual(result["wearers"], 2)
        self.assertEqual(result["methods"]["readout"]["available"], 3)
        self.assertEqual(result["methods"]["readout"]["steady"], 2)
        self.assertEqual(result["methods"]["readout"]["steady_and_close"], 1)
        self.assertAlmostEqual(result["methods"]["readout"]["median_height_mae"], 0.115)


if __name__ == "__main__":
    unittest.main()
