import unittest

import numpy as np
from benchmark_tilt_hysteresis import inverse_play_readout, play_readout


class PlayReadoutTests(unittest.TestCase):
    def test_inverse_recovers_nested_reversals_and_sustained_levels(self):
        true = np.array(
            [
                -0.5,
                0.2,
                1.6,
                *([1.6] * 40),
                1.56,
                1.58,
                0.4,
                -0.3,
                *([-0.3] * 40),
                -0.26,
                np.nan,
                1.7,
                1.8,
            ]
        )
        for width, direct in ((0.05, 0.75), (0.20, 0.5), (0.10, 1.0)):
            measured = play_readout(true, width, direct)
            np.testing.assert_allclose(
                inverse_play_readout(measured, width, direct),
                true,
                atol=1e-14,
            )
            np.testing.assert_array_equal(
                inverse_play_readout(measured[:25], width, direct),
                inverse_play_readout(measured, width, direct)[:25],
            )

    def test_positive_direct_gain_translation_and_causal_reset(self):
        x = np.array([-0.7, 0.07, 0.06, -0.15, 2.2, 1.08, np.nan, -2.0, -1.98])
        for width, direct in ((0.05, 0.5), (0.20, 0.25)):
            y = play_readout(x, width, direct)
            dx, dy = np.diff(x), np.diff(y)
            usable = np.isfinite(dx) & (dx != 0)
            gain = dy[usable] / dx[usable]
            self.assertTrue(((gain >= direct - 1e-12) & (gain <= 1 + 1e-12)).all())
            self.assertLessEqual(np.nanmax(abs(y - x)), width * (1 - direct) + 1e-12)
            np.testing.assert_allclose(play_readout(x + 5, width, direct), y + 5)
            np.testing.assert_array_equal(play_readout(x[:5], width, direct), y[:5])
            self.assertTrue(np.isnan(y[6]))
            self.assertEqual(y[7], x[7])

    def test_static_height_depends_on_direction_of_approach(self):
        low_first = play_readout([-2, *([0.5] * 40)], 0.2, 0.25)
        high_first = play_readout([2, *([0.5] * 40)], 0.2, 0.25)
        np.testing.assert_allclose(low_first[1:], 0.35)
        np.testing.assert_allclose(high_first[1:], 0.65)
        np.testing.assert_allclose(play_readout([-2, 0.5, 2], 0.2, 1), [-2, 0.5, 2])


if __name__ == "__main__":
    unittest.main()
