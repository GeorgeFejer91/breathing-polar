import unittest

import numpy as np
from benchmark_motion_agreement import (
    MATCHED_TIMING,
    SETTINGS,
    STATIC,
    agreement,
    excursions,
    readouts,
)
from test_repeat_setup import gravity_fixture, window


class MotionAgreementTests(unittest.TestCase):
    def test_equal_unequal_and_reversing_displacements(self):
        x = np.array([[0, 0], [1, 0], [2, 0], [4, 0], [3, 0], [3, 1], [3, 2]], float)
        np.testing.assert_allclose(agreement(x, 1), [0, 0, 1, 0.8, 0, 0, 1], atol=1e-12)
        x[3] = np.nan
        np.testing.assert_allclose(agreement(x, 1), [0, 0, 1, 0, 0, 0, 1], atol=1e-12)

    def test_past_only_and_outside_range_box_holds(self):
        packets, xyz, setup, clock, start, _ = gravity_fixture()
        waves = readouts(packets, xyz, setup, clock, start)
        altered = xyz.copy()
        altered[packets >= 58.3] *= -1
        shorter = readouts(packets, altered, setup, clock, start)
        for name in SETTINGS:
            w = waves[name]
            np.testing.assert_allclose(
                shorter[name][clock < 58.3], w[clock < 58.3], rtol=0, atol=0
            )
            self.assertTrue(np.isnan(w[clock < start + 20]).all())
            for end in (28, 36, 45, 58, 65):
                last = window(w, clock, end - 1, end)
                self.assertLess(np.ptp(last), 0.001)
                np.testing.assert_allclose(
                    last, window(waves[STATIC], clock, end - 1, end), atol=0.001, rtol=0
                )
            self.assertLess(w[clock == 35.9][0], 0)
            self.assertGreater(w[clock == 27.9][0], 1)

    def test_small_step_keeps_fixed_gain_and_moves_within_two_packet_periods(self):
        packets, xyz, setup, clock, start, _ = gravity_fixture()
        pitch = np.zeros(len(xyz))
        pitch[(packets >= 30) & (packets < 38)] = (
            0.0035  # 5% of the setup's .07 rad span
        )
        pitch[(packets >= 46) & (packets < 54)] = -0.0035
        after = packets >= 20
        xyz[after] = np.stack(
            (np.sin(pitch), np.zeros_like(pitch), np.cos(pitch)), axis=1
        )[after]
        waves = readouts(packets, xyz, setup, clock, start)
        for name in (*SETTINGS, STATIC, MATCHED_TIMING):
            wave = waves[name]
            origin = wave[clock == 29.9][0]
            for first, last, sign in ((30, 38, 1), (46, 54, -1)):
                change = sign * (wave - origin)
                plateau = window(change, clock, last - 1, last)
                self.assertGreater(plateau.mean(), 0.02)
                self.assertLess(np.ptp(plateau), 1e-8)
                self.assertTrue(
                    np.any(
                        window(change, clock, first, first + 0.72) >= plateau.mean() / 2
                    )
                )
                np.testing.assert_allclose(
                    wave[clock == last - 0.1], waves[STATIC][clock == last - 0.1]
                )

    def test_own_turn_scoring_counts_all_belt_opportunities(self):
        time = np.arange(600) / 10
        belt = 0.5 + 0.13 * np.sin(2 * np.pi * time / 5)
        perfect, counts = excursions(time, belt, 1.5 * belt)
        self.assertGreater(len(perfect), 15)
        self.assertEqual(counts[0], counts[2])
        for _, band, fixed, own in perfect:
            self.assertEqual(band, "small")
            self.assertAlmostEqual(fixed, 1.5)
            self.assertAlmostEqual(own, 1.5)
        flat, counts = excursions(time, belt, np.zeros_like(belt))
        self.assertEqual(counts[1], 0)
        self.assertEqual(len(flat), len(perfect))
        self.assertTrue(all(fixed == 0 and own is None for _, _, fixed, own in flat))


if __name__ == "__main__":
    unittest.main()
