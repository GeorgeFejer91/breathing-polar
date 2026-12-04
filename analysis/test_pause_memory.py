import unittest

import numpy as np
from benchmark_pause_memory import (
    MEDIUM,
    METHODS,
    PARENT,
    SHORT,
    limit_by_travel,
    readouts,
    restricted_fits,
    simulated_steps,
)
from polar_repeat_setup import lag_deltas
from polar_setup_tempo import HOLD, tempo_fits
from test_stage_centers import fixture


class PauseMemoryTest(unittest.TestCase):
    def test_travel_budget_forgets_the_old_level_at_the_exact_tick_and_resets_at_gaps(
        self,
    ):
        # A high stationary level stays high, even while the old timing term is nonzero.
        direct = np.array([4.0, 4.0, 6.0, 6.0, 6.0, 6.0, np.nan, -3.0, -4.0])
        timing = np.array([4.0, 4.0, -4.0, 4.0, 4.0, 4.0, np.nan, -4.0, -4.0])
        limited = limit_by_travel(direct, timing, 2)
        expected = np.array(
            [
                0.0,
                0.0,
                -8.0 / np.sqrt(20),
                8.0 / np.sqrt(20),
                0.0,
                0.0,
                np.nan,
                0.0,
                -4.0 / np.sqrt(17),
            ]
        )
        np.testing.assert_allclose(limited, expected)
        np.testing.assert_array_equal(
            limited[:5], limit_by_travel(direct[:5], timing[:5], 2)
        )
        self.assertEqual((direct + limited)[5], 6)
        self.assertEqual((direct + limited)[7], -3)

    def test_only_selected_lag_columns_survive_and_full_model_reproduces_pause_training(
        self,
    ):
        rng = np.random.default_rng(42)
        tilt = rng.normal(0, 0.1, (200, 2))
        cue = 0.25 * np.sin(0.2 * np.pi * np.arange(200) / 10)
        axis = np.array([1.0, -0.2])
        fit = restricted_fits(tilt, cue, axis)
        np.testing.assert_allclose(
            fit[PARENT], tempo_fits(tilt, cue, axis)[HOLD], atol=1e-14
        )
        series = np.vstack((np.zeros((20, 2)), np.ones((40, 2))))
        for m, n in ((SHORT, 4), (MEDIUM, 8), (PARENT, 20)):
            self.assertEqual(len(fit[m]), n // 2)
            correction = lag_deltas(series)[:, : len(fit[m])] @ fit[m]
            np.testing.assert_array_equal(correction[20 + n :], 0)

    def test_unavailable_ticks_and_future_truncation_survive_shortening(self):
        packet, xyz, anchors, clock, rest, start = fixture()
        keep = (packet < 39) | (packet >= 41)
        packet, xyz = packet[keep], xyz[keep]
        waves, params = readouts(packet, xyz, anchors, clock, rest, start)
        until = 53.17
        earlier, early_params = readouts(
            packet[packet <= until],
            xyz[packet <= until],
            anchors,
            clock[clock <= until],
            rest,
            start,
        )
        self.assertEqual(early_params, params)
        for m in METHODS:
            self.assertTrue(np.isnan(waves[m][clock < 20]).all())
            self.assertTrue(np.isnan(waves[m][(clock >= 39.8) & (clock < 41)]).all())
            np.testing.assert_allclose(
                earlier[m], waves[m][clock <= until], atol=1e-12, rtol=0
            )

    def test_small_opposite_steps_and_four_second_out_of_range_holds(self):
        for rows in simulated_steps().values():
            np.testing.assert_array_equal(
                np.sign([r["delta_level"] for r in rows]), [1, -1, -1, 1, 1, -1, 1]
            )
            self.assertTrue(
                all(
                    0 <= r["first_90pct_s"] <= r["settled_within_10pct_s"] < 4
                    for r in rows
                )
            )
            self.assertGreater(rows[4]["end_level"], 1.0)
            self.assertLess(rows[5]["end_level"], 0.0)
            self.assertAlmostEqual(rows[1]["end_level"], rows[3]["end_level"], places=5)


if __name__ == "__main__":
    unittest.main()
