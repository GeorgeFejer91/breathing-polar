import unittest

import numpy as np
from benchmark_polar_first_turn import apply_schedule, frozen_models, simulation


class FirstTurnOffsetTests(unittest.TestCase):
    def test_confirmed_turn_cannot_backdate_a_correction(self):
        proposal = np.array([0.0, 0.1, 0.4, 0.5, 0.7, 0.8, np.nan, 0.9])
        turns = (("peak", 2, 4, 1), ("trough", 6, 7, 1))
        extrema = apply_schedule(proposal, turns, "extremum")
        confirmed = apply_schedule(proposal, turns, "confirmation")
        np.testing.assert_array_equal(extrema, [0, 0, 0, 0, 0.4, 0.4, 0.4, 0.4])
        np.testing.assert_array_equal(confirmed, [0, 0, 0, 0, 0.7, 0.7, 0.7, 0.9])

    def test_gap_carries_the_last_usable_continuous_proposal(self):
        proposal = np.array([np.nan, 0.5, np.nan, np.nan, -0.5])
        np.testing.assert_array_equal(
            apply_schedule(proposal, (), "continuous"), [0, 0.5, 0.5, 0.5, -0.5]
        )

    def test_setup_fit_and_trailing_features_do_not_read_future_tracking_samples(self):
        time = np.arange(2400) / 10
        h = 0.5 + 0.3 * np.sin(0.7 * time)
        axes = np.column_stack(
            (h, 0.3 * h + 0.02 * np.cos(time), -0.2 * h + 0.01 * np.sin(time))
        )
        early = slice(0, 1800)
        setup = slice(1800, 2000)
        models, history = frozen_models(axes, setup, early)
        axes[2200:] += 1
        modified, modified_history = frozen_models(axes, setup, early)
        np.testing.assert_array_equal(history[:2200], modified_history[:2200])
        for key in models:
            np.testing.assert_array_equal(models[key][:2200], modified[key][:2200])

    def test_frozen_calibration_corrects_a_simulated_starting_lean(self):
        results = simulation()
        start = results["fixed starting lean"]["extremum"]
        self.assertAlmostEqual(start["error_before_first_turn"], 0.646)
        self.assertAlmostEqual(start["error_at_first_turn"], 0)
        self.assertAlmostEqual(start["high_hold_mae"], 0)
        self.assertAlmostEqual(start["low_hold_mae"], 0)
        self.assertEqual(start["high_hold_width"], 0)
        self.assertEqual(start["low_hold_width"], 0)
        self.assertAlmostEqual(start["voluntary_high_rise"], 0.12)

    def test_same_input_can_hide_a_deliberate_held_level(self):
        results = simulation()
        alias = results["deliberate change with same sensor readings"]["extremum"]
        self.assertAlmostEqual(alias["high_hold_mae"], 0.646)
        self.assertAlmostEqual(alias["low_hold_mae"], 0.646)
        independent = results["deliberate change following the setup path"]["extremum"]
        self.assertAlmostEqual(independent["high_hold_mae"], 0)
        self.assertAlmostEqual(independent["voluntary_high_rise"], 0.12)

    def test_turn_only_updates_have_no_new_measurement_during_a_held_lean(self):
        results = simulation()["lean starts during a hold"]
        self.assertAlmostEqual(results["extremum"]["late_high_hold_mae"], 0.646)
        self.assertAlmostEqual(results["confirmation"]["late_high_hold_mae"], 0.646)
        self.assertAlmostEqual(results["continuous"]["late_high_hold_mae"], 0)


if __name__ == "__main__":
    unittest.main()
