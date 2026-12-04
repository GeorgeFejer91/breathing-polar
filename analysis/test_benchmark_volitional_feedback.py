import unittest

import numpy as np
from benchmark_volitional_beats import acceleration_beat_grid, beat_windows
from benchmark_volitional_feedback import extrema_scores, frozen_bank, synthetic_screen
from benchmark_volitional_neural import fit_timing, known_input_check
from benchmark_volitional_neural import predict as neural_prediction
from benchmark_volitional_nonlinear import (
    history_columns,
    simulated_steps,
    steady_level,
)
from benchmark_volitional_packet_trend import (
    adaptive_level,
    forecast,
    slopes,
    synthetic_hold_check,
)
from benchmark_volitional_posture import (
    adaptive_axis_bank,
    integrate_motion,
    lag_deltas,
    posture_bank,
    posture_challenge,
)
from benchmark_volitional_transfer import (
    fit_transfer,
    held_level_check,
    packet_vibration,
    vibration_grid,
)
from reconstruct_pilot_feedback import PACKET_SAMPLES


class VolitionalFeedbackTest(unittest.TestCase):
    def test_learned_correction_is_causal_and_keeps_any_steady_input_level(self):
        delays = (2, 4, 8, 12, 16, 20)
        depth = np.sin(np.arange(241) / 9)
        axes = np.column_stack((depth, np.roll(depth, 1)))
        past = lag_deltas(axes, delays)
        reference = 0.5 + depth * 0.8 - 0.2 * np.tanh(depth) * past[:, 0]
        fit = fit_timing(depth, past, reference, 0.8, 0.001)
        before = neural_prediction(depth, past, fit)
        axes[100:] = 3
        after = neural_prediction(axes[:, 0], lag_deltas(axes, delays), fit)
        np.testing.assert_array_equal(after[:100], before[:100])
        np.testing.assert_array_equal(after[120:], 0.5 + 0.8 * 3)
        simulation = known_input_check(fit, (0.12, delays, False, None))
        self.assertEqual(simulation["max_stationary_error_after_history_s"], 0)
        self.assertLess(simulation["lowest_held_level"], 0)
        self.assertGreater(simulation["highest_held_level"], 1)

    def test_curved_level_has_positive_gain_beyond_both_setup_ends(self):
        increasing = np.linspace(-4, 4, 161)
        for bend in (-0.55, 0.0, 0.55):
            mapped = steady_level(increasing, bend)
            self.assertTrue(np.all(np.diff(mapped) > 0))
            self.assertLess(mapped[0], -2)
            self.assertGreater(mapped[-1], 2)

    def test_nonlinear_correction_is_causal_and_does_not_change_settled_levels(self):
        delays = (2, 4, 8)
        raw = np.column_stack((np.sin(np.arange(25) / 8), np.zeros(25)))
        history = lag_deltas(raw, delays)
        scale = np.full(history.shape[1], 0.3)
        before = history_columns(history, scale, len(delays), True)
        raw[15:] = -12
        after = history_columns(lag_deltas(raw, delays), scale, len(delays), True)
        np.testing.assert_array_equal(before[:15], after[:15])
        np.testing.assert_array_equal(after[-2:], 0)
        fitted = (1.0, 0.0, np.full(after.shape[1], 0.05))
        recipe = ((0.12, delays, False, None), 0.55), 1.0, 0.03, False
        challenge = simulated_steps(fitted, recipe, scale, True)
        self.assertEqual(challenge["max_motion_after_settling"], 0)
        self.assertLess(challenge["minimum_held_level"], 0)
        self.assertGreater(challenge["maximum_held_level"], 1)

    def test_native_packet_correction_uses_real_timestamps_and_restarts_at_gap(self):
        packet = np.array([0.0, 0.31, 0.70, 1.07, 2.03, 2.34, 2.7])
        values = 0.4 + 0.8 * packet
        velocities = slopes(packet, values, 4, True)
        # A constant ramp stays the same despite irregular packet cadence.
        np.testing.assert_allclose(velocities, [0, 0.8, 0.8, 0.8, 0, 0.8, 0.8], atol=1e-12)
        clock = np.arange(27) / 10
        original = forecast(packet, values, velocities, clock, 0.7)
        changed = values.copy()
        changed[4:] = 999
        modified = forecast(packet, changed, slopes(packet, changed, 4, True), clock, 0.7)
        np.testing.assert_array_equal(original[clock < packet[4]], modified[clock < packet[4]])
        self.assertTrue(np.isnan(original[19]))

    def test_packet_smoother_preserves_held_and_over_range_levels(self):
        stamp = np.arange(18) * 0.36
        values = np.repeat([1.3, -0.5, 0.4], 6)
        for motion_scale in (None, 0.30):
            output = adaptive_level(stamp, values, 3, motion_scale)
            np.testing.assert_array_equal(output[[5, 11, 17]], [1.3, -0.5, 0.4])
            self.assertLessEqual(np.max(output), np.max(values))
            self.assertGreaterEqual(np.min(output), np.min(values))
        simulation = synthetic_hold_check()
        self.assertEqual(simulation["bounded_slope"]["four_second_high"]["maximum_absolute_error_after_0.8s"], 0)
        self.assertGreater(simulation["plain"]["four_second_high"]["maximum_absolute_error_after_0.8s"], 0.2)

    def test_extrema_scoring_keeps_level_and_depth_separate(self):
        belt = 0.5 + 0.4 * np.sin(np.arange(400) / 10 * 0.2 * np.pi)
        estimates = np.column_stack(
            (belt, 0.5 + 0.5 * (belt - 0.5), belt + 0.1, 1 - belt, np.full(len(belt), 0.5))
        )
        top, bottom, rise, fall, direction_up, direction_down = extrema_scores(belt, estimates, 0.8)
        np.testing.assert_allclose(top, [0.0, 0.20, 0.10, 0.80, 0.40], atol=0.001)
        np.testing.assert_allclose(bottom, [0.0, 0.20, 0.10, 0.80, 0.40], atol=0.001)
        np.testing.assert_allclose(rise, [1.0, 0.50, 1.0, -1.0, 0.0], atol=0.001)
        np.testing.assert_allclose(fall, rise, atol=0.001)
        np.testing.assert_array_equal(direction_up, [1, 1, 1, 0, 0])
        np.testing.assert_array_equal(direction_down, direction_up)
        # A trace only half as responsive can still get a perfect Pearson score.
        self.assertAlmostEqual(np.corrcoef(belt, estimates[:, 1])[0, 1], 1.0)

    def test_direct_filters_are_causal_after_setup(self):
        time = np.arange(600) / 10
        x = -0.05 * np.sin(0.63 * time)
        xyz = np.column_stack((x, 0.1 * x, np.ones_like(x)))
        setup = {15: xyz[:150]}
        trials = [(1, "normal", 1.0, 0.0, 23.0), (2, "normal", 1.0, 30.0, 59.0)]
        original = frozen_bank(time, xyz, setup, trials, time)
        replaced = xyz.copy()
        replaced[370:, 0] += 0.2
        modified = frozen_bank(time, replaced, setup, trials, time)
        for recipe in original:
            np.testing.assert_array_equal(original[recipe][:370], modified[recipe][:370])

    def test_anchored_angle_retains_extrema_and_holds_in_simulation(self):
        results = synthetic_screen()
        result = next(r for r in results if r["smoothing_s"] == 0.2 and r["noise_mg"] == 2.0)
        self.assertGreater(result["peak_high_hold"], 1.0)
        self.assertLess(result["trough_low_hold"], 0.0)
        self.assertLess(abs(result["high_hold_drift"]), 0.02)
        self.assertGreater(result["signed_r"], 0.98)

    def test_posture_replay_cannot_read_later_pose_samples(self):
        time = np.arange(600) / 10
        x = -0.05 * np.sin(0.2 * np.pi * time)
        xyz = np.column_stack((x, 0.1 * x, np.ones_like(x)))
        setup = {30: xyz[:300]}
        trials = [(1, "setup", 1.0, 0.0, 23.0), (2, "normal", 1.0, 30.0, 59.0)]
        original = posture_bank(time, xyz, setup, trials, time)
        replaced = xyz.copy()
        replaced[370:, 1] += 0.2
        altered = posture_bank(time, replaced, setup, trials, time)
        for recipe in original:
            np.testing.assert_array_equal(original[recipe][:370], altered[recipe][:370])

        original = adaptive_axis_bank(time, xyz, setup, trials, time)
        altered = adaptive_axis_bank(time, replaced, setup, trials, time)
        for recipe in original:
            np.testing.assert_array_equal(original[recipe][:370], altered[recipe][:370])

    def test_same_setup_allows_larger_up_and_down_moves_and_holds(self):
        time = np.arange(600) / 10
        first = -0.02 * np.sin(0.2 * np.pi * (time - 8))
        first[(time < 8) | (time >= 28)] = 0.0
        windows = [(1, "setup", 1.0, 8.0, 28.0), (2, "tracking", 1.0, 36.0, 59.0)]
        uncued = -0.02 * np.sin(0.2 * np.pi * time[:300])
        setup = {30: np.column_stack((uncued, np.zeros_like(uncued), np.ones_like(uncued)))}
        waves = []
        for depth in (0.02, 0.04):
            change = np.interp(time, [0, 36, 37, 44, 45, 59], [0, 0, -depth, -depth, depth, depth])
            signal = first + change
            xyz = np.column_stack((signal, np.zeros_like(signal), np.ones_like(signal)))
            waves.append(posture_bank(time, xyz, setup, windows, time)[0.12, None, 0.03, 1.0, "fixed"])
        small, large = waves
        self.assertGreater(large[420] - small[420], 0.30)
        self.assertLess(large[515] - small[515], -0.30)
        self.assertGreater(large[420], 1.0)
        self.assertLess(large[515], 0.0)
        self.assertLess(np.ptp(large[405:430]), 0.001)
        self.assertLess(np.ptp(large[505:540]), 0.001)

    def test_posture_correction_rejects_angle_with_distinct_lateral_component(self):
        result = posture_challenge()
        oblique = result["oblique"]["posture correction"]
        same = result["same_axis"]["posture correction"]
        self.assertLess(abs(oblique["high_hold_shift"]), 0.015)
        self.assertGreater(oblique["high_level"], 1.0)
        self.assertLess(oblique["low_level"], 0.0)
        self.assertGreater(abs(same["high_hold_shift"]), 0.45)

    def test_axis_rotation_alone_does_not_change_held_level(self):
        x = np.array([0.0, 0.2, 1.2, 1.2, 1.2, 1.2])
        points = np.column_stack((x, np.zeros_like(x)))
        theta = np.array([0.0, 0.0, 0.0, 0.5, 0.8, 1.0])
        weights = np.column_stack((np.cos(theta), np.sin(theta)))
        values = integrate_motion(points, weights, 0.0)
        np.testing.assert_allclose(values, x, atol=1e-12)

    def test_transferred_dynamic_term_preserves_held_and_over_range_levels(self):
        rng = np.random.default_rng(42)
        base = rng.normal(0.0, 0.3, 400)
        diffs = rng.normal(0.0, 0.3, (400, 4))
        target = 0.5 + base + 0.4 * diffs[:, 1]
        fitted = fit_transfer(base, diffs, target, 1.0, 0.03, True)
        screen = held_level_check(fitted, (0.12, (2, 4), False, None))
        self.assertGreater(screen["high"], 1.0)
        self.assertLess(screen["low"], 0.0)
        self.assertAlmostEqual(screen["largest_difference_after_settling"], 0.0)

    def test_packet_vibration_ignores_tilt_and_uses_only_arrived_packets(self):
        samples = np.arange(PACKET_SAMPLES) / 100
        stationary = np.column_stack((samples * 40, np.zeros_like(samples), 1000 + samples * 100))
        vibrating = stationary.copy()
        vibrating[:, 0] += 12 * np.sin(2 * np.pi * 24 * samples)
        raw = np.vstack((stationary, vibrating, stationary))
        features = packet_vibration(raw, 100)
        np.testing.assert_allclose(features[[0, 2]], 0, atol=1e-20)
        self.assertGreater(features[1, 6], 1)
        self.assertGreater(features[1, 6], 5 * max(features[1, :6]))
        ends = np.array([0.0, 0.36, 0.72])
        time = np.arange(11) / 10
        all_packets = vibration_grid(ends, features, time)
        stopped_early = vibration_grid(ends[:1], features[:1], time)
        np.testing.assert_array_equal(all_packets[:4], stopped_early[:4])
        self.assertGreater(all_packets[4, 6], 0)

    def test_acceleration_only_beats_wait_for_packet_and_ignore_future_samples(self):
        rate = 100
        stamp = np.arange(60 * PACKET_SAMPLES) / rate
        envelope = np.exp(-0.5 * ((np.mod(stamp, 0.94) - 0.4) / 0.035) ** 2)
        pulse = np.sin(2 * np.pi * 17 * stamp) * envelope * 16
        raw = np.column_stack((pulse, pulse * 0.4, 1000 + pulse * 0.2))
        observed, ready, values = beat_windows(stamp, raw, rate)
        self.assertGreater(len(values), 15)
        self.assertTrue(np.all(ready - observed >= 0.14 - 1e-10))
        self.assertTrue(np.all(np.isin(ready, stamp[PACKET_SAMPLES - 1::PACKET_SAMPLES])))
        cutoff = 31 * PACKET_SAMPLES
        time = np.arange(200) / 10
        original = acceleration_beat_grid(stamp, raw, rate, time)
        shortened = acceleration_beat_grid(stamp[:cutoff], raw[:cutoff], rate, time)
        prefix = time < stamp[cutoff + PACKET_SAMPLES - 1]
        np.testing.assert_array_equal(original[prefix], shortened[prefix])
