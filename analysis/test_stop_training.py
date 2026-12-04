import unittest

import numpy as np
from benchmark_stop_training import fit_taps, hard_stop_taps, stop_features, stop_taps
from benchmark_turn_stops import held_response
from polar_repeat_setup import DELAYS
from polar_stage_centers import PauseSetupTracker
from test_stage_centers import fixture


class StopTrainingTests(unittest.TestCase):
    def test_hard_entry_limit_and_smallest_feasible_fallback(self):
        # Two histories give the constraints |w| <= cap and |w + drift| <= cap.
        # The smallest possible cap is drift/2. The cue favors the lowest legal w.
        history = np.array([[[1.0], [2.0]], [[1.0], [2.0]]])
        target = np.array([-1.0, -1.0])
        for drift, expected_cap in ((0.1, 0.1), (0.4, 0.2 + 1e-7)):
            direct = np.array([[0, 0], [0, drift]])
            taps, info = hard_stop_taps(np.zeros(1), 1.0, direct, history, target)
            self.assertAlmostEqual(info["minimax"], drift / 2)
            self.assertAlmostEqual(info["dual_lower_bound"], drift / 2)
            self.assertAlmostEqual(info["enforced_cap"], expected_cap)
            self.assertAlmostEqual(taps[0], -expected_cap)
            full = direct + history @ taps
            self.assertLessEqual(np.max(abs(full[:, 1] - full[:, 0])), expected_cap + 1e-8)

    def test_equal_weight_solve_matches_explicit_stacked_least_squares(self):
        rng = np.random.default_rng(16)
        history = rng.normal(size=(11, 41, 10))
        direct = rng.normal(size=(11, 41))
        original = rng.normal(size=10)
        entry = history[:, 0]
        change = (history[:, 1:] - entry[:, None]).reshape(-1, 10)
        desired = -(direct[:, 1:] - direct[:, :1]).ravel()
        ridge = 0.03 * np.sum(entry**2) / len(entry)
        blocks = [
            entry / np.sqrt(len(entry)),
            change / np.sqrt(len(change)),
            np.sqrt(ridge) * np.eye(10),
        ]
        target = np.r_[
            blocks[0] @ original, desired / np.sqrt(len(change)), blocks[2] @ original
        ]
        expected = np.linalg.lstsq(np.vstack(blocks), target, rcond=None)[0]
        np.testing.assert_allclose(
            stop_taps(original, direct, history), expected, atol=1e-12
        )
        with self.assertRaises(ValueError):
            stop_taps(original, direct, np.zeros_like(history))

    def test_setup_cutoff_and_exact_stop_against_packet_streaming(self):
        packet, xyz, anchors, clock, rest, start = fixture()
        tracker = PauseSetupTracker.fit(packet, xyz, anchors, clock, rest, start)
        taps = fit_taps(tracker, packet, xyz, clock, start)
        earlier = packet < start + 20
        np.testing.assert_array_equal(
            fit_taps(
                tracker, packet[earlier], xyz[earlier], clock[clock < start + 20], start
            ),
            taps,
        )
        # A missing second inside the two setup breaths cannot be treated as a hold.
        covered = (packet < 12) | (packet >= 13.2)
        with self.assertRaises(ValueError):
            fit_taps(tracker, packet[covered], xyz[covered], clock, start)

        tracker.pause_taps = taps
        tick = np.searchsorted(clock, 32.3)
        direct, history, steady = stop_features(tracker, packet, xyz, clock, [tick])
        for i in np.flatnonzero((clock >= 20) & (clock <= clock[tick])):
            sample = xyz[np.searchsorted(packet, clock[i], side="right") - 1]
            _, level = tracker.step(sample)
        forecast, limit = held_response(tracker, sample, level)
        expected = np.column_stack((direct[0] + history[0] @ taps, direct[0]))
        expected = 0.5 + tracker.pause_gain * (expected - tracker.pause_center)
        np.testing.assert_allclose(forecast, expected, rtol=0, atol=1e-12)
        self.assertAlmostEqual(
            limit, 0.5 + tracker.pause_gain * (steady[0] - tracker.pause_center)
        )
        self.assertEqual(len(taps), 2 * len(DELAYS))


if __name__ == "__main__":
    unittest.main()
