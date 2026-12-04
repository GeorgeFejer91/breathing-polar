import unittest
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
from benchmark_turn_stops import held_response, hold_metrics, turns_for
from polar_gravity_correction import remove_direction
from polar_repeat_setup import ALPHA, DELAYS, HZ, unit
from polar_stage_centers import PauseSetupTracker
from test_stage_centers import fixture


class TurnStopsTests(unittest.TestCase):
    def test_constant_packets_follow_closed_form_without_advancing_original(self):
        tracker = PauseSetupTracker.fit(*fixture())
        for angle in np.linspace(-0.035, 0.07, 32):
            xyz = np.array([np.sin(angle), 0.0, np.cos(angle)])
            entry = tracker.step(xyz)[1]
        original = deepcopy(tracker)
        held, steady = held_response(tracker, xyz, entry)

        # Under identical fresh packets the EMA has an exact exponential tail.
        ticks = np.arange(4 * HZ + 1)
        fixed = remove_direction(xyz, tracker.axis, tracker.radius, 1)
        filtered = fixed + (tracker._smooth - fixed) * (1 - ALPHA) ** ticks[:, None]
        points = (unit(filtered) @ tracker.tangent - tracker.center) / tracker.scale
        history = np.vstack((np.array(tracker._recent)[:-1], points))
        lagged = history[max(DELAYS) + ticks[:, None] - np.array(DELAYS)]
        differences = (lagged - points[:, None]).reshape(len(ticks), -1)
        direct = 0.5 + tracker.pause_gain * (
            points @ tracker.direction - tracker.pause_center
        )
        full = direct + tracker.pause_gain * (differences @ tracker.pause_taps)
        np.testing.assert_allclose(
            held, np.column_stack((full, direct)), atol=1e-12, rtol=0
        )
        self.assertEqual(held[0, 0], entry)
        static_point = (unit(fixed) @ tracker.tangent - tracker.center) / tracker.scale
        self.assertAlmostEqual(
            steady,
            0.5
            + tracker.pause_gain
            * (static_point @ tracker.direction - tracker.pause_center),
        )
        np.testing.assert_array_equal(tracker._recent, original._recent)
        np.testing.assert_array_equal(tracker._smooth, original._smooth)
        np.testing.assert_array_equal(tracker.step(-xyz), original.step(-xyz))

    def test_hold_width_excludes_boundary_but_settling_requires_last_tick(self):
        levels = np.ones((41, 2))
        levels[:10, 0] = 0.8
        levels[15, 0] = 0.8
        levels[20, 0] = 0.94
        levels[40] = (1.01, 1.4)
        values = hold_metrics(levels, 1.0)
        np.testing.assert_allclose(values["quiet_width"], [0.2, 0.0])
        np.testing.assert_allclose(values["end_shift"], [0.21, 0.4])
        np.testing.assert_allclose(values["max_departure"], [0.21, 0.4])
        np.testing.assert_allclose(values["settling_s"], [2.1, np.nan])

    def test_missing_slot_is_excluded_and_remaining_turns_keep_original_indices(self):
        time = np.arange(400) / HZ
        belt = np.sin(2 * np.pi * time / 10)
        belt[100:200] = np.nan
        trial = SimpleNamespace(
            elapsed_ms=time * 1000,
            references=np.column_stack((np.zeros(len(time)), belt)),
        )
        self.assertEqual(
            list(turns_for(trial)),
            [
                (1, "peak", 25),
                (1, "trough", 75),
                (3, "peak", 225),
                (3, "trough", 275),
                (4, "peak", 325),
                (4, "trough", 375),
            ],
        )


if __name__ == "__main__":
    unittest.main()
