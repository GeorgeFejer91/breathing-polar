import io
import pickle
import unittest

import numpy as np
from benchmark_movesense_radar import (
    RadarArrays,
    causal_gravity,
    frozen_maps,
    reference_bin,
    score_readout,
)


class MovesenseRadarTest(unittest.TestCase):
    def test_chest_range_selection_uses_the_setup_and_known_distance(self):
        time = np.arange(200) / 10
        ranges = np.arange(4) * 0.317
        heatmap = np.ones((len(time), 2, len(ranges)), dtype=complex)
        heatmap[:, :, 0] = 100
        heatmap[:, :, 3] = 100
        heatmap[:, :, 1] = 2
        heatmap[time >= 12, :, 2] = 10
        self.assertEqual(reference_bin(heatmap, ranges, time, "example_zero"), 0)
        self.assertEqual(reference_bin(heatmap, ranges, time, "closest_chest"), 2)
        self.assertEqual(
            reference_bin(heatmap, ranges, time, "strongest_near_chest"), 1
        )

    def test_tracker_is_prefix_invariant_after_fixed_accelerometer_setup(self):
        time = np.arange(500) / 10
        native_time = np.arange(-3, 1330) / 26
        angle = 0.03 * np.sin(2 * np.pi * 0.2 * native_time)
        xyz = np.column_stack((np.zeros(len(angle)), np.sin(angle), np.cos(angle)))
        gravity = causal_gravity(time, native_time, xyz)
        prefix = causal_gravity(
            time[:260], native_time[native_time < 26], xyz[native_time < 26]
        )
        np.testing.assert_array_equal(prefix, gravity[:260])
        a = frozen_maps(gravity, time)
        b = frozen_maps(prefix, time[:260])
        for key in a:
            np.testing.assert_array_equal(a[key][0], b[key][0])
            self.assertEqual(a[key][1:], b[key][1:])

    def test_signed_convention_and_hold_motion_are_reported_separately(self):
        time = np.arange(500) / 10
        phase = np.sin(2 * np.pi * 0.18 * time)
        is_hold = (time >= 21) & (time < 30)
        phase[is_hold] = 0.6
        stable = score_readout(time, phase, -phase, (21, 30))
        self.assertAlmostEqual(stable["r_in_sensor_y_convention"], -1)
        self.assertAlmostEqual(stable["absolute_within_region_r"], 1)
        self.assertTrue(stable["radar_flat"])
        self.assertAlmostEqual(stable["output_hold_range"], 0)
        drift = -phase.copy()
        drift[is_hold] += time[is_hold] / 10
        unstable = score_readout(time, phase, drift, (21, 30))
        self.assertAlmostEqual(unstable["absolute_within_region_r"], 1)
        self.assertGreater(unstable["absolute_output_hold_drift"], 0.30)

    def test_radar_reader_accepts_numeric_arrays_and_rejects_other_constructors(self):
        sample = np.ones((5, 2, 4), dtype=complex)
        raw = pickle.dumps((sample, np.arange(4, dtype=float)), protocol=5)
        array, _ = RadarArrays(io.BytesIO(raw)).load()
        np.testing.assert_array_equal(array, sample)
        with self.assertRaises(pickle.UnpicklingError):
            RadarArrays(io.BytesIO(pickle.dumps(len))).load()

    def test_timing_audit_compares_against_an_identical_trimmed_window(self):
        time = np.arange(500) / 10
        reference = np.sin(2 * np.pi * 0.3 * time)
        delayed = np.sin(2 * np.pi * 0.3 * (time - 0.4))
        score = score_readout(time, reference, delayed, None)
        self.assertLess(score["absolute_trimmed_r"], 0.8)
        self.assertAlmostEqual(score["absolute_best_half_second_shift_r_diagnostic"], 1)
