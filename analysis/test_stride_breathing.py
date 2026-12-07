import unittest

import numpy as np
from benchmark_stride_breathing import (
    fit_rest,
    fit_stride,
    reduce_periodic_motion,
    subtract_repeating_motion,
    tail_indices,
)


class StrideBreathingTests(unittest.TestCase):
    def test_detects_repeating_stride_and_ignores_still_input(self):
        time = np.arange(1200) / 200
        repeating = 1000 + 26 * np.sin(2 * np.pi * time / 0.91)
        stride = fit_stride(repeating)
        self.assertAlmostEqual(stride / 200, 0.91, delta=0.03)
        self.assertIsNone(fit_stride(np.full(1200, 1000.0)))

    def test_averaging_uses_only_arrived_packets(self):
        time = np.arange(2000) / 200
        xyz = np.column_stack(
            (30 * np.sin(time), 0 * time, 1000 + 50 * np.sin(8 * time))
        )
        ends = np.arange(35, len(time), 36)
        earlier = ends < 1500
        prefix = ends[earlier]
        expected = reduce_periodic_motion(
            xyz[:1500], prefix, xyz[tail_indices(prefix)].mean(axis=1)
        )
        xyz[1500:, 0] = 1000
        actual = reduce_periodic_motion(xyz, ends, xyz[tail_indices(ends)].mean(axis=1))
        for observed, wanted in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(observed[earlier], wanted)

    def test_constant_over_range_input_stays_at_its_level(self):
        xyz = np.tile([33.1, -25.0, 998.0], (3600, 1))
        ends = np.arange(35, len(xyz), 36)
        mean, windows, cleaned = reduce_periodic_motion(xyz, ends, xyz[ends])
        np.testing.assert_allclose(mean, xyz[ends])
        np.testing.assert_array_equal(windows, 0.12)
        np.testing.assert_allclose(cleaned, xyz[ends])

    def test_accelerometer_setup_is_independent_of_belt_height(self):
        time = np.arange(600) / 10
        angle = 0.01 * np.sin(2 * np.pi * 0.2 * time)
        xyz = 1000 * np.column_stack(
            (np.cos(angle), np.sin(angle), np.zeros_like(angle))
        )
        belt = np.zeros_like(time)
        record = time, belt, time, xyz, xyz, np.zeros(len(time), dtype=bool)
        expected = fit_rest(record)
        belt[:] = np.sin(time) + 10 * time
        for actual, wanted in zip(fit_rest(record), expected, strict=True):
            np.testing.assert_array_equal(actual, wanted)

    def test_subtraction_preserves_fixed_height_while_removing_repeated_motion(self):
        time = np.arange(1200) / 200
        xyz = np.column_stack(
            (
                39 + 70 * np.sin(2 * np.pi * time),
                23 + 13 * np.cos(2 * np.pi * time),
                np.full(len(time), 980),
            )
        )
        ends = np.array([999, 1035, 1071, 1107, 1143, 1179])
        clean = subtract_repeating_motion(xyz, ends, 200)
        np.testing.assert_allclose(
            clean, np.tile([39, 23, 980], (len(ends), 1)), atol=1e-8
        )


if __name__ == "__main__":
    unittest.main()
