import unittest

import numpy as np

from benchmark_circumference_transfer import (
    compare_motion,
    eligible_breaths,
    independent_aeration,
    prepare_flow,
    previous_tape_samples,
    source_time_offset,
    venturi_flow,
)


class CircumferenceTransferTest(unittest.TestCase):
    def test_tape_readout_uses_no_future_sample_and_exposes_gaps(self):
        samples = np.array([0.0, 0.03, 0.09, 0.10])
        tape = np.column_stack((samples * 100, samples * 200))
        ticks = np.array([0.01, 0.04, 0.08, 0.095])
        values = previous_tape_samples(samples, tape, ticks)
        np.testing.assert_array_equal(values[[0, 1, 3]], [[0, 0], [3, 6], [9, 18]])
        self.assertTrue(np.isnan(values[2]).all())

    def test_raw_pressure_offsets_preserve_inspiration_polarity(self):
        q = venturi_flow(np.array([1.0, -0.15, 0.0]), np.array([0.0, -0.064, 1.0]))
        self.assertGreater(q[0], 0)
        self.assertAlmostEqual(q[1], 0)
        self.assertLess(q[2], 0)

    def test_detects_cycles_without_detrending_the_scored_volume(self):
        time = np.arange(6000) / 100
        volume = 0.3 - 0.3 * np.cos(2 * np.pi * time / 4) + 0.006 * time
        flow = 0.3 * (2 * np.pi / 4) * np.sin(2 * np.pi * time / 4) + 0.006
        breaths = eligible_breaths(time, flow, volume)
        self.assertGreater(len(breaths), 10)
        start, stop, actual = breaths[3]
        np.testing.assert_allclose(
            actual, volume[start:stop] - volume[start], atol=2e-5
        )
        self.assertGreater(actual[-1], 0.015)

    def test_eit_origin_requires_a_unique_matching_tape_and_pressure_signature(self):
        rng = np.random.default_rng(42)
        original = rng.normal(size=(500, 3))
        raw_time = np.arange(500) / 100
        published = original[150:370].copy()
        published_time = np.arange(len(published)) / 100 - 0.01
        self.assertAlmostEqual(
            source_time_offset(raw_time, original, published_time, published), 1.51
        )
        original[30:130] = original[150:250]
        self.assertIsNone(
            source_time_offset(raw_time, original, published_time, published)
        )

    def test_virtual_rotor_tracks_displacement_using_only_tape_setup(self):
        time = np.arange(5600) / 100
        volume = 0.3 - 0.3 * np.cos(2 * np.pi * time / 4)
        flow = 0.3 * (2 * np.pi / 4) * np.sin(2 * np.pi * time / 4)
        gain = venturi_flow(np.array([1.0 - 0.150]), np.array([-0.064]))[0]
        inhale = np.sign(flow) * np.square(flow / gain) - 0.150
        waist = 800 + 40 * volume
        chest = 900 + 30 * volume
        raw = np.column_stack(
            (
                time,
                np.zeros(len(time)),
                inhale,
                np.full(len(time), -0.064),
                chest,
                waist,
            )
        )
        candidate, error = prepare_flow(raw)
        self.assertIsNone(error)
        self.assertIsNone(independent_aeration(raw, np.zeros((len(time), 7)), time))
        result = compare_motion(candidate, None)
        self.assertGreater(result["tape"]["0.25"]["median_r"], 0.999)
        self.assertTrue(result["rotor_40_mm"]["full_range"])
        self.assertGreater(result["rotor_40_mm"]["scores"]["median_r"], 0.98)

        flat = raw.copy()
        flat[:, 2] = -0.150
        candidate, error = prepare_flow(flat)
        self.assertEqual(error, "too few complete reference breaths")
        known_aeration = np.tile(volume[2000:5500], (3, 1))
        compared = compare_motion(candidate, known_aeration)
        self.assertNotIn("median_r", compared["tape"]["0.25"])
        self.assertAlmostEqual(compared["tape"]["0.25"]["aeration_r"]["0"], 1)


if __name__ == "__main__":
    unittest.main()
