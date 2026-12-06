import unittest

import numpy as np
from benchmark_rotor_quantization import (
    PACKET_SAMPLES,
    PACKETS_PER_PAIR,
    RADIUS,
    ambiguity_fraction,
    build_replay,
    cells,
    frame,
    gravity,
    gravity_terms,
    paired_results,
    quantization_result,
    rest_residuals,
)


class RotorQuantizationTests(unittest.TestCase):
    def test_digital_cells_match_dense_rounded_gravity_samples(self):
        terms = gravity_terms(30, frame("diagonal shaft"), (0.20, 0.35, -0.30))
        boundaries, codes = cells(terms)
        middle = (boundaries[:-1] + boundaries[1:]) / 2
        points = np.linspace(boundaries[0] + 1e-8, boundaries[-1] - 1e-8, 20000)
        containing = np.searchsorted(boundaries, points, side="right") - 1
        np.testing.assert_array_equal(
            np.rint(gravity(points, terms)), np.rint(gravity(middle[containing], terms))
        )
        self.assertGreater(ambiguity_fraction(boundaries, codes, 0.020 / RADIUS), 0)
        self.assertEqual(ambiguity_fraction(boundaries, codes, 0.040 / RADIUS), 0)

    def test_inclined_shaft_has_larger_indistinguishable_travel(self):
        flat = quantization_result(0, "cardinal shaft", (0, 0, 0))
        steep = quantization_result(60, "cardinal shaft", (0, 0, 0))
        width = "largest_indistinguishable_step_mm"
        self.assertGreater(steep[width], 1.8 * flat[width])
        self.assertAlmostEqual(flat[width], 2 * flat["worst_code_midpoint_error_mm"])

    def test_rest_residuals_keep_packet_means_and_exclude_gaps(self):
        rng = np.random.default_rng(42)
        packet_offsets = rng.normal(size=(80, 1, 3))
        source = np.broadcast_to(packet_offsets, (80, PACKET_SAMPLES, 3))
        continuous = np.ones(79, dtype=bool)
        continuous[39] = False
        residual, starts = rest_residuals(source, continuous)
        self.assertTrue(np.all((starts + PACKETS_PER_PAIR <= 40) | (starts > 40)))
        self.assertGreater(np.nanstd(residual.mean(axis=1)), 0.2)

    def test_matched_play_erases_a_real_step_without_false_movement(self):
        noise = np.zeros((PACKETS_PER_PAIR, PACKET_SAMPLES, 3))
        signals = build_replay(noise, np.array([0]))
        no_play = paired_results(signals, 0, "cardinal shaft", 0.0)
        with_play = paired_results(signals, 0, "cardinal shaft", 0.10)
        actual = next(r for r in no_play if r["command_mm"] == 0.080)
        lost = next(r for r in with_play if r["command_mm"] == 0.080)
        self.assertEqual(actual["accepted"], actual["pairs"])
        self.assertEqual(actual["timely_and_accepted"], actual["pairs"])
        self.assertEqual(lost["accepted"], 0)
        self.assertEqual(lost["median_gain"], 0)
        self.assertEqual(lost["timely_false_controls"], 0)


if __name__ == "__main__":
    unittest.main()
