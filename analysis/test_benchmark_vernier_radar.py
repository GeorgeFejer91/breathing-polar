import unittest

import numpy as np
from benchmark_vernier_radar import (
    SETUP,
    amplitude,
    compare,
    duplicate_force_files,
    radar_displacement,
    tx0,
)


class RadarVernierTests(unittest.TestCase):
    def test_reads_iq_lanes_in_first_chirp(self):
        words = np.arange(2 * 4800, dtype=np.int16)
        iq = tx0(words)
        self.assertEqual(iq.shape, (2, 4, 200))
        np.testing.assert_array_equal(iq[0, 0, :4], [2j, 1 + 3j, 4 + 6j, 5 + 7j])
        np.testing.assert_array_equal(iq[1, 1, :2], [5200 + 5202j, 5201 + 5203j])

    def test_duplicate_check_is_on_force_values(self):
        time = np.arange(4) / 10
        data = np.column_stack((time, np.sin(time)))
        shifted_clock = data + [100, 0]
        changed_force = data + [0, 1]
        self.assertEqual(
            duplicate_force_files(
                {"P1": data, "P2": shifted_clock, "P3": changed_force}
            ),
            [["P1", "P2"]],
        )

    def test_readouts_through_a_cutoff_match_the_full_recording(self):
        time = np.arange(SETUP + 300) / 20
        z = 4 - 2j + np.exp(1j * np.sin(time))
        cutoff = SETUP + 82
        for full, prefix in zip(
            radar_displacement(z), radar_displacement(z[:cutoff]), strict=True
        ):
            np.testing.assert_array_equal(full[:cutoff], prefix)

    def test_early_alignment_recovers_a_signed_shift_for_later_scoring(self):
        def movement(time):
            return np.sin(2 * np.pi * (0.19 * time + 0.0004 * time**2)) + 0.2 * np.sin(
                time
            )

        time = np.arange(3600) / 20
        belt_time = np.arange(1801) / 10
        belt = np.column_stack((belt_time + 12.0, movement(belt_time)))
        score = compare(time, 2 - 3 * movement(time + 0.7), belt)
        self.assertEqual(score["shift_s"], 0.7)
        self.assertEqual(score["sign"], -1)
        self.assertGreater(score["later_signed_r"], 0.999)
        self.assertGreater(score["later_plv"], 0.999)
        self.assertTrue(score["amplitude_pass"])

    def test_steady_output_fails_if_it_collapses_a_high_hold(self):
        reference = np.r_[np.zeros(40), np.ones(41)]
        _, quiet = amplitude(reference, np.zeros_like(reference))
        self.assertEqual(quiet, [{"level": "high", "pass": False}])
        _, quiet = amplitude(reference, reference)
        self.assertEqual(quiet, [{"level": "high", "pass": True}])


if __name__ == "__main__":
    unittest.main()
