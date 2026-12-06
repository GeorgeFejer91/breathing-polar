import unittest

import numpy as np
from benchmark_pilot_turn_alignment import align_turns
from score_wearer_control import cycle_intervals


class PilotTurnAlignmentTest(unittest.TestCase):
    def test_alignment_recovers_a_shift_without_rescaling_breath_height(self):
        time = np.arange(351) / 10
        reference = 0.5 - 0.4 * np.cos(2 * np.pi * time / 5)
        polar = 0.12 + 0.6 * (0.5 - 0.4 * np.cos(2 * np.pi * (time - 0.7) / 5))
        ref_cycles = cycle_intervals(time, reference, 0.10, 0.25)
        polar_cycles = cycle_intervals(time, polar, 0.10, 0.25)
        aligned, ref_turns, polar_turns = align_turns(
            time, polar, ref_cycles, polar_cycles, 1.0
        )
        keep = np.isfinite(aligned)
        self.assertGreater(len(ref_turns), 2)
        np.testing.assert_allclose(time[polar_turns] - time[ref_turns], 0.7)
        np.testing.assert_allclose(aligned[keep], 0.12 + 0.6 * reference[keep])
        rejected, rejected_ref, _ = align_turns(
            time, polar, ref_cycles, polar_cycles, 0.5
        )
        self.assertFalse(np.isfinite(rejected).any())
        self.assertEqual(len(rejected_ref), 0)

    def test_matching_does_not_skip_an_extra_polar_breath_between_troughs(self):
        time = np.arange(50) / 10
        polar = np.zeros(len(time))
        ref = np.array([[10, 19, 30]])
        polar_cycles = np.array([[10, 19, 23], [23, 26, 30]])
        aligned, _, _ = align_turns(time, polar, ref, polar_cycles, 1.0)
        self.assertFalse(np.isfinite(aligned).any())

    def test_alignment_preserves_a_gap_at_an_original_time(self):
        time = np.arange(50) / 10
        polar = np.zeros(len(time))
        polar[10] = np.nan
        aligned, _, _ = align_turns(
            time, polar, np.array([[10, 20, 30]]), np.array([[13, 23, 33]]), 1.0
        )
        self.assertFalse(np.isfinite(aligned).any())
