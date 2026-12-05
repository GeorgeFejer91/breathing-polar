import unittest

import numpy as np
from benchmark_straight_back_alignment import (
    direct_readout,
    largest_passing_transfer,
    score_perturbation,
)
from benchmark_straight_back_packets import ANCHORS, measure_travel


class StraightBackAlignmentTests(unittest.TestCase):
    def test_batch_short_readout_matches_live_packet_readout(self):
        clock = np.arange(450) * 0.02
        inputs = np.stack((np.sin(clock * 2) * 2, np.cos(clock) * 8))
        for phase in (0, 12, 24):
            t, batch = direct_readout(inputs, phase)
            for index, row in enumerate(inputs):
                t_actual, live = measure_travel(row, ANCHORS, 200, phase, "jitter")
                np.testing.assert_array_equal(t, t_actual)
                np.testing.assert_allclose(batch[index], live[:, 2], atol=1e-10)

    def test_tolerance_requires_both_misalignment_directions_and_every_lower_transfer(
        self,
    ):
        rows = [
            {"transfer": factor, "bearing_deg": angle, "all_passed": ok}
            for factor, pair in (
                (0.0, (True, True)),
                (0.25, (False, True)),
                (0.5, (True, True)),
            )
            for angle, ok in zip((-15, 15), pair, strict=True)
        ]
        self.assertEqual(largest_passing_transfer(rows, (-15, 15)), 0.0)
        self.assertEqual(largest_passing_transfer(rows, (15,)), 0.5)

    def test_alignment_checks_each_direction_height_and_packet_phase(self):
        result = score_perturbation(np.zeros((1, 450)), np.array([4.0]), 0.10, 0)
        self.assertEqual(result["pair_count"], 18)
        self.assertTrue(result["all_passed"])


if __name__ == "__main__":
    unittest.main()
