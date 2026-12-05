import unittest

import numpy as np
from benchmark_linkage_headroom import Drive
from benchmark_linkage_input_play import bench_case, feed, reversal_loss_bound


class LinkageInputPlayTest(unittest.TestCase):
    def test_equal_and_opposite_weighted_motion_requires_both_paths_to_move(self):
        excursion = np.r_[np.zeros(20), np.linspace(0, 0.5, 50), np.full(20, 0.5)]
        tapes = excursion[:, None] * [3, -1]
        np.testing.assert_allclose(feed(tapes, (0, 0)), 0, atol=1e-12)
        self.assertGreater(np.ptp(feed(tapes, (0, 0.2))), 0.05)

    def test_loss_bound_accounts_for_each_stage_in_tape_units(self):
        self.assertAlmostEqual(reversal_loss_bound(3, (0.1, 0.3), 0.05), 0.4)

    def test_loaded_reversal_and_zero_sum_control_are_distinguished(self):
        drive = Drive(3, 3, 0, -2.5, 20)
        ideal = bench_case(drive, (0, 0), 0, 12, 1, (1, 1))
        loaded = bench_case(drive, (0.2, 0.2), 0.1, 12, 1, (1, 1))
        exchange = bench_case(drive, (0, 0), 0, 12, 1, (3, -1))
        self.assertGreater(ideal["signed_step_mm"], 0.42)
        self.assertLess(loaded["signed_step_mm"], 0.1)
        self.assertIsNotNone(ideal["response_s"])
        self.assertIsNone(loaded["response_s"])
        self.assertLess(abs(exchange["signed_step_mm"]), 0.01)
