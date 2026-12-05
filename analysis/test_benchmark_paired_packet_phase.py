import unittest

import numpy as np
from benchmark_paired_packet_phase import packet_phase_readout
from benchmark_paired_rotor_geometry import setup


class PairedPacketPhaseTest(unittest.TestCase):
    def test_aligned_packet_ends_reduce_median_age_without_changing_a_held_level(self):
        travel = np.full(250, 2.0)
        apparent = np.tile([1000.0, 0.0, 0.0], (len(travel), 1))
        geometry = setup(20)
        time, aligned, age_aligned = packet_phase_readout(
            travel, apparent, 0, 0, (None, None), 0, geometry
        )
        _, staggered, age_staggered = packet_phase_readout(
            travel, apparent, 0, 18, (None, None), 0, geometry
        )
        hold = time >= 1
        np.testing.assert_allclose(aligned[hold], 2.0, atol=0.03)
        np.testing.assert_allclose(staggered[hold], aligned[hold], atol=1e-10)
        self.assertGreater(
            np.median(age_staggered[hold]),
            np.median(age_aligned[hold]) + 0.034,
        )

    def test_a_missing_support_stream_leaves_no_fresh_paired_height(self):
        travel = np.full(250, 2.0)
        apparent = np.tile([1000.0, 0.0, 0.0], (len(travel), 1))
        support = np.r_[np.zeros(9), np.full(30, np.nan)]
        time, values, age = packet_phase_readout(
            travel, apparent, 0, 0, (None, support), 0, setup(20)
        )
        self.assertTrue(np.isfinite(values[(time >= 0.6) & (time < 1.5)]).all())
        self.assertTrue(np.isnan(values[time >= 2.5]).all())
        self.assertTrue(np.isnan(age[time >= 2.5]).all())
