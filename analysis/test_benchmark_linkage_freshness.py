import unittest

import numpy as np
from benchmark_linkage_freshness import anchored_readouts, endpoint_age_bound
from benchmark_linkage_packets import NS
from polar_packet_readout import MAX_AGE_S


class LinkageFreshnessTest(unittest.TestCase):
    def test_anchor_must_be_observed_and_endpoint_at_or_after_marker(self):
        bound = endpoint_age_bound(
            4 * NS,
            11.8,
            12.5,
            np.array([4 * NS, 3 * NS, 4 * NS]),
            np.array([12.1, 13.0, 12.6]),
        )
        self.assertTrue(np.isinf(bound[:2]).all())
        self.assertAlmostEqual(bound[2], 0.8)
        self.assertGreater(bound[2], MAX_AGE_S)

    def test_age_bound_includes_drift_in_the_conservative_direction(self):
        bound = endpoint_age_bound(
            5 * NS,
            1.0,
            1.3,
            np.array([105 * NS]),
            np.array([101.2]),
            clock_drift=0.0005,
        )
        np.testing.assert_allclose(bound, [0.25])

    def test_gating_blanks_old_values_and_passes_fresh_levels_unaltered(self):
        stamps = np.array([1.2, 1.4, 1.6]) * NS
        received = np.array([0.3, 0.48, 1.18])
        ticks = np.array([0.26, 0.40, 0.54, 1.19, 1.55])
        existing = np.array([0.0, 1.18, 1.18, -1.32, -1.32])
        readings = anchored_readouts(None, stamps, received, None, ticks, existing)
        np.testing.assert_allclose(
            readings["anchor 150 ms"],
            [np.nan, 1.18, 1.18, -1.32, np.nan],
            equal_nan=True,
        )
