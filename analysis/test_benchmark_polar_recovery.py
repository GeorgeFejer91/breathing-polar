import unittest

import numpy as np

from benchmark_polar_direction import NO_SETUP, PACED
from benchmark_polar_recovery import SwitchRule, announce, majority, packet_speed, published_evidence, qualifies
from benchmark_polar_refinement import evidence_bank


class PolarRecoveryTest(unittest.TestCase):
    def test_packet_speed_uses_arrival_times_and_ignores_duplicate_updates(self):
        packet_times = np.array([0., 0., .4, .4, .9, .9, np.nan, 2.3, 2.3, 2.6])
        values = np.array([0., 100., .8, 100., 1.8, 100., 0., 4.6, 100., 5.2])
        result = packet_speed(values, packet_times, 2)
        np.testing.assert_allclose(result[2:6], 2.)
        self.assertTrue(np.isnan(result[[0, 1, 6, 7, 8]]).all())
        self.assertAlmostEqual(result[9], 2.)

    def test_persistence_requires_multiple_distinct_packets_when_enabled(self):
        wave = np.arange(10, dtype=float)
        signed = np.ones(10)
        arrived = np.repeat([0., .36, .72, 1.08, 1.44], 2)
        rule = SwitchRule("leaky sum", .99, 1.1, 0, 0., True, False)
        result = announce(wave, signed, arrived, rule, scale=np.ones(10))
        np.testing.assert_array_equal(result[:2], -1)
        np.testing.assert_array_equal(result[2:], 0)

    def test_no_backdating_or_carry_across_packet_gap(self):
        wave = np.sin(np.arange(340) / 10)
        slope = np.cos(np.arange(340) / 10)
        clock = .36 * np.floor(np.arange(340) / 3.6)
        clock[97:113] = np.nan
        for rule in (SwitchRule("leaky sum", .68, 1.2, 8, .12, True, True),
                     SwitchRule("threshold", 0., .25, 10, .12, False, False),
                     SwitchRule("adaptive duration", .62, .55, 10, 0., False, False, .85)):
            prefix = announce(wave[:178], slope[:178], clock[:178], rule)
            full = announce(wave, slope, clock, rule)
            np.testing.assert_array_equal(prefix, full[:178])
            np.testing.assert_array_equal(full[97:113], -1)

    def test_eligibility_checks_recall_and_limits_false_reversals(self):
        base = dict(event_recall=.61, event_f1=.61, f1_1s=.43, balanced_accuracy=.72,
                    brief_per_min=0., extra_per_min=8., coverage=1., abs_delay_s=.68)
        improved = dict(base, event_recall=.64)
        self.assertTrue(qualifies(improved, base))
        self.assertFalse(qualifies(dict(improved, brief_per_min=.6), base))
        self.assertFalse(qualifies(dict(improved, abs_delay_s=.8), base))

    def test_published_evidence_reproduces_the_prior_iteration(self):
        wave = np.sin(np.arange(340) / 17)
        wave[96:109] = np.nan
        previous = dict(evidence_bank(wave))
        for regime, method in ((NO_SETUP, ("dual slope blend", 8, .65)),
                               (PACED, ("oscillator blend", 2., 0.))):
            np.testing.assert_array_equal(published_evidence(wave, regime), previous[method])

    def test_extremum_retreat_rejects_an_opposite_slope_without_displacement(self):
        wave = np.r_[np.linspace(0, 1, 4), np.ones(4), .95, .7, .5]
        slope = np.r_[np.ones(4), -np.ones(7)]
        rule = SwitchRule("threshold", 0., .3, 0, .2, False, False)
        state = announce(wave, slope, np.arange(len(wave), dtype=float), rule,
                         scale=np.ones(len(wave)), amplitude=np.ones(len(wave)))
        np.testing.assert_array_equal(state[:9], 0)
        np.testing.assert_array_equal(state[9:], 1)

    def test_vote_requires_two_agreeing_directions_and_preserves_unknown(self):
        np.testing.assert_array_equal(majority([[0, -1, 0, -1], [1, 1, 0, -1], [1, 0, -1, 1]]),
                                      [1, -1, 0, -1])
