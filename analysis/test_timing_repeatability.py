import unittest

import numpy as np
from benchmark_timing_repeatability import (
    IV,
    PARENT,
    POOL,
    WEIGHTED,
    timing_coefficients,
    timing_readouts,
)
from polar_stage_centers import stage_center_readouts
from test_stage_centers import fixture


class TimingRepeatabilityTests(unittest.TestCase):
    def test_paired_fits_are_symmetric_and_use_only_within_breath_movement(self):
        gen = np.random.default_rng(42)
        blocks = gen.normal(size=(2, 100, 10))
        response = blocks @ np.arange(10)
        ordinary = timing_coefficients(blocks.reshape(200, 10), response.ravel())
        blocks[0] += 5
        response[0] -= 20
        blocks[:, :20] = -100
        response[:, :20] = 50
        swapped = timing_coefficients(
            blocks[::-1].reshape(200, 10), response[::-1].ravel()
        )
        for name in ordinary:
            np.testing.assert_allclose(swapped[name], ordinary[name], atol=1e-12)

        # A phase-varying input that appears on just one breath has no cross-breath instrument.
        single = np.zeros_like(blocks)
        single[0] = gen.normal(size=(100, 10))
        fits = timing_coefficients(single.reshape(200, 10), single[..., 0].ravel())
        np.testing.assert_array_equal(fits[IV], 0)
        self.assertGreater(fits[WEIGHTED][0], fits[POOL][0])

    def test_frozen_causal_outputs_sustain_levels_and_restart_after_a_gap(self):
        packet, xyz, anchors, clock, rest, start = fixture()
        keep = (packet < 40) | (packet >= 42)
        inputs = packet[keep], xyz[keep], anchors, clock, rest, start
        waves = timing_readouts(*inputs)
        _, parent = stage_center_readouts(*inputs)

        np.testing.assert_allclose(waves[PARENT], parent, equal_nan=True, atol=1e-13)
        changed = xyz[keep].copy()
        changed[packet[keep] >= 38] = (1, 0, 0)
        other = timing_readouts(packet[keep], changed, anchors, clock, rest, start)
        for name, wave in waves.items():
            np.testing.assert_allclose(
                wave[clock < 38], other[name][clock < 38], equal_nan=True
            )
            self.assertTrue(np.isnan(wave[clock < 20]).all())
            self.assertTrue(np.isnan(wave[(clock >= 40.8) & (clock < 42)]).all())
            self.assertTrue(np.isfinite(wave[clock >= 42]).all())
            high = wave[(clock >= 26) & (clock < 30)]
            low = wave[(clock >= 35) & (clock < 39)]
            self.assertTrue(high.min() > 1 and low.max() < 0)
            self.assertLess(float(np.ptp(high)), 1e-7)
            self.assertLess(float(np.ptp(low)), 1e-4)
