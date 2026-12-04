import unittest

import numpy as np
from benchmark_normal_setup import OFFSET, ORIGINAL, REFIT, readouts
from polar_setup_tempo import normal_center_shift
from polar_stage_centers import pause_setup_readout
from test_stage_centers import fixture


class NormalSetupTest(unittest.TestCase):
    def test_offset_uses_each_cycles_midpoint_and_preserves_every_original_increment(
        self,
    ):
        x = np.arange(200) / 10
        cue = 0.25 * np.sin(2 * np.pi * x / 10)
        measured = 0.5 + 2 * cue
        measured[:100] += 0.4
        measured[100:] += 1.0
        shift = normal_center_shift(measured, cue)
        self.assertAlmostEqual(shift, -0.7)
        self.assertEqual(normal_center_shift(0.5 + cue, cue), 0.0)
        held = np.repeat([-0.8, 0.27, 0.28, 1.07, 3.2], 40)
        np.testing.assert_allclose(
            np.diff(held + shift), np.diff(held), rtol=0, atol=1e-14
        )

    def test_flat_partial_or_nonfinite_normal_breath_invalidates_the_capture(self):
        wave = np.arange(200, dtype=float)
        for bad in (
            wave[:199],
            wave.reshape(2, 100),
            np.where(wave == 3, np.nan, wave),
            np.r_[wave[:100], np.zeros(100)],
            np.r_[np.zeros(100), wave[100:]],
        ):
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                normal_center_shift(bad, wave)
        with self.assertRaises(ValueError):
            normal_center_shift(wave, wave[:199])

    def test_reusing_original_trial_reproduces_independent_pause_tracker(self):
        args = fixture()
        waves, params = readouts(*args, normal_start=args[-1], normal_end=args[-1] + 40)
        self.assertEqual(params["output_shift"], 0.0)
        expected = np.where(
            args[3] >= args[-1] + 40, pause_setup_readout(*args), np.nan
        )
        for key in (ORIGINAL, OFFSET, REFIT):
            np.testing.assert_allclose(waves[key], expected, atol=1e-12, rtol=0)

    def test_later_normal_breaths_change_only_height_and_do_not_use_future_packets(
        self,
    ):
        packet, xyz, anchors, clock, rest, start = fixture()
        normal = (packet >= 20) & (packet < 40)
        pitch = 0.03 + 0.04 * np.sin(2 * np.pi * packet[normal] / 10)
        xyz[normal] = np.column_stack(
            (np.sin(pitch), np.zeros_like(pitch), np.cos(pitch))
        )
        waves, params = readouts(packet, xyz, anchors, clock, rest, start, 20.0, 40.0)
        self.assertGreater(abs(params["output_shift"]), 0.05)
        stop = 50.07
        prior = clock <= stop
        packet_prior = packet <= stop
        early, p = readouts(
            packet[packet_prior],
            xyz[packet_prior],
            anchors,
            clock[prior],
            rest,
            start,
            20.0,
            40.0,
        )
        self.assertAlmostEqual(p["output_shift"], params["output_shift"])
        np.testing.assert_allclose(
            early[OFFSET], waves[OFFSET][prior], rtol=0, atol=1e-12
        )
        steady = clock >= 40
        np.testing.assert_allclose(
            waves[OFFSET][steady] - waves[ORIGINAL][steady], params["output_shift"]
        )


if __name__ == "__main__":
    unittest.main()
