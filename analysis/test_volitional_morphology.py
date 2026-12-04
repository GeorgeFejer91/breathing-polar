import unittest

import numpy as np
from benchmark_volitional_beats import beat_windows
from benchmark_volitional_morphology import (
    fuse,
    motion_level,
    shape_level,
    shape_template,
)
from reconstruct_pilot_feedback import PACKET_SAMPLES


class MorphologyTests(unittest.TestCase):
    def test_signed_beat_preserves_direction_and_waits_for_packet(self):
        rate = 100
        time = np.arange(10 * PACKET_SAMPLES) / rate
        raw = np.column_stack(
            (np.sin(2 * np.pi * 12 * time), np.zeros_like(time), np.ones_like(time))
        )
        observed, ready, signed = beat_windows(
            time, raw, rate, markers=np.array([1.0, 2.0]), signed=True
        )
        _, _, opposite = beat_windows(
            time, -raw, rate, markers=np.array([1.0, 2.0]), signed=True
        )
        _, _, energy = beat_windows(time, raw, rate, markers=np.array([1.0, 2.0]))
        _, _, opposite_energy = beat_windows(
            time, -raw, rate, markers=np.array([1.0, 2.0])
        )
        np.testing.assert_array_equal(observed, [1.0, 2.0])
        np.testing.assert_array_equal(signed, -opposite)
        np.testing.assert_array_equal(energy, opposite_energy)
        self.assertTrue(np.all(ready >= observed + 0.14 - 1e-12))
        self.assertTrue(
            np.isin(ready, time[PACKET_SAMPLES - 1 :: PACKET_SAMPLES]).all()
        )

    def test_beat_level_is_causal_fresh_and_does_not_inherit_a_gap(self):
        time = np.arange(80) / 10
        packet = time[(time < 3) | (time >= 4.2)]
        ready = np.array([0.2, 0.8, 1.8, 4.4, 5.1])
        shape = motion_level(packet, ready, np.array([0.2, 0.2, 0.2, 0.8, 0.9]), time)
        changed = motion_level(packet, ready, np.array([0.2, 0.2, 0.2, 0.8, 1.9]), time)
        np.testing.assert_array_equal(shape[time < 5.1], changed[time < 5.1])
        self.assertTrue(np.isnan(shape[time == 4.2]).all())
        np.testing.assert_allclose(shape[(time >= 4.4) & (time < 5.1)], 0.8)
        self.assertTrue(np.isnan(shape[time > 6.9]).all())

    def test_blending_retains_uncapped_tilt_and_fixed_setup_polarity(self):
        low_shape = np.array([-1.0, 0.0, 0.0])
        high_shape = -low_shape
        templates = np.stack([low_shape] * 6 + [high_shape] * 6)
        anchors = np.linspace(-1, 1, len(templates))
        fit = shape_template(templates, anchors)
        np.testing.assert_allclose(
            shape_level(np.stack([low_shape, high_shape]), fit), [0.2, 0.8]
        )
        result = fuse(
            np.array([-2.0, 0.5, 2.0, 3.0]), np.array([0.8, np.nan, 0.8, 0.8]), 0.45
        )
        self.assertLess(result[0], 0)
        self.assertGreater(result[2], 1)
        self.assertAlmostEqual(result[3] - result[2], 0.55)
        self.assertEqual(result[1], 0.5)
