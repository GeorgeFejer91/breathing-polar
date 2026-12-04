import math
import unittest

from polar_control_display import DisplayScale


class PolarDisplayTest(unittest.TestCase):
    def test_setup_levels_and_outside_levels_use_same_fixed_scale(self):
        scale = DisplayScale(-1.0, 2.0, 0.25)
        frames = [scale.frame(x, 10.0, 10.1) for x in (-0.4, 0, 0.5, 1, 1.65)]
        self.assertEqual([frame.level for frame in frames], [-0.4, 0, 0.5, 1, 1.65])
        self.assertTrue(all(not frame.clipped for frame in frames))
        self.assertEqual([scale.fraction(x) for x in (-1, 0.5, 2)], [0, 0.5, 1])

    def test_viewport_clipping_is_separate_from_the_received_level(self):
        scale = DisplayScale(-1.0, 2.0, 0.25)
        for raw, visible in ((-1.6, -1.0), (2.43, 2.0)):
            frame = scale.frame(raw, 10.0, 10.1)
            self.assertEqual((frame.raw, frame.level), (raw, visible))
            self.assertTrue(frame.clipped)

    def test_no_display_for_future_stale_or_missing_samples(self):
        scale = DisplayScale(-1.0, 2.0, 0.25)
        for value, emitted, drawn in (
            (0.8, 2.0, 1.9),
            (0.8, 2.0, 2.26),
            (math.nan, 2.0, 2.1),
        ):
            frame = scale.frame(value, emitted, drawn)
            self.assertIsNone(frame.level)
            self.assertIsNone(frame.emitted_at)
            self.assertFalse(frame.clipped)

    def test_rejects_bounds_that_remove_headroom(self):
        with self.assertRaises(ValueError):
            DisplayScale(0, 1, 0.25)
