import itertools
import math
import unittest

from polar_control_display import DisplayScale


class PolarDisplayTest(unittest.TestCase):
    def test_wide_drum_travel_keeps_full_display_gain_at_the_same_viewport(self):
        legacy = DisplayScale(-1, 2, 0.25, mapping="compressed")
        scale = DisplayScale(
            -2.25, 3.25, 0.25, mapping="compressed", outer_margin_spans=0.25
        )
        self.assertEqual(scale.viewport, legacy.viewport)
        for raw in (-2, -1.94, 0, 0.5, 1, 2.94, 3):
            frame = scale.frame(raw, 0, 0)
            self.assertEqual(frame.level, raw)
            self.assertFalse(frame.clipped or frame.compressed)
        self.assertAlmostEqual(scale.fraction(3) - scale.fraction(2.94), 0.01)
        self.assertAlmostEqual(scale.fraction(-1.94) - scale.fraction(-2), 0.01)
        self.assertGreater(scale.shown_level(4), scale.shown_level(3.5))
        self.assertLess(scale.shown_level(4), scale.viewport[1])
        self.assertLess(scale.shown_level(-3), scale.shown_level(-2.5))
        self.assertGreater(scale.shown_level(-3), scale.viewport[0])

    def test_explicit_margins_require_compression_and_a_positive_finite_width(self):
        for margin in (0, -0.5, math.nan, math.inf):
            with (
                self.subTest(margin=margin),
                self.assertRaisesRegex(ValueError, "margin"),
            ):
                DisplayScale(
                    -1, 2, 0.25, mapping="compressed", outer_margin_spans=margin
                )
        with self.assertRaisesRegex(ValueError, "compressed"):
            DisplayScale(-1, 2, 0.25, outer_margin_spans=0.25)

    def test_compressed_margins_show_each_hold_on_the_original_setup_guide_scale(self):
        scale = DisplayScale(-1, 2, 0.25, mapping="compressed")
        self.assertEqual(scale.viewport, (-2.5, 3.5))
        for raw, shown in (
            (-2.5, -1.75),
            (-1, -1),
            (-0.4, -0.4),
            (0.5, 0.5),
            (1.65, 1.65),
            (2, 2),
            (3.5, 2.75),
            (5, 3),
        ):
            for tick in range(41):
                frame = scale.frame(raw, tick / 10, tick / 10 + 0.016)
                self.assertEqual((frame.raw, frame.level), (raw, shown))
                self.assertEqual(frame.compressed, raw != shown)
                self.assertFalse(frame.clipped)
                self.assertAlmostEqual(scale.fraction(frame.level), (shown + 2.5) / 6)
        lost = scale.frame(5, 1, 1.26)
        self.assertIsNone(lost.level)
        self.assertFalse(lost.compressed)
        self.assertEqual(scale.frame(-2.5, 5, 5).level, -1.75)

    def test_rendered_dot_moves_across_recorded_extremes_even_after_resizing(self):
        from polar_control_display import paint_meter
        from PySide6.QtGui import QGuiApplication, QImage

        app = QGuiApplication.instance() or QGuiApplication(
            ["test", "-platform", "offscreen"]
        )
        self.assertIsNotNone(app)
        scale = DisplayScale(-1, 2, 0.25, mapping="compressed")
        # Half-span moves near the largest archived matched-timing levels in both directions.
        levels = (
            -4.657,
            -4.157,
            -2.446,
            -1,
            0,
            0.05,
            0.5,
            1,
            2,
            2.6,
            5.41,
            6.513,
            7.013,
        )
        for width, height in ((760, 680), (600, 500), (420, 400)):
            image = QImage(width, height, QImage.Format.Format_RGB32)
            centers = []
            for level in levels:
                frame = scale.frame(level, 0, 0)
                paint_meter(image, scale, frame)
                x = round(0.46 * width)
                marker = "#ffc176" if frame.compressed else "#7ae3c8"
                rows = [
                    y
                    for y in range(int(0.2 * height), int(0.78 * height))
                    if image.pixelColor(x, y).name() == marker
                ]
                self.assertTrue(rows)
                centers.append((rows[0] + rows[-1]) / 2)
            self.assertTrue(
                all(y - z >= 1 for y, z in itertools.pairwise(centers)),
                (height, centers),
            )
            for base, change in ((5, 0.1), (-4, -0.1)):
                tick_centers = []
                dot_centers = []
                for raw in (base, base + change):
                    frame = scale.frame(raw, 0, 0)
                    paint_meter(image, scale, frame)
                    dot_y = (0.78 - 0.58 * scale.fraction(frame.level)) * height
                    solid = [
                        y
                        for y in range(round(dot_y) - 25, round(dot_y) + 26)
                        if image.pixelColor(round(0.46 * width), y).name() == "#ffc176"
                    ]
                    dot_centers.append((solid[0] + solid[-1]) / 2)
                    # The numbered mark extends farther left than any quarter-span tick.
                    x = round(0.2 * width - 19)
                    near = range(round(dot_y) - 10, round(dot_y) + 11)
                    weights = [max(0, image.pixelColor(x, y).blue() - 24) for y in near]
                    self.assertGreater(sum(weights), 0)
                    tick_centers.append(
                        sum(y * weight for y, weight in zip(near, weights))
                        / sum(weights)
                    )
                ruler_shift = tick_centers[1] - tick_centers[0]
                relative_shift = ruler_shift - (dot_centers[1] - dot_centers[0])
                self.assertGreater(ruler_shift * math.copysign(1, change), 3)
                self.assertAlmostEqual(
                    relative_shift, change * 0.58 * height / 6, delta=0.8
                )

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
