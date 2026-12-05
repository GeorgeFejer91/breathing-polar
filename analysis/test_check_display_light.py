import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from check_display_light import check_recording, compare_light
from polar_control_display import DISPLAY_CHANNELS, paint_meter
from polar_voluntary_tracker import OUTLET_LABELS
from test_export_wearer_control import native_clock, xdf_stream


class DisplayLightTest(unittest.TestCase):
    def setUp(self):
        self.display_time = np.array([0.10, 0.50, 0.80, 1.10, 1.50, 1.90])
        self.levels = np.array([0.1, 0.6, 0.7, 0.4, 0.4, 0.4])
        self.light_time = np.arange(1001) / 500
        self.light = np.where(
            (self.light_time >= 0.523) & (self.light_time < 1.1245), 4.0, 0.1
        )
        self.settings = {
            "dark_max": 0.4,
            "light_min": 2.0,
            "earliest_s": -0.02,
            "latest_s": 0.08,
            "max_sample_gap_s": 0.005,
        }

    def compare(self):
        return compare_light(
            self.display_time,
            self.levels,
            self.display_time - 0.010,
            self.light_time,
            self.light,
            **self.settings,
        )

    def test_known_light_delay_keeps_the_native_sample_bracket(self):
        report = self.compare()
        self.assertTrue(report["all_edges_accounted_for"])
        self.assertEqual(len(report["matched"]), 2)
        edge = report["matched"][0]
        self.assertTrue(edge["bright"])
        np.testing.assert_allclose(edge["swap_to_light_s"], [0.022, 0.024])
        np.testing.assert_allclose(edge["emission_to_light_s"], [0.032, 0.034])

    def test_ambiguity_and_missing_edges_are_visible(self):
        self.light[(self.light_time >= 0.550) & (self.light_time < 0.556)] = 0.1
        ambiguous = self.compare()
        self.assertFalse(ambiguous["all_edges_accounted_for"])
        self.assertEqual(
            ambiguous["unmatched_swaps"][0]["reason"], "multiple_light_edges"
        )
        self.light.fill(0.1)
        missing = self.compare()
        self.assertFalse(missing["all_edges_accounted_for"])
        self.assertEqual(len(missing["unmatched_swaps"]), 2)
        self.assertEqual(missing["unmatched_swaps"][0]["reason"], "missing_light_edge")

    def test_dark_on_dropout_is_not_a_polar_emission(self):
        self.levels[3:] = np.nan
        report = self.compare()
        self.assertTrue(report["all_edges_accounted_for"])
        self.assertIsNone(report["matched"][1]["emission_to_light_s"])

    def test_missing_samples_do_not_qualify_an_optical_edge(self):
        keep = (self.light_time < 0.521) | (self.light_time > 0.530)
        self.light_time, self.light = self.light_time[keep], self.light[keep]
        report = self.compare()
        self.assertFalse(report["all_edges_accounted_for"])
        self.assertEqual(report["unmatched_swaps"][0]["reason"], "light_sampling_gap")

    def test_xdf_checks_source_identity_and_separate_device_clocks(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)
            sidecar = path / "meter.display.json"
            sidecar.write_text(
                json.dumps(
                    {
                        "polar_source_id": "front-strap",
                        "display_range": [-1, 2],
                        "max_polar_age_s": 0.25,
                        "photodiode_patch": True,
                    }
                )
            )
            polar_time = self.display_time - 0.010
            polar = np.zeros((len(polar_time), len(OUTLET_LABELS)))
            polar[:, 0] = self.levels
            display = np.column_stack(
                (self.levels, np.zeros(len(self.levels)), native_clock(polar_time, 2))
            )
            xdf = path / "timing.xdf"
            xdf.write_bytes(
                b"XDF:"
                + xdf_stream(
                    1, "PolarControl", "front-strap", OUTLET_LABELS, polar_time, polar
                )
                + xdf_stream(
                    2,
                    "PolarDisplay",
                    "meter",
                    DISPLAY_CHANNELS,
                    self.display_time,
                    display,
                )
                + xdf_stream(
                    3,
                    "PolarDisplayLight",
                    "photodiode",
                    ("light",),
                    self.light_time,
                    self.light[:, None],
                )
            )
            result = check_recording(xdf, sidecar, 0.005, **self.settings)
            self.assertTrue(result["all_edges_accounted_for"])
            np.testing.assert_allclose(
                result["matched"][0]["emission_to_light_s"], [0.032, 0.034]
            )

    def test_patch_pixels_switch_with_the_visible_level_only_when_enabled(self):
        from PySide6.QtGui import QGuiApplication, QImage
        from polar_control_display import DisplayScale

        app = QGuiApplication.instance() or QGuiApplication(
            ["test", "-platform", "offscreen"]
        )
        self.assertIsNotNone(app)
        scale = DisplayScale(-1, 2, 0.25, mapping="compressed")
        for width, height in ((420, 400), (760, 680)):
            image = QImage(width, height, QImage.Format.Format_RGB32)
            for value, expected in (
                (0.499, "#000000"),
                (0.50, "#ffffff"),
                (np.nan, "#000000"),
            ):
                frame = scale.frame(value, 0, 0)
                center_y = round((0.78 - 0.58 * scale.fraction(0.5)) * height)
                paint_meter(image, scale, frame)
                self.assertEqual(
                    image.pixelColor(width - 10, center_y).name(), "#111918"
                )
                paint_meter(image, scale, frame, photodiode_patch=True)
                self.assertEqual(
                    image.pixelColor(width - 28, center_y).name(), expected
                )


if __name__ == "__main__":
    unittest.main()
