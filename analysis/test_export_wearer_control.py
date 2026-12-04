import json
import unittest
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory

import numpy as np
from export_wearer_control import export_xdf
from polar_control_display import DISPLAY_CHANNELS
from polar_voluntary_tracker import OUTLET_LABELS
from score_wearer_control import load_samples, score


def xdf_chunk(tag, payload, stream_id=None):
    body = pack("<H", tag)
    if stream_id is not None:
        body += pack("<I", stream_id)
    body += payload
    return pack("<BI", 4, len(body)) + body


def native_clock(time, stream_id):
    return 40 * stream_id + time * (1 + 1e-6 * stream_id)


def xdf_stream(stream_id, kind, source_id, labels, time, values, *, clocks=True):
    channels = "".join(f"<channel><label>{label}</label></channel>" for label in labels)
    header = (
        f"<info><name>{kind}</name><type>{kind}</type><source_id>{source_id}</source_id>"
        f"<channel_count>{len(labels)}</channel_count><nominal_srate>0</nominal_srate>"
        f"<channel_format>double64</channel_format><desc><channels>{channels}</channels></desc></info>"
    )
    chunks = [xdf_chunk(2, header.encode(), stream_id)]
    if clocks:
        for marker in (0, 10, 20, 30):
            local = native_clock(marker, stream_id)
            chunks.append(xdf_chunk(4, pack("<dd", local, marker - local), stream_id))
    data = pack("<BI", 4, len(time))
    data += b"".join(
        pack("<Bd" + "d" * len(labels), 8, native_clock(t, stream_id), *row)
        for t, row in zip(time, values, strict=True)
    )
    chunks.append(xdf_chunk(3, data, stream_id))
    footer = f"<info><sample_count>{len(time)}</sample_count></info>"
    chunks.append(xdf_chunk(6, footer.encode(), stream_id))
    return b"".join(chunks)


class WearerExportTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.xdf = root / "session.xdf"
        self.samples = root / "samples.csv"
        self.setup = root / "session-polar.setup.json"
        self.display = root / "session-display.display.json"
        self.setup.write_text(
            json.dumps(
                {
                    "windows_lsl_s": {
                        name: [native_clock(start, 2), native_clock(start + 1, 2)]
                        for name, start in (("low", 1), ("middle", 3), ("high", 5))
                    },
                }
            )
        )
        self.display.write_text(
            json.dumps(
                {
                    "polar_source_id": "session-polar",
                    "display_range": [-1, 2],
                    "max_polar_age_s": 0.3,
                }
            )
        )

    def make_recording(self, *, mismatch=False, clocks=True):
        time = np.arange(221) / 10
        effort = np.interp(
            time,
            [0, 2, 3, 4, 5, 6, 8, 12, 16, 20, 22],
            [0, 0, 0.5, 0.5, 1, 1, 2.2, 2.2, -0.5, -0.5, 0.5],
        )
        force = 25 + np.where(effort < 0.5, -10, -20) * (effort - 0.5)
        polar_time = time[65:] + 0.025
        polar = effort[65:].copy()
        polar[-1] = np.nan
        shown = np.clip(polar, -1, 2)
        display_flags = (shown != polar).astype(float)
        display_flags[-1] = np.nan
        linked = native_clock(polar_time, 3)
        linked[-1] = np.nan
        if mismatch:
            linked[30] += 0.02
        missing = np.full(len(polar), np.nan)
        self.xdf.write_bytes(
            b"XDF:"
            + xdf_chunk(1, b"<info><version>1.0</version></info>")
            + xdf_stream(
                1,
                "Respiration",
                "belt",
                ("Force",),
                time,
                force[:, None],
                clocks=clocks,
            )
            + xdf_stream(
                2,
                "PolarControl",
                "session-polar",
                OUTLET_LABELS,
                polar_time,
                np.column_stack(
                    (polar, missing, missing, native_clock(polar_time - 0.01, 2))
                ),
            )
            + xdf_stream(
                3,
                "PolarDisplay",
                "session-display",
                DISPLAY_CHANNELS,
                polar_time + 0.017,
                np.column_stack((shown, display_flags, linked)),
            )
        )

    def export(self):
        return export_xdf(self.xdf, self.setup, self.display, self.samples, 0.005)

    def test_scored_export_keeps_scale_dropout_and_observed_delay(self):
        self.make_recording()
        report = self.export()
        self.assertEqual(report["linked_display_frames"], 155)
        self.assertEqual(
            report["vernier_force_anchors"], {"low": 30, "middle": 25, "high": 15}
        )
        samples = load_samples(self.samples)
        np.testing.assert_allclose(
            samples["vernier"][:, 0], np.arange(221) / 10, atol=1e-12
        )
        np.testing.assert_allclose(
            samples["display"][:, 0] - samples["polar"][:, 0], 0.017
        )
        self.assertTrue(np.isnan(samples["display"][-1, 1]))
        self.assertTrue(np.isnan(samples["polar"][-1, 1]))
        self.assertAlmostEqual(max(samples["vernier"][:, 1]), 2.2)
        self.assertAlmostEqual(min(samples["vernier"][:, 1]), -0.5)
        block = {
            "name": "box",
            "condition": "synthetic",
            "start_s": 6.5,
            "end_s": 21,
            "events": [
                {
                    "kind": "hold",
                    "label": "high",
                    "start_s": 8,
                    "end_s": 12,
                    "airflow_verified": False,
                }
            ],
        }
        result = score(samples, [block], settle=0.25, max_age=0.2, min_excursion=0.1)
        hold = result["blocks"][0]["events"][0]["outputs"]
        self.assertLess(hold["polar"]["level_mae"], 1e-12)
        self.assertAlmostEqual(hold["display"]["level_mae"], 0.2)
        self.assertGreater(result["blocks"][0]["waveforms"]["polar"]["signed_r"], 0.99)

    def test_requires_clock_offsets_and_a_unique_link_from_display_to_polar(self):
        for problem, message in (
            ({"clocks": False}, "XDF clock offsets"),
            ({"mismatch": True}, "link to one recorded Polar emission"),
        ):
            with self.subTest(problem=problem):
                self.make_recording(**problem)
                with self.assertRaisesRegex(ValueError, message):
                    export_xdf(self.xdf, self.setup, self.display, self.samples, 0.005)
                self.assertFalse(self.samples.exists())
