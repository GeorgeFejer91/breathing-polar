import base64
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from benchmark_polar_timing_marker import CONTACTS, frames, insert_pulses
from check_polar_timing_marker import (
    CONTACT_LABELS,
    CONTACT_TYPE,
    NS,
    contact_brackets,
    contact_uncertainty,
    inspect_xdf,
    pulses,
    timing_anchor,
)
from polar_acc_capture import RAW_ACC_LABELS, RAW_ACC_TYPE
from stream_combiner_gauges import stream_format
from test_export_wearer_control import xdf_stream
from test_polar_packet_readout import PATH, encode


class PolarTimingMarkerTest(unittest.TestCase):
    RATE = 200
    TIMES = CONTACTS + 0.8
    EDGES = np.column_stack((TIMES - 0.002, TIMES))

    def motion(self, times):
        baseline = np.tile([0, 0, 1000], (36 * 30, 1))
        return insert_pulses(baseline, self.RATE, times, np.array([1.0, 0, 0]), 400)

    def test_decodes_xdf_and_brackets_the_native_mark(self):
        packets = frames(self.motion(self.TIMES), self.RATE)
        rows = [
            [str(i + 1), base64.b64encode(encode(p.sensor_ns, p.xyz_mg)).decode()]
            for i, p in enumerate(packets)
        ]
        clock = np.arange(0, 5.4, 0.002)
        contact = np.any(
            (clock[:, None] >= self.TIMES) & (clock[:, None] < self.TIMES + 0.026),
            axis=1,
        ).astype(float)
        setup = {
            "raw_osc_source_id": "sensor",
            "axis_stream": PATH,
            "sample_rate_hz": 200.0,
        }
        with TemporaryDirectory() as temp:
            path = Path(temp) / "timing.xdf"
            raw_stream = b"XDF:" + xdf_stream(
                1,
                RAW_ACC_TYPE,
                "sensor",
                RAW_ACC_LABELS,
                [p.received_s for p in packets],
                rows,
                strings=True,
            )
            path.write_bytes(
                raw_stream
                + xdf_stream(
                    2, CONTACT_TYPE, "switch", CONTACT_LABELS, clock, contact[:, None]
                )
            )
            result = inspect_xdf(path, setup, tolerance_s=0.002)
            early = clock < 4
            path.write_bytes(
                raw_stream
                + xdf_stream(
                    2,
                    CONTACT_TYPE,
                    "switch",
                    CONTACT_LABELS,
                    clock[early],
                    contact[early, None],
                )
            )
            with self.assertRaisesRegex(ValueError, "matching deadline"):
                inspect_xdf(path, setup, tolerance_s=0.002)
        self.assertTrue(result["qualified"])
        self.assertEqual(result["matching_trains"], 1)
        self.assertGreater(
            result["confirmation_not_before_s"], result["last_marker_packet_receipt_s"]
        )
        lo, hi = result["marker_host_bracket_s"]
        event = (result["device_marker_ns"] - NS) / NS
        self.assertLessEqual(lo, event)
        self.assertGreaterEqual(hi, event)
        self.assertLess(result["marker_uncertainty_s"], 0.05)

    def test_duplicate_valid_train_is_ambiguous(self):
        packets = frames(self.motion(np.r_[self.TIMES, self.TIMES + 1.15]), self.RATE)
        report = timing_anchor(pulses(packets, self.RATE), self.EDGES, 0.002)
        self.assertFalse(report["qualified"])
        self.assertEqual(report["matching_trains"], 2)

    def test_packet_gap_inside_train_cannot_supply_a_marker(self):
        packets = frames(self.motion(self.TIMES), self.RATE)
        packets.pop(5)
        report = timing_anchor(pulses(packets, self.RATE), self.EDGES, 0.002)
        self.assertFalse(report["qualified"])
        self.assertEqual(report["matching_trains"], 0)

    def test_recognized_sequence_with_late_receipt_fails_precision(self):
        delay = np.full(30, 0.12)
        packets = frames(self.motion(self.TIMES), self.RATE, delay)
        report = timing_anchor(pulses(packets, self.RATE), self.EDGES, 0.002)
        self.assertEqual(report["matching_trains"], 1)
        self.assertFalse(report["qualified"])
        self.assertGreater(report["marker_uncertainty_s"], 0.12)

    def test_contact_gaps_fail_before_clock_matching(self):
        time = np.arange(0, 4, 0.002)
        contact = np.any(
            (time[:, None] >= self.TIMES) & (time[:, None] < self.TIMES + 0.026), axis=1
        )
        keep = (time < 0.795) | (time > 0.805)
        with self.assertRaisesRegex(ValueError, "tight time brackets"):
            contact_brackets(time[keep], contact[keep])

    def test_serial_contact_roundtrip_expands_the_measurement_bracket(self):
        desc = {
            "timestamp_method": ["host_request_reply_midpoint"],
            "max_roundtrip_ms": ["4"],
        }
        self.assertEqual(stream_format(CONTACT_LABELS)[1], CONTACT_TYPE)
        allowance = contact_uncertainty({"desc": [desc]})
        self.assertEqual(allowance, 0.002)
        clock = np.arange(0, 4, 0.002)
        contact = np.any(
            (clock[:, None] >= self.TIMES) & (clock[:, None] < self.TIMES + 0.026),
            axis=1,
        )
        observed = contact_brackets(clock, contact)
        expanded = contact_brackets(clock, contact, sample_uncertainty_s=allowance)
        np.testing.assert_allclose(
            expanded - observed, np.tile([-0.002, 0.002], (4, 1))
        )
