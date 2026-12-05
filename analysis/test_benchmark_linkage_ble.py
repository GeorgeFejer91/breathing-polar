import io
import struct
import unittest

import numpy as np
from benchmark_linkage_ble import (
    ATT_ACCELERATION,
    ATT_START_ACCELERATION,
    COUNT,
    HEADER,
    NS,
    apply_schedule,
    capture_times,
    frame_receipts,
    receipt_trace,
    summarize_coverage,
)


def acl_record(handle, body, time, flags=5):
    acl = struct.pack("<HH", handle, len(body)) + body
    return struct.pack(">4IQ", len(acl), len(acl), flags, 0, time) + acl


class LinkageBleTest(unittest.TestCase):
    def test_start_request_matches_acceleration_connection(self):
        body = ATT_ACCELERATION + struct.pack("<Q", 123456) + b"\x01" + bytes(6 * COUNT)
        pdu = struct.pack("<HH", len(body), 4) + body
        start = (
            struct.pack("<HH", len(ATT_START_ACCELERATION), 4) + ATT_START_ACCELERATION
        )
        capture = (
            HEADER
            + acl_record(0x0801, start, 10, flags=4)
            + acl_record(0x0800, start, 15, flags=4)
            + acl_record(0x2800, pdu[:90], 20)
            + acl_record(0x1800, pdu[90:], 30)
        )
        rows, requests = capture_times(io.BytesIO(capture))
        np.testing.assert_array_equal(rows, [[123456, 30]])
        self.assertEqual(requests, [15])

    def test_receipt_is_at_completion_and_ignores_ecg_and_transmits(self):
        body = ATT_ACCELERATION + struct.pack("<Q", 123456) + b"\x01" + bytes(6 * COUNT)
        pdu = struct.pack("<HH", len(body), 4) + body
        unrelated = struct.pack("<HH", len(body), 4) + body[:3] + b"\0" + body[4:]
        capture = (
            HEADER
            + acl_record(0x2800, pdu[:90], 20)
            + acl_record(0x2801, unrelated, 22)
            + acl_record(0x2801, pdu, 23, flags=4)
            + acl_record(0x1800, pdu[90:], 30)
        )
        np.testing.assert_array_equal(
            frame_receipts(io.BytesIO(capture)), [[123456, 30]]
        )

    def test_missing_slots_and_growing_delay_are_preserved(self):
        slots = np.delete(np.arange(600), 250)
        device = slots * 176_500_000
        delay_us = np.maximum(0, slots - 200) * 4000
        host = 123456 + device // 1000 + delay_us
        trace, details = receipt_trace(np.column_stack((device, host)))
        self.assertEqual(details["missing_slots"], 1)
        self.assertTrue(np.isnan(trace[250]))
        self.assertAlmostEqual(trace[-1], 1.596)

    def test_replay_preserves_order_when_more_than_one_packet_is_available(self):
        stamps = np.arange(4) * (18 * NS // 100)
        valid, seen = apply_schedule(stamps, np.array([0.38, np.nan, 0, 0.02]), 0)
        np.testing.assert_array_equal(valid, [True, False, True, True])
        np.testing.assert_allclose(seen, [0.38, 0.38, 0.56])

    def test_no_output_reduces_coverage_without_creating_a_score(self):
        from benchmark_circumference_timing import METRICS

        none = dict.fromkeys(METRICS)
        delivered = dict(
            none,
            eligible=4,
            scored_breaths=4,
            matched_peaks=3,
            median_r=0.95,
            output_ticks=20,
            old_output_ticks=2,
        )
        missing = dict(
            none,
            eligible=4,
            scored_breaths=0,
            matched_peaks=0,
            output_ticks=0,
            old_output_ticks=0,
        )
        result = summarize_coverage(
            {"aeration": {("forced", "short lead"): [[delivered], [missing]]}}
        )["aeration"]["forced short lead"]
        self.assertEqual(result["people"], 1)
        self.assertEqual(result["breaths_with_output_pct"], 50)
        self.assertEqual(result["breaths_with_peaks_pct"], 37.5)
        self.assertEqual(result["old_output_pct"], 10)
        self.assertEqual(result["median_r"], 0.95)
