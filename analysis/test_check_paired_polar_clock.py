import base64
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from benchmark_polar_timing_marker import CONTACTS, frames, insert_pulses
from check_paired_polar_clock import inspect_xdf, packet_end_phase
from check_polar_timing_marker import CONTACT_LABELS, CONTACT_TYPE, NS
from polar_acc_capture import RAW_ACC_LABELS, RAW_ACC_TYPE
from test_export_wearer_control import xdf_stream
from test_polar_packet_readout import PATH, encode

RATE = 200
TIMES = CONTACTS + np.array([1.0, 21.0, 41.0])[:, None]
ROTOR = {"raw_osc_source_id": "rotor", "axis_stream": PATH, "sample_rate_hz": RATE}
SUPPORT = {**ROTOR, "raw_osc_source_id": "support"}


def write_recording(path, *, support_clock_step_ns=0, duplicate=False):
    baseline = np.tile([0, 0, 1000], (36 * 256, 1))
    clock = np.arange(0, 46, 0.002)
    contact = np.any(
        (clock[:, None] >= TIMES.ravel()) & (clock[:, None] < TIMES.ravel() + 0.026),
        axis=1,
    )
    chunks = [b"XDF:"]
    for index, setup in enumerate((ROTOR, SUPPORT), 1):
        support = setup is SUPPORT
        direction = np.array([0, 1, 0] if support else [1, 0, 0])
        times = (
            np.r_[TIMES.ravel(), TIMES[2] + 1.15]
            if duplicate and not support
            else TIMES.ravel()
        )
        packets = frames(insert_pulses(baseline, RATE, times, direction, 400), RATE)
        rows = []
        for i, packet in enumerate(packets, 1):
            elapsed = packet.sensor_ns - NS
            stamp = (600_000_000 + 35 * index) * NS + elapsed
            if support:
                stamp += elapsed * 375 // 1_000_000
                if elapsed >= 40 * NS:
                    stamp += support_clock_step_ns
            rows.append(
                [str(i), base64.b64encode(encode(stamp, packet.xyz_mg)).decode()]
            )
        chunks.append(
            xdf_stream(
                index,
                RAW_ACC_TYPE,
                setup["raw_osc_source_id"],
                RAW_ACC_LABELS,
                [p.received_s + 0.045 * index for p in packets],
                rows,
                strings=True,
            )
        )
    chunks.append(
        xdf_stream(
            3,
            CONTACT_TYPE,
            "switch",
            CONTACT_LABELS,
            clock,
            contact[:, None].astype(float),
        )
    )
    path.write_bytes(b"".join(chunks))


class PairedPolarClockTest(unittest.TestCase):
    def test_packet_boundaries_can_be_staggered_even_after_the_clocks_are_aligned(self):
        rotor_epoch, support_epoch = 600_000_000 * NS, 610_000_000 * NS
        rotor_time = np.arange(20) * 0.18
        rotor_stamps = rotor_epoch + np.rint(rotor_time * NS).astype(np.int64)
        support_stamps = support_epoch + np.rint(
            (rotor_time + 0.045) * 1.000375 * NS
        ).astype(np.int64)
        result = packet_end_phase(
            rotor_stamps,
            support_stamps,
            {
                "rotor_reference_ns": rotor_epoch,
                "support_reference_ns": support_epoch,
                "rotor_offset_s": 0.0,
                "rotor_seconds_per_support_second": 1 / 1.000375,
            },
        )
        self.assertEqual(result["overlapping_rotor_packets"], 19)
        self.assertAlmostEqual(result["median_nearest_support_end_s"], 0.045)
        self.assertAlmostEqual(result["p95_nearest_support_end_s"], 0.045)
        self.assertAlmostEqual(result["first_quarter_median_nearest_end_s"], 0.045)
        self.assertAlmostEqual(result["last_quarter_median_nearest_end_s"], 0.045)

    def test_only_calibration_trains_set_the_mapping(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "paired.xdf"
            write_recording(path)
            aligned = inspect_xdf(
                path, ROTOR, SUPPORT, tolerance_s=0.005, max_skew_s=0.010
            )
            write_recording(path, support_clock_step_ns=30_000_000)
            shifted = inspect_xdf(
                path, ROTOR, SUPPORT, tolerance_s=0.005, max_skew_s=0.010
            )
        self.assertTrue(aligned["qualified"])
        self.assertFalse(shifted["qualified"])
        self.assertLess(aligned["packet_end_phase"]["p95_nearest_support_end_s"], 0.001)
        self.assertNotIn("packet_end_phase", shifted)
        self.assertEqual(aligned["mapping"], shifted["mapping"])
        self.assertLessEqual(aligned["rotor_reference_recorder_lower_s"], TIMES[0, 0])
        self.assertGreater(
            aligned["raw_acc"]["rotor"]["last_device_endpoint_ns"],
            aligned["mapping"]["rotor_reference_ns"],
        )
        self.assertAlmostEqual(
            aligned["mapping"]["rotor_seconds_per_support_second"],
            1 / 1.000375,
            places=6,
        )
        self.assertLess(aligned["validation_max_abs_residual_s"], 0.001)
        self.assertAlmostEqual(
            shifted["validation_max_abs_residual_s"], 0.030, places=3
        )

    def test_duplicate_validation_train_prevents_a_clock_result(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "duplicate.xdf"
            write_recording(path, duplicate=True)
            report = inspect_xdf(
                path, ROTOR, SUPPORT, tolerance_s=0.005, max_skew_s=0.010
            )
        self.assertFalse(report["qualified"])
        self.assertEqual(report["matching_trains"]["rotor"], [1, 1, 2])
        self.assertEqual(report["matching_trains"]["support"], [1, 1, 1])
        self.assertNotIn("mapping", report)
