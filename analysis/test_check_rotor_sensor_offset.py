import base64
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from benchmark_polar_timing_marker import CONTACTS, frames, insert_pulses
from benchmark_rotor_sensor_offset import modeled_acceleration
from check_rotor_sensor_offset import fit_motion, score_xdf
from polar_acc_capture import RAW_ACC_LABELS, RAW_ACC_TYPE
from stream_combiner_gauges import (
    CONTACT_LABELS,
    CONTACT_TYPE,
    TRAVEL_LABELS,
    TRAVEL_TYPE,
)
from test_export_wearer_control import xdf_stream
from test_polar_packet_readout import PATH, encode


def fixture(path, *, changed_offset=False, gauge_gap=None, missing_packet=False):
    rate = 200
    native = np.arange(36 * 140) / rate

    def movement(time):
        faster = np.clip((time - 12) / 2, 0, 1)
        slow = 0.34 * np.sin(2 * np.pi * 0.48 * time) + 0.18 * np.sin(
            2 * np.pi * 0.83 * time
        )
        fast = 0.35 * np.sin(2 * np.pi * 1.00 * time) + 0.07 * np.sin(
            2 * np.pi * 1.30 * time
        )
        return (slow * (1 - faster) + fast * faster) * np.clip(time - 3, 0, 1)

    angle = movement(native)
    omega = np.gradient(angle, 1 / rate, edge_order=2)
    alpha = np.gradient(omega, 1 / rate, edge_order=2)
    xyz = modeled_acceleration(angle, omega, alpha, (12, -8))
    if changed_offset:
        later = native >= 14
        xyz[later] = modeled_acceleration(
            angle[later], omega[later], alpha[later], (4, 3)
        )
    xyz += np.random.default_rng(42).normal(0, 0.7, xyz.shape)
    xyz += [2, -3, 0]
    contact_times = CONTACTS + 0.8
    xyz = insert_pulses(xyz, rate, contact_times, np.array([0, 0, 1]), 400)
    packets = frames(xyz, rate)
    if missing_packet:
        packets.pop(100)
    rows = [
        [str(i + 1), base64.b64encode(encode(p.sensor_ns, p.xyz_mg)).decode()]
        for i, p in enumerate(packets)
    ]
    clock = np.arange(0, native[-1], 0.002)
    contact = np.any(
        (clock[:, None] >= contact_times) & (clock[:, None] < contact_times + 0.026),
        axis=1,
    )
    gauge = np.arange(0, native[-1], 0.01)
    if gauge_gap is not None:
        start, stop = gauge_gap
        gauge = gauge[(gauge < start) | (gauge >= stop)]
    travel = np.column_stack((gauge * 0, gauge * 0, 15 * movement(gauge)))
    path.write_bytes(
        b"XDF:"
        + xdf_stream(
            1,
            RAW_ACC_TYPE,
            "raw",
            RAW_ACC_LABELS,
            [p.received_s for p in packets],
            rows,
            strings=True,
        )
        + xdf_stream(
            2, CONTACT_TYPE, "contact", CONTACT_LABELS, clock, contact[:, None]
        )
        + xdf_stream(3, TRAVEL_TYPE, "drum", TRAVEL_LABELS, gauge, travel)
    )
    return {
        "raw_osc_source_id": "raw",
        "axis_stream": PATH,
        "sample_rate_hz": rate,
        "calibration_geometry": "rotor_axis",
        "calibration": {
            "center": [1, 0, 0],
            "tangent": [0, 1, 0],
            "low_angle": -0.4,
            "high_angle": 0.4,
        },
    }


class RotorOffsetBenchTest(unittest.TestCase):
    def test_exact_xdf_recovers_position_on_a_disjoint_faster_sweep(self):
        result = self.measure()
        self.assertTrue(result["qualified"])
        np.testing.assert_allclose(result["estimated_offset_mm"], [12, -8], atol=0.7)
        self.assertLess(result["validation_residual_mg"], 2.0)
        self.assertGreater(result["centered_validation_residual_mg"], 8.0)

    def test_change_in_sensor_position_during_validation_fails(self):
        result = self.measure(changed_offset=True)
        self.assertFalse(result["qualified"])
        self.assertGreater(result["validation_offset_difference_mm"], 8.0)

    def test_constant_speed_without_angular_acceleration_cannot_separate_bias(self):
        angle = np.linspace(-1, 1, 200)
        with self.assertRaisesRegex(ValueError, "independent acceleration"):
            fit_motion(angle, np.ones(200), np.zeros(200), np.exp(1j * angle) * 1000)

    def test_scoring_requires_coverage_inside_both_sweeps(self):
        with self.assertRaisesRegex(ValueError, "missing independent drum samples"):
            self.measure(gauge_gap=(16.0, 16.1))
        with self.assertRaisesRegex(ValueError, "missing native Polar samples"):
            self.measure(missing_packet=True)
        self.assertTrue(self.measure(gauge_gap=(12.0, 13.0))["qualified"])

    def measure(self, **fixture_settings):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "offset.xdf"
            setup = fixture(path, **fixture_settings)
            return score_xdf(
                path,
                setup,
                "drum",
                radius_mm=15.0,
                fit_window=(4, 10),
                check_window=(13, 20),
                clock_tolerance_s=0.002,
                max_offset_uncertainty_mm=3.0,
                max_residual_mg=3.0,
            )
