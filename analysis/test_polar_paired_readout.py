import unittest

import numpy as np
from polar_packet_readout import Packet
from polar_paired_readout import PairedClock, PairedPacketReadout
from polar_paired_rotor import PairedRotorCalibration
from polar_voluntary_tracker import ThreeLevelCalibration
from test_polar_packet_readout import gravity

ROTOR_NS = 736_800_000_000_000_000
SUPPORT_NS = 600_000_000_000_000_000
START_S = 100.0
RATE = 200
RATIO = 1 / 1.000375
PHASE = 0.0025


def paired_readout():
    rotor = ThreeLevelCalibration.fit(gravity(0), gravity(0.5), gravity(1))
    calibration = PairedRotorCalibration(rotor, np.eye(3))
    clock = PairedClock(ROTOR_NS, SUPPORT_NS, PHASE, RATIO, START_S)
    return PairedPacketReadout(calibration, clock, RATE, RATE)


def packet(index, *, support=False, delivery_s=None, tilt_rate=0.11, level=1.8):
    duration = 36 / RATE
    ratio = RATIO if support else 1.0
    ref = SUPPORT_NS if support else ROTOR_NS
    end = (index + 1) * duration - 1 / RATE
    native = end - np.arange(35, -1, -1) / RATE
    phase = PHASE if support else 0
    offset = 0 if support else (level - 0.5) * 0.2
    measured = (native * ratio + phase) * tilt_rate + offset
    xyz = 1000 * np.column_stack(
        (np.sin(measured), np.zeros_like(measured), np.cos(measured))
    )
    delay = (0.06 if support else 0.04) if delivery_s is None else delivery_s
    receipt = START_S + end * ratio + phase + delay
    return Packet(ref + round(end * 1e9), receipt, xyz)


class PairedPacketReadoutTest(unittest.TestCase):
    def test_support_prediction_uses_arrived_samples_and_can_preserve_a_rotor_step(
        self,
    ):
        state = paired_readout()
        for i in range(8):
            end = 0.10 * (i + 1) - 0.005
            previous = np.arange(19, -1, -1) / RATE
            for support in (False, True):
                phase, scale, epoch = (
                    (PHASE, RATIO, SUPPORT_NS) if support else (0, 1, ROTOR_NS)
                )
                capture = phase + scale * (end - previous)
                level_angle = 0 if support else 0.2 * ((-0.7 if i == 7 else 1.8) - 0.5)
                angle = 0.43 * capture + level_angle
                xyz = 1000 * np.column_stack(
                    (np.sin(angle), np.zeros_like(angle), np.cos(angle))
                )
                seen = START_S + capture[-1] + (0.070 if support else 0.030)
                state.observe(
                    Packet(epoch + round(end * 1e9), seen, xyz), support=support
                )
                if not support:
                    rotor_seen = seen
        arrived = state.support_predictions(rotor_seen, max_lag_s=0.1)
        self.assertAlmostEqual(state.step(rotor_seen).level, 1.8, places=5)
        self.assertIsNotNone(arrived)
        self.assertAlmostEqual(arrived.linear.level, -0.7, places=3)
        self.assertGreater(abs(arrived.held.level + 0.7), 0.1)
        self.assertLess(arrived.linear_error, 0.01)
        self.assertLessEqual(arrived.linear.receipt_time_s, rotor_seen)
        self.assertIsNone(state.support_predictions(rotor_seen, max_lag_s=0.05))
        self.assertIsNone(state.support_predictions(rotor_seen + 0.9, max_lag_s=0.1))

    def test_shared_window_can_trade_smoothing_for_a_faster_measured_change(self):
        baseline = paired_readout()
        fast = PairedPacketReadout(
            baseline.calibration, baseline.clock, RATE, RATE, window_s=0.005
        )
        slow = PairedPacketReadout(
            baseline.calibration, baseline.clock, RATE, RATE, window_s=0.120
        )
        for index in range(5):
            rotor = packet(index, level=1.8)
            support = packet(index, support=True)
            if index == 3:
                # Only the last four samples have reached the new low position.
                rotor.xyz_mg[-4:] = packet(index, level=-0.7).xyz_mg[-4:]
            for state in (fast, slow):
                state.observe(rotor, support=False)
                state.observe(support, support=True)
            if index == 3:
                self.assertAlmostEqual(
                    fast.step(support.received_s).level, -0.7, places=5
                )
                self.assertGreater(slow.step(support.received_s).level, 1.0)
            if index == 4:
                for state in (fast, slow):
                    self.assertAlmostEqual(
                        state.step(support.received_s).level, 1.8, places=5
                    )

    def test_sustains_each_over_range_level_while_the_support_keeps_moving(self):
        state = paired_readout()
        for index in range(50):
            expected = 1.8 if index < 25 else -0.7
            rotor = packet(index, level=expected)
            support = packet(index, support=True)
            state.observe(rotor, support=False)
            state.observe(support, support=True)
            tick = max(rotor.received_s, support.received_s)
            if index >= 2:
                reading = state.step(tick)
                self.assertIsNotNone(reading)
                self.assertAlmostEqual(reading.level, expected, places=5)
                self.assertLessEqual(reading.sample_time_s, reading.receipt_time_s)
                self.assertLessEqual(reading.receipt_time_s, tick)

    def test_buffered_but_unreceived_samples_cannot_advance_feedback(self):
        state = paired_readout()
        for index in range(4):
            rotor = packet(index, level=1.8 if index < 3 else -0.7)
            support = packet(index, support=True)
            state.observe(rotor, support=False)
            state.observe(support, support=True)
        old = state.step((rotor.received_s + support.received_s) / 2)
        new = state.step(support.received_s)
        self.assertAlmostEqual(old.level, 1.8, places=5)
        self.assertAlmostEqual(new.level, -0.7, places=5)

    def test_same_tick_rotor_comparisons_separate_timing_from_support_correction(self):
        state = paired_readout()
        for index in range(4):
            rotor = packet(index, level=1.8 if index < 3 else -0.7, tilt_rate=0)
            support = packet(index, support=True, tilt_rate=0)
            state.observe(rotor, support=False)
            state.observe(support, support=True)
        between = (rotor.received_s + support.received_s) / 2
        paired, (at_shared, latest) = state.with_rotor_comparisons(between)
        self.assertAlmostEqual(paired.level, 1.8, places=5)
        self.assertAlmostEqual(at_shared, 1.8, places=5)
        self.assertAlmostEqual(latest, -0.7, places=5)
        _, (_, before_receipt) = state.with_rotor_comparisons(rotor.received_s - 0.001)
        self.assertAlmostEqual(before_receipt, 1.8, places=5)

    def test_an_initial_delivery_backlog_is_already_too_old(self):
        state = paired_readout()
        for index in range(4):
            state.observe(packet(index, delivery_s=0.9), support=False)
            support = packet(index, support=True, delivery_s=0.9)
            state.observe(support, support=True)
        self.assertIsNone(state.step(support.received_s))

    def test_missing_support_expires_and_a_clock_reset_requires_new_setup(self):
        state = paired_readout()
        for index in range(13):
            rotor = packet(index)
            state.observe(rotor, support=False)
            if index < 3 or index >= 11:
                support = packet(index, support=True)
                state.observe(support, support=True)
            if index == 10:
                self.assertIsNone(state.step(rotor.received_s))

        self.assertAlmostEqual(state.step(support.received_s).level, 1.8, places=5)
        reset = Packet(SUPPORT_NS, support.received_s + 0.01, support.xyz_mg)
        state.observe(reset, support=True)
        self.assertIsNone(state.step(reset.received_s))
        for index in range(13, 16):
            state.observe(packet(index), support=False)
            support = packet(index, support=True)
            state.observe(support, support=True)
        self.assertIsNone(state.step(support.received_s))
