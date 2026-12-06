import socket
import struct
import time
import unittest
from queue import Queue

import numpy as np
from polar_packet_readout import (
    LIMIT,
    LOWER_SITE_MODE,
    MAX_AGE_S,
    Packet,
    PacketReadout,
    PolarOscInlet,
    decode_packet,
    packet_readouts,
)
from polar_voluntary_tracker import ThreeLevelCalibration

DEVICE_START_NS = 736_800_000_000_000_000
PATH = "/Polar_test_rawACC"


def field(value):
    return value + bytes(4 - len(value) % 4)


def encode(sensor_ns, rows, path=PATH):
    values = np.asarray(rows, dtype=">f4")
    return (
        field(path.encode())
        + field(b",h" + b"f" * values.size)
        + struct.pack(">q", sensor_ns)
        + values.tobytes()
    )


def gravity(level, n=36):
    angle = (level - 0.5) * 0.2
    return np.tile([1000 * np.sin(angle), 0.0, 1000 * np.cos(angle)], (n, 1))


def packet(sensor_s, receipt_s, level, n=36):
    return Packet(DEVICE_START_NS + round(sensor_s * 1e9), receipt_s, gravity(level, n))


def readout(lead=True, rate=100, **options):
    model = ThreeLevelCalibration.fit(gravity(0), gravity(0.5), gravity(1))
    return PacketReadout(model, rate, lead=lead, **options)


class PacketReadoutTest(unittest.TestCase):
    def test_lower_site_branches_match_the_batch_benchmark(self):
        from benchmark_chest_array import BOUNDED_LEAD, timing_adjustments
        from polar_signal_processing import ema

        model = ThreeLevelCalibration.fit(gravity(0), gravity(0.5), gravity(1))
        readouts = packet_readouts({"60": model, "120": model}, 200, LOWER_SITE_MODE)
        endpoints = np.arange(60) * 0.18
        native = (np.arange(36) - 35) / 200 + endpoints[:, None]
        angle = 0.12 * np.sin(2 * np.pi * 0.21 * native)
        xyz = 1000 * np.stack((np.sin(angle), 0 * angle, np.cos(angle)), axis=-1)
        time = np.arange(2, 100) / 10
        position = 0
        outputs = []
        for tick in time:
            while position < len(endpoints) and endpoints[position] <= tick:
                packet_ = Packet(
                    DEVICE_START_NS + round(endpoints[position] * 1e9),
                    endpoints[position],
                    xyz[position],
                )
                for reader in readouts:
                    reader.observe_packet(packet_)
                position += 1
            outputs.append([reader.step(tick) for reader in readouts])
        expected = []
        for count in (12, 24):
            means = xyz[1:, -count:].mean(axis=1)
            release = endpoints[1:]
            direct = model.levels(
                ema(means[np.searchsorted(release, time, side="right") - 1], 0.12)
            )
            lead = dict(
                timing_adjustments(time, release, model.levels(means)[:, None])
            )[BOUNDED_LEAD][:, 0]
            expected.extend((direct, direct + lead))
        np.testing.assert_allclose(outputs, np.array(expected).T, rtol=0, atol=1e-12)
        for reader in readouts:
            self.assertIsNone(reader.step(12))

    def test_terminal_average_stays_fixed_and_requires_the_new_packets_full_tail(self):
        mean = readout(False, rate=200, terminal_average_s=0.06)
        mean.observe_packet(packet(0, 100, 0.5))
        mean.observe_packet(packet(0.18, 100.18, 1.4))
        self.assertAlmostEqual(mean.step(100.18), 1.4)
        self.assertAlmostEqual(mean.step(100.21), 1.4)
        mean.observe_packet(packet(0.235, 100.235, 1.2, n=11))
        self.assertIsNone(mean.step(100.235))
        mean.observe_packet(packet(0.295, 100.295, -0.5, n=12))
        self.assertAlmostEqual(mean.step(100.295), -0.5)

    def test_short_branch_tracks_recent_rise_then_retains_an_over_range_hold(self):
        direct, lead = (readout(mode, rate=200, short=True) for mode in (False, True))
        ramp = np.vstack(
            (gravity(0.6, 18), gravity(0.8, 6), gravity(1.0, 6), gravity(1.2, 6))
        )
        for observer in (direct, lead):
            observer.observe_packet(packet(0, 100, 0.5))
            observer.observe_packet(Packet(DEVICE_START_NS + 180_000_000, 100.18, ramp))
        self.assertAlmostEqual(direct.step(100.18), 1.2)
        self.assertAlmostEqual(lead.step(100.18), 1.3)
        self.assertAlmostEqual(lead.step(100.23), 1.2 + LIMIT)

        for observer in (direct, lead):
            observer.observe_packet(packet(0.36, 100.36, 1.4))
            self.assertAlmostEqual(observer.step(100.7), 1.4)
            self.assertIsNone(observer.step(101.15))
            observer.observe_packet(packet(1.8, 101.8, -0.5))
            self.assertIsNone(observer.step(101.8))
            observer.observe_packet(packet(1.98, 101.98, -0.5))
            self.assertAlmostEqual(observer.step(101.98), -0.5)

    def test_exact_framing_and_malformed_datagrams(self):
        # Reference byte layout from the publisher's OSC big-endian scalar writer.
        native = bytes.fromhex(
            "2f410000 2c68666666000000 000000000000002a 3f800000 c0000000 447a0000"
        )
        parsed = decode_packet(native, b"/A\0\0", 11.5)
        self.assertEqual((parsed.sensor_ns, parsed.received_s), (42, 11.5))
        np.testing.assert_array_equal(parsed.xyz_mg, [[1.0, -2.0, 1000.0]])
        for invalid in (
            native[:-1],
            native[1:],
            native + native,
            native.replace(b"fff", b"iff"),
            native.replace(b"/A\0\0", b"/AB\0"),
            native.replace(b"fff\0\0\0", b"fff\0X\0"),
            encode(0, gravity(1), "/A"),
            encode(4, [[np.nan, 0.0, 1.0]], "/A"),
        ):
            self.assertIsNone(decode_packet(invalid, b"/A\0\0", 11.5))

    def test_udp_keeps_each_notification_and_ignores_wrong_address_or_fragments(self):
        inlet = PolarOscInlet(PATH, 200, time.monotonic, port=0)
        self.addCleanup(inlet.close_stream)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
            target = ("127.0.0.1", inlet.port)
            first = encode(91, gravity(0.1, 24))
            second = encode(94, gravity(0.9, 41))
            sent = time.monotonic()
            for data in (
                first[:50],
                first[50:],
                encode(92, gravity(1), "/other"),
                first,
                second,
            ):
                sender.sendto(data, target)
            packets = inlet.pull_packets(timeout=1)
            if len(packets) == 1:
                packets += inlet.pull_packets(timeout=1)
            end = time.monotonic()
            self.assertEqual([p.sensor_ns for p in packets], [91, 94])
            self.assertEqual([p.xyz_mg.shape for p in packets], [(24, 3), (41, 3)])
            for p in packets:
                self.assertLessEqual(sent, p.received_s)
                self.assertLessEqual(p.received_s, end)

    def test_setup_handles_small_pulls_and_reordered_and_wrong_rate_packets(self):
        inlet = PolarOscInlet(PATH, 200, time.monotonic, port=0)
        self.addCleanup(inlet.close_stream)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
            target = ("127.0.0.1", inlet.port)
            # First anchors the PMD clock. Second mismatches the configured rate.
            for delta, rows in [
                (0, 36),
                (0.36, 36),
                (0.54, 36),
                (0.50, 36),
                (0.64, 20),
            ]:
                sender.sendto(
                    encode(DEVICE_START_NS + round(delta * 1e9), gravity(delta, rows)),
                    target,
                )
            samples, times = [], []
            deadline = time.monotonic() + 1
            while len(samples) < 56 and time.monotonic() < deadline:
                batch, stamps = inlet.pull_chunk(timeout=0.1, max_samples=11)
                samples.extend(batch)
                times.extend(stamps)
            self.assertEqual(len(samples), 56)
            np.testing.assert_allclose(
                samples, np.vstack((gravity(0.54, 36), gravity(0.64, 20))), rtol=1e-6
            )
            np.testing.assert_allclose(np.diff(times[:36]), 1 / 200, atol=1e-8)
            np.testing.assert_allclose(np.diff(times[36:]), 1 / 200, atol=1e-8)

    def test_receipt_capture_keeps_original_datagrams_even_if_the_setup_flushes_them(
        self,
    ):
        observed = Queue()
        inlet = PolarOscInlet(
            PATH,
            200,
            time.monotonic,
            port=0,
            capture=lambda packet, datagram: observed.put((packet, datagram)),
        )
        self.addCleanup(inlet.close_stream)
        first = encode(DEVICE_START_NS + 1, gravity(0.1, 34))
        second = encode(DEVICE_START_NS + 180_000_001, gravity(1.4, 36))
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
            target = ("127.0.0.1", inlet.port)
            for datagram in (
                encode(99, gravity(0.5), "/unrelated"),
                first,
                first[:-1],
                second,
            ):
                sender.sendto(datagram, target)
            first_capture = observed.get(timeout=1)
            second_capture = observed.get(timeout=1)
        inlet.flush()
        self.assertEqual(inlet.pull_packets(), [])
        self.assertEqual(first_capture[1], first)
        self.assertEqual(second_capture[1], second)
        self.assertEqual(first_capture[0].sensor_ns, DEVICE_START_NS + 1)
        self.assertEqual(second_capture[0].xyz_mg.shape, (36, 3))

    def test_setup_flush_keeps_packet_cadence_without_reusing_old_samples(self):
        observations = Queue()
        arrivals = iter((100.0, 100.36, 100.72, 102.0, 102.36))
        inlet = PolarOscInlet(
            PATH, 100, lambda: next(arrivals), port=0,
            capture=lambda packet, datagram: observations.put(packet),
        )
        self.addCleanup(inlet.close_stream)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
            target = ("127.0.0.1", inlet.port)

            def send(offset, level):
                sender.sendto(encode(DEVICE_START_NS + round(offset * 1e9), gravity(level)), target)
                observations.get(timeout=1)

            send(0, 0.1)
            send(0.36, 0.2)
            inlet.flush()
            self.assertEqual(inlet.pull_chunk(timeout=0, max_samples=512), ([], []))
            send(0.72, 0.8)
            rows, stamps = inlet.pull_chunk(timeout=0, max_samples=512)
            np.testing.assert_allclose(rows, gravity(0.8), rtol=1e-6)
            np.testing.assert_allclose(stamps, 100.37 + np.arange(36) / 100, atol=1e-10)

            inlet.flush()
            send(2.0, 0.9)
            self.assertEqual(inlet.pull_chunk(timeout=0, max_samples=512), ([], []))
            send(2.36, 1.0)
            rows, _ = inlet.pull_chunk(timeout=0, max_samples=512)
            np.testing.assert_allclose(rows, gravity(1.0), rtol=1e-6)

    def test_pmd_differences_determine_slope_and_local_receipt_determines_availability(
        self,
    ):
        lead, direct = readout(), readout(False)
        for observer in (lead, direct):
            observer.observe_packet(packet(0, 100, -0.5))
            self.assertIsNone(observer.step(100.01))
            # Unequal notification sizes with 1 normalized unit/s on the device.
            for dt, arrival, rows in [
                (0.36, 100.39, 36),
                (0.57, 100.65, 21),
                (0.81, 100.90, 24),
            ]:
                observer.observe_packet(packet(dt, arrival, dt, rows))
            self.assertIsNone(observer.step(100.8999))
        for now, expected in ((100.9, 0.20), (100.93, 0.23), (101.0, 0.25)):
            self.assertAlmostEqual(lead.step(now) - direct.step(now), expected)
        self.assertEqual(lead.sample_time, 100.90)
        self.assertIsNone(lead.step(101.7))

    def test_reversal_hold_headroom_and_direction_on_same_clock(self):
        lead, direct = readout(), readout(False)
        observers = lead, direct
        # Freely chosen upper, middle and lower levels, including both ends beyond setup.
        changes = [
            0.5,
            0.5,
            1.2,
            1.7,
            *[1.7] * 13,
            1.2,
            -0.4,
            *[-0.4] * 13,
            0.65,
            *[0.65] * 13,
        ]
        for i, level in enumerate(changes):
            when = 10 + i * 0.36
            for observer in observers:
                observer.observe_packet(packet(i * 0.36, when, level))
            if i == 0:
                continue
            for delta in (0.0, 0.1, 0.2, 0.3):
                now = when + delta
                corrected, baseline = [observer.step(now) for observer in observers]
                self.assertLessEqual(abs(corrected - baseline), LIMIT + 1e-12)
                if level == changes[i - 1]:
                    self.assertAlmostEqual(corrected, baseline)
                if i > 2 and changes[i - 3 : i + 1] == [level] * 4:
                    self.assertAlmostEqual(corrected, level, places=3)

    def test_missing_reordered_stale_and_wrong_rate_frames(self):
        reader = readout()
        for t in (0, 0.36, 0.72):
            reader.observe_packet(packet(t, 11 + t, t))
        self.assertIsNotNone(reader.step(11.73))
        reader.observe_packet(packet(0.36, 11.74, 10.0))
        reader.observe_packet(packet(0.72, 11.75, 20.0))
        self.assertEqual(reader.received, 11.72)
        reader.observe_packet(packet(1.44, 12.44, -0.4))
        self.assertIsNone(reader.step(12.45))
        reader.observe_packet(packet(1.80, 12.80, -0.4))
        self.assertAlmostEqual(reader.step(12.81), -0.4)
        # The previous host/device deltas establish that this old queued notification
        # is too late, despite having arrived just before the current inference.
        reader.observe_packet(packet(2.16, 14.0, 4))
        self.assertIsNone(reader.step(14.01))
        reader.observe_packet(packet(2.52, 14.36, 4))
        self.assertIsNone(reader.step(14.37))
        reader.observe_packet(packet(3.60, 14.60, 0.5))
        self.assertIsNone(reader.step(14.61))
        reader.observe_packet(packet(3.96, 14.96, 0.5))
        self.assertAlmostEqual(reader.step(14.97), 0.5)
        reader.observe_packet(packet(0, 15, 5))
        self.assertEqual(reader.received, 14.96)
        self.assertIsNone(reader.step(14.96 + MAX_AGE_S + 0.01))
        wrong = readout(rate=200)
        for t in np.arange(10) * 0.36:
            wrong.observe_packet(packet(t, 100 + t, t))
            self.assertIsNone(wrong.step(100 + t))

    def test_averages_final_120ms_in_acquisition_order(self):
        reader = readout(False, rate=200)
        reader.observe_packet(packet(0, 1, 0, 36))
        rows = np.vstack([gravity(0.4, 12), gravity(1.5, 24)])
        reader.observe_packet(Packet(DEVICE_START_NS + 180_000_000, 1.18, rows))
        self.assertAlmostEqual(reader.step(1.18), 1.5)
        # A reversal immediately affects the held level after smoothing.
        reader.observe_packet(packet(0.36, 1.36, -0.5))
        midway = reader.step(1.38)
        expected = (
            np.exp(-0.2 / 0.12) * rows[-1]
            + (1 - np.exp(-0.2 / 0.12)) * gravity(-0.5, 1)[0]
        )
        self.assertAlmostEqual(midway, reader.calibration.level(expected))


if __name__ == "__main__":
    unittest.main()
