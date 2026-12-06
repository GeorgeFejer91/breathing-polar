import csv
import io
import math
import unittest

from stream_combiner_gauges import (
    PIVOT_LOAD_LABELS,
    PIVOT_LOAD_TYPE,
    SLIDE_LABELS,
    SLIDE_TYPE,
    TENSION_LABELS,
    TENSION_TYPE,
    capture,
    poll_frame,
    stream_format,
)


class Port:
    def __init__(self, packets):
        self.time = 100.0
        self.packets = iter(packets)
        self.writes = []

    def clock(self):
        return self.time

    def wait(self, duration):
        self.time += duration

    def write(self, data):
        self.writes.append(data)
        self.wait(0.001)
        return len(data)

    def read_until(self, *, size):
        after, packet = next(self.packets)
        self.wait(after)
        return packet


class GaugeBridgeTests(unittest.TestCase):
    def test_two_force_mode_keeps_the_input_and_drum_channels_distinct(self):
        port = Port([(0.001, b"5,19,18.95\n")])
        sample = poll_frame(port, 5, port.clock, 0.01, len(TENSION_LABELS))
        self.assertEqual(sample.values, (19.0, 18.95))
        self.assertEqual(TENSION_LABELS, ("input_force_n", "drum_force_n"))
        self.assertEqual(
            stream_format(TENSION_LABELS),
            ("polar_bench_tension", TENSION_TYPE, ("N", "N")),
        )

    def test_only_the_matching_request_supplies_measurements(self):
        port = Port([(0.001, b"4,8,8,8\n"), (0.001, b"5,-3.0,NA,2.1\r\n")])
        sample = poll_frame(port, 5, port.clock, 0.01)
        self.assertEqual(port.writes, [b"READ,5\n"])
        self.assertEqual(sample.status, "partial")
        self.assertEqual(sample.ignored, 1)
        self.assertEqual(sample.values[0], -3)
        self.assertTrue(math.isnan(sample.values[1]))
        self.assertEqual(sample.values[2], 2.1)
        self.assertAlmostEqual(sample.timestamp, 100.0015)
        self.assertAlmostEqual(sample.half_roundtrip, 0.0015)

    def test_a_late_or_broken_reply_creates_no_sample(self):
        for data, after, status in (
            (b"5,0,1,2\n", 0.020, "late"),
            (b"5,0,1,2", 0.003, "incomplete"),
            (b"5,NA,NA,NA\n", 0.003, "missing_gauges"),
            (b"", 0.003, "timeout"),
        ):
            port = Port([(after, data)])
            sample = poll_frame(port, 5, port.clock, 0.01)
            self.assertEqual(sample.status, status)
            self.assertIsNone(sample.values)
            self.assertIsNone(sample.timestamp)

    def test_malformed_numeric_and_stale_frames_never_fill_a_gap(self):
        for packet, expected in (
            (b"5,0,inf,2\n", "malformed"),
            (b"4,9,9,9\n", "wrong_id"),
        ):
            port = Port([(0.001, packet), (0.001, b"")])
            sample = poll_frame(port, 5, port.clock, 0.01)
            self.assertEqual(sample.ignored, 1)
            self.assertEqual(sample.status, expected)
            self.assertIsNone(sample.timestamp)

    def test_csv_and_outlet_keep_a_gap_and_a_missing_channel(self):
        port = Port(
            [(0.002, b"50,1,3,2\n"), (0.010, b"51,1,3,2\n"), (0.002, b"52,1,3,NA\n")]
        )
        pushed = []
        log = io.StringIO()
        capture(
            port,
            lambda values, stamp: pushed.append((values, stamp)),
            log,
            clock=port.clock,
            sleep=port.wait,
            hz=100,
            budget_s=0.01,
            duration_s=0.028,
            first_id=50,
        )
        log.seek(0)
        rows = list(csv.DictReader(log))
        self.assertEqual([r["status"] for r in rows], ["accepted", "late", "partial"])
        self.assertEqual([r["sequence"] for r in rows], ["50", "51", "52"])
        self.assertEqual(
            [float(r["sample_lsl_s"]) for r in rows if r["sample_lsl_s"]],
            [t for _, t in pushed],
        )
        self.assertGreater(pushed[1][1] - pushed[0][1], 0.02)
        self.assertTrue(math.isnan(pushed[-1][0][2]))
        self.assertEqual(rows[-1]["carriage_mm"], "")

    def test_raw_tape_mode_rejects_short_frames_and_keeps_partial_samples(self):
        labels = (
            "input_a_mm",
            "input_b_mm",
            "carriage_mm",
            "raw_chest_mm",
            "raw_waist_mm",
        )
        port = Port(
            [
                (0.001, b"50,1,3,2\n"),
                (0.001, b"50,1,3,2,-8,NA\n"),
                (0.001, b"51,1,3,2\n"),
                (0.001, b""),
            ]
        )
        pushed = []
        log = io.StringIO()
        capture(
            port,
            lambda values, stamp: pushed.append(values),
            log,
            clock=port.clock,
            sleep=port.wait,
            hz=100,
            budget_s=0.01,
            duration_s=0.018,
            first_id=50,
            labels=labels,
        )
        rows = list(csv.DictReader(io.StringIO(log.getvalue())))
        self.assertEqual(tuple(rows[0])[-5:], labels)
        self.assertEqual([r["status"] for r in rows], ["partial", "malformed"])
        self.assertEqual(rows[1]["raw_chest_mm"], "")
        self.assertEqual(len(pushed), 1)
        self.assertEqual(pushed[0][:4], (1, 3, 2, -8))
        self.assertTrue(math.isnan(pushed[0][4]))

    def test_pivot_load_uses_distinct_units_and_preserves_a_missing_force(self):
        _, stream_type, units = stream_format(PIVOT_LOAD_LABELS)
        self.assertEqual(stream_type, PIVOT_LOAD_TYPE)
        self.assertEqual(units, ("deg", "N"))
        port = Port([(0.001, b"50,0.12,-0.0005\n"), (0.001, b"51,0.14,NA\n")])
        pushed = []
        log = io.StringIO()
        capture(
            port,
            lambda values, stamp: pushed.append(values),
            log,
            clock=port.clock,
            sleep=port.wait,
            hz=100,
            budget_s=0.01,
            duration_s=0.018,
            first_id=50,
            labels=PIVOT_LOAD_LABELS,
        )
        log.seek(0)
        rows = list(csv.DictReader(log))
        self.assertEqual([row["status"] for row in rows], ["accepted", "partial"])
        self.assertEqual(pushed[0], (0.12, -0.0005))
        self.assertTrue(math.isnan(pushed[1][1]))

    def test_slide_encoder_keeps_signed_position_and_marks_missing_reads(self):
        _, stream_type, units = stream_format(SLIDE_LABELS)
        self.assertEqual(stream_type, SLIDE_TYPE)
        self.assertEqual(units, ("mm",))
        port = Port([(0.001, b"50,-0.83\n"), (0.001, b"51,NA\n")])
        pushed = []
        log = io.StringIO()
        capture(
            port,
            lambda values, stamp: pushed.append(values),
            log,
            clock=port.clock,
            sleep=port.wait,
            hz=100,
            budget_s=0.01,
            duration_s=0.018,
            first_id=50,
            labels=SLIDE_LABELS,
        )
        self.assertEqual(pushed, [(-0.83,)])
        self.assertEqual(
            [row["status"] for row in csv.DictReader(io.StringIO(log.getvalue()))],
            ["accepted", "missing_gauges"],
        )


if __name__ == "__main__":
    unittest.main()
