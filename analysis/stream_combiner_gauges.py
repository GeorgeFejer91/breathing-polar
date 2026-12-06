# /// script
# requires-python = ">=3.11"
# dependencies = ["pylsl==1.18.2", "pyserial==3.5"]
# ///
"""Publish independently sampled bench gauges on a bounded LSL clock."""

import argparse
import csv
import json
import math
import secrets
from collections import Counter
from dataclasses import dataclass
from itertools import count
from pathlib import Path
from time import sleep

TRAVEL_TYPE = "PolarLinkageTravel"
TRAVEL_LABELS = ("input_a_mm", "input_b_mm", "carriage_mm")
TRAVEL_CHANNEL_COUNT = len(TRAVEL_LABELS)
CAPSTAN_LABELS = (*TRAVEL_LABELS, "raw_chest_mm", "raw_waist_mm")
ANGLE_TYPE = "PolarSupportTilt"
ANGLE_LABELS = ("support_projected_deg",)
PIVOT_LOAD_TYPE = "PolarPivotLoad"
PIVOT_LOAD_LABELS = ("carrier_projected_deg", "applied_force_n")
SLIDE_TYPE = "PolarBenchSlide"
SLIDE_LABELS = ("slide_mm",)
CONTACT_TYPE = "PolarSetupContact"
CONTACT_LABELS = ("contact",)
TENSION_TYPE = "PolarBenchTension"
TENSION_LABELS = ("input_force_n", "drum_force_n")
MAX_REPLY_BYTES = 96
AUDIT_LABELS = (
    "sequence",
    "status",
    "request_lsl_s",
    "window_end_lsl_s",
    "sample_lsl_s",
    "half_roundtrip_s",
    "ignored_replies",
)


@dataclass(frozen=True)
class Poll:
    start: float
    stop: float
    status: str
    ignored: int
    values: tuple[float, ...] | None = None

    @property
    def timestamp(self):
        return (self.start + self.stop) / 2 if self.values is not None else None

    @property
    def half_roundtrip(self):
        return (self.stop - self.start) / 2 if self.values is not None else None

    def row(self, sequence, channel_count):
        values = self.values if self.values is not None else (math.nan,) * channel_count
        return (
            sequence,
            self.status,
            self.start,
            self.stop,
            self.timestamp,
            self.half_roundtrip,
            self.ignored,
            *(v if math.isfinite(v) else "" for v in values),
        )


def parse_reply(line, channel_count=TRAVEL_CHANNEL_COUNT):
    sequence, *fields = line.decode("ascii").rstrip("\r\n").split(",")
    if not sequence.isdecimal() or len(fields) != channel_count:
        raise ValueError(
            f"Expected a request ID and {channel_count} calibrated gauge values"
        )
    values = []
    for field in fields:
        if field == "NA":
            values.append(math.nan)
        else:
            value = float(field)
            if not math.isfinite(value):
                raise ValueError("Use NA for a missing gauge value")
            values.append(value)
    return int(sequence), tuple(values)


def poll_frame(port, sequence, clock, budget_s, channel_count=TRAVEL_CHANNEL_COUNT):
    command = f"READ,{sequence}\n".encode("ascii")
    start = clock()
    if port.write(command) != len(command):
        raise OSError("Gauge request was only partially written")
    deadline = start + budget_s
    ignored = 0
    status = "timeout"
    while (remaining := deadline - clock()) > 0:
        port.timeout = remaining
        packet = port.read_until(size=MAX_REPLY_BYTES)
        stop = clock()
        if not packet:
            return Poll(start, stop, status, ignored)
        if stop > deadline:
            return Poll(start, stop, "late", ignored)
        if not packet.endswith(b"\n"):
            return Poll(start, stop, "incomplete", ignored)
        try:
            reply_to, values = parse_reply(packet, channel_count)
        except ValueError:
            ignored += 1
            status = "malformed"
            continue
        if reply_to != sequence:
            ignored += 1
            status = "wrong_id"
            continue
        available = sum(math.isfinite(v) for v in values)
        if available == 0:
            return Poll(start, stop, "missing_gauges", ignored)
        status = "accepted" if available == channel_count else "partial"
        return Poll(start, stop, status, ignored, values)
    return Poll(start, clock(), status, ignored)


def capture(
    port,
    push,
    output,
    *,
    clock,
    sleep,
    hz,
    budget_s,
    duration_s,
    first_id,
    labels=TRAVEL_LABELS,
):
    audit = csv.writer(output)
    audit.writerow((*AUDIT_LABELS, *labels))
    channel_count = len(labels)
    tallies = Counter()
    max_published_roundtrip = 0.0
    start = clock()
    try:
        for sequence in count(first_id):
            if duration_s is not None and clock() - start >= duration_s:
                break
            sample = poll_frame(port, sequence, clock, budget_s, channel_count)
            audit.writerow(sample.row(sequence, channel_count))
            output.flush()
            if sample.values is not None:
                push(sample.values, sample.timestamp)
                max_published_roundtrip = max(
                    max_published_roundtrip, sample.stop - sample.start
                )
            tallies[sample.status] += 1
            next_poll = sample.start + 1 / hz
            if duration_s is not None:
                next_poll = min(next_poll, start + duration_s)
            if (wait := next_poll - clock()) > 0:
                sleep(wait)
    except KeyboardInterrupt:
        pass
    elapsed = clock() - start
    published = tallies["accepted"] + tallies["partial"]
    return {
        "requests": sum(tallies.values()),
        "published": published,
        "rate_hz": published / elapsed if elapsed > 0 else 0,
        "max_published_roundtrip_ms": max_published_roundtrip * 1000
        if published
        else None,
        "outcomes": dict(tallies),
    }


def stream_format(labels):
    if labels == ANGLE_LABELS:
        return "polar_support_tilt", ANGLE_TYPE, ("deg",)
    if labels == PIVOT_LOAD_LABELS:
        return "polar_pivot_load", PIVOT_LOAD_TYPE, ("deg", "N")
    if labels == SLIDE_LABELS:
        return "polar_bench_slide", SLIDE_TYPE, ("mm",)
    if labels == CONTACT_LABELS:
        return "polar_setup_contact", CONTACT_TYPE, ("1",)
    if labels == TENSION_LABELS:
        return "polar_bench_tension", TENSION_TYPE, ("N", "N")
    return "polar_linkage_gauges", TRAVEL_TYPE, ("mm",) * len(labels)


def lsl_outlet(pylsl, source_id, budget_ms, labels=TRAVEL_LABELS):
    name, kind, units = stream_format(labels)
    stream = pylsl.StreamInfo(
        name,
        kind,
        len(labels),
        0,
        pylsl.cf_double64,
        source_id,
    )
    description = stream.desc()
    description.append_child_value("timestamp_method", "host_request_reply_midpoint")
    description.append_child_value("max_roundtrip_ms", str(budget_ms))
    channels = description.append_child("channels")
    for label, unit in zip(labels, units, strict=True):
        channel = channels.append_child("channel")
        channel.append_child_value("label", label)
        channel.append_child_value("unit", unit)
    return pylsl.StreamOutlet(stream)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("port", help="Gauge reader serial port such as COM5")
    cli.add_argument("audit_csv", type=Path)
    cli.add_argument("--source-id", required=True)
    cli.add_argument("--baud", type=int, default=115200)
    cli.add_argument("--hz", type=float, default=100)
    cli.add_argument("--max-roundtrip-ms", type=float, default=10)
    gauge_mode = cli.add_mutually_exclusive_group()
    gauge_mode.add_argument(
        "--slide-encoder",
        action="store_true",
        help="Read the bench slide position in mm",
    )
    gauge_mode.add_argument(
        "--raw-tapes", action="store_true", help="Read two additional raw tape gauges"
    )
    gauge_mode.add_argument(
        "--support-angle",
        action="store_true",
        help="Read one projected support angle in degrees",
    )
    gauge_mode.add_argument(
        "--pivot-load",
        action="store_true",
        help="Read weighted-carrier angle and signed applied force",
    )
    gauge_mode.add_argument(
        "--setup-contact", action="store_true", help="Read one binary timing switch"
    )
    gauge_mode.add_argument(
        "--tension-forces",
        action="store_true",
        help="Read the input and drum cord tensions in newtons",
    )
    cli.add_argument("--duration-s", type=float)
    args = cli.parse_args()
    numbers = (
        (args.hz, args.max_roundtrip_ms)
        if args.duration_s is None
        else (
            args.hz,
            args.max_roundtrip_ms,
            args.duration_s,
        )
    )
    if (
        args.baud <= 0
        or not args.source_id.strip()
        or not all(math.isfinite(n) and n > 0 for n in numbers)
    ):
        cli.error("Provide a source ID and positive, finite acquisition settings")

    import pylsl
    import serial

    budget = args.max_roundtrip_ms / 1000
    labels = CAPSTAN_LABELS if args.raw_tapes else TRAVEL_LABELS
    if args.support_angle:
        labels = ANGLE_LABELS
    if args.pivot_load:
        labels = PIVOT_LOAD_LABELS
    if args.slide_encoder:
        labels = SLIDE_LABELS
    if args.setup_contact:
        labels = CONTACT_LABELS
    if args.tension_forces:
        labels = TENSION_LABELS
    _, stream_type, _ = stream_format(labels)
    outlet = lsl_outlet(pylsl, args.source_id, args.max_roundtrip_ms, labels)
    with (
        args.audit_csv.open("x", newline="", encoding="utf-8") as output,
        serial.serial_for_url(
            args.port, baudrate=args.baud, timeout=budget, write_timeout=budget
        ) as port,
    ):
        print(
            f"Waiting for an LSL recorder to subscribe to {stream_type} ({args.source_id}).",
            flush=True,
        )
        try:
            while not outlet.wait_for_consumers(0.5):
                pass
        except KeyboardInterrupt:
            cli.exit(1, "Stopped before the recorder subscribed.\n")
        print("Recording gauge requests. Press Ctrl+C to stop.", flush=True)
        result = capture(
            port,
            outlet.push_sample,
            output,
            clock=pylsl.local_clock,
            sleep=sleep,
            hz=args.hz,
            budget_s=budget,
            duration_s=args.duration_s,
            first_id=100_000_000 + secrets.randbelow(900_000_000),
            labels=labels,
        )
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["published"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
