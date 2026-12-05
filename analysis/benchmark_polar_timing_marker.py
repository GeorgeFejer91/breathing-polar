# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5", "scipy==1.17.0"]
# ///

"""Screen a four-contact timing marker on pilot motion and measured BLE arrivals."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_linkage_ble import apply_schedule, captures
from check_polar_timing_marker import (
    INTERVALS_S,
    NS,
    matching_trains,
    pulses,
    timing_anchor,
)
from polar_packet_readout import Packet
from reconstruct_pilot_feedback import PACKET_SAMPLES, ROOT, read_recording

AMPLITUDES = (180, 260, 400)
CONTACTS = np.r_[0, np.cumsum(INTERVALS_S)]
CONTROLS = (CONTACTS[:2], np.array([0.0, 0.25, 0.59, 0.92]))
BASE_LATENCY_S = 0.020
WINDOWS = 12


def frames(xyz, rate, schedule=None, *, offset_s=0, receipts=None):
    rows = xyz.reshape(-1, PACKET_SAMPLES, 3)
    stamps = (np.arange(1, len(rows) + 1) * PACKET_SAMPLES - 1) * (NS // rate)
    if receipts is None:
        valid, receipts = apply_schedule(stamps, schedule, offset_s)
        stamps, rows = stamps[valid], rows[valid]
        receipts += BASE_LATENCY_S
    return [
        Packet(int(t + NS), seen, row)
        for t, seen, row in zip(stamps, receipts, rows, strict=True)
    ]


def insert_pulses(background, rate, times, direction, amplitude):
    time = np.arange(len(background)) / rate
    phase = (time[:, None] - times) / 0.010
    profile = (1 - abs(phase - 1)).clip(0, 1).sum(axis=1)
    return np.rint(background + (amplitude * profile)[:, None] * direction)


def bench_trial(background, rate, index, captures_by_condition, rows):
    rng = np.random.default_rng(index + 36)
    direction = rng.normal(size=3)
    direction /= np.linalg.norm(direction)
    start = 0.80 + 0.007 * index
    offset_s = 9 + 12 * index
    first = start + CONTACTS
    edges = np.column_stack((first - 0.002, first))
    for amplitude in AMPLITUDES:
        changed = insert_pulses(background, rate, first, direction, amplitude)
        for condition, schedules in captures_by_condition.items():
            result = rows.setdefault(
                f"{rate} Hz/{amplitude} mg/{condition}",
                {"trials": 0, "recognized": 0, "qualified_50_ms": 0, "wrong_phase": 0},
            )
            for delay in schedules:
                played = frames(changed, rate, delay, offset_s=offset_s)
                marker = timing_anchor(pulses(played, rate), edges, 0.002)
                result["trials"] += 1
                result["recognized"] += int(marker["matching_trains"] == 1)
                result["qualified_50_ms"] += int(marker["qualified"])
                if marker["matching_trains"] == 1:
                    found = (marker["device_marker_ns"] - NS) / NS
                    result["wrong_phase"] += int(
                        not first[-1] <= found <= first[-1] + 0.02
                    )


def negative_controls(background, rate, controls, index):
    direction = np.array([0.8, 0, 0.6])
    start = 0.92 + 0.003 * index
    for timing in CONTROLS:
        fixture = insert_pulses(background, rate, start + timing, direction, 400)
        controls["added_incomplete_or_wrong_trains"] += 1
        controls["matched_wrong_trains"] += len(
            list(matching_trains(pulses(frames(fixture, rate), rate)))
        )


def run(data, chamber):
    traces, _ = captures(chamber)
    reports = {
        "pilot_negative_controls": [],
        "synthetic": {},
        "pattern_controls": {
            "added_incomplete_or_wrong_trains": 0,
            "matched_wrong_trains": 0,
        },
    }
    for directory in sorted(data.glob("sub-Pilot*")):
        time, xyz, rate = read_recording(directory)["Accelerometer"]
        if rate != 100:
            raise ValueError(
                "This benchmark expects the original 100 Hz pilot recordings"
            )
        packets = frames(xyz, 100, receipts=time[PACKET_SAMPLES - 1 :: PACKET_SAMPLES])
        picked = pulses(packets, 100)
        reports["pilot_negative_controls"].append(
            {
                "duration_s": float(time[-1] - time[0]),
                "pulses": len(picked),
                "matching_trains": len(list(matching_trains(picked))),
            }
        )
        block = PACKET_SAMPLES * 15
        for i, index in enumerate(
            np.linspace(block, len(xyz) - 2 * block, WINDOWS).astype(int)
        ):
            background = xyz[index : index + block]
            for hz, segment in (
                (100, background),
                (200, np.repeat(background, 2, axis=0)),
            ):
                bench_trial(segment, hz, i, traces, reports["synthetic"])
                negative_controls(segment, hz, reports["pattern_controls"], i)
    if len(reports["pilot_negative_controls"]) != 2:
        raise ValueError("Both original pilot recordings are required")
    return reports


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("chamber", type=Path)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    args = cli.parse_args()
    print(json.dumps(run(args.data, args.chamber), indent=2, allow_nan=False))
