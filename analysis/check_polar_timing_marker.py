# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pyxdf==1.17.5"]
# ///

"""Identify a timed setup motion in exact H10 packets and a contact recording."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from export_wearer_control import recorded_raw_acc, recorded_stream
from polar_acc_capture import RAW_ACC_TYPE
from polar_packet_readout import Packet
from pyxdf import load_xdf
from stream_combiner_gauges import CONTACT_LABELS, CONTACT_TYPE

NS = 1_000_000_000
CLOCK_DRIFT = 0.0005
INTERVALS_S = (0.19, 0.41, 0.26)
INTERVAL_TOLERANCE_S = 0.025
REFRACTORY_S = 0.075
MAX_CONTACT_GAP_S = 0.010
MAX_MATCH_DELAY_S = 3.0
MAX_ANCHOR_WIDTH_S = 0.050
THRESHOLD_MG = 150.0


@dataclass(frozen=True)
class Pulse:
    sensor_ns: int
    packet_ns: int
    receipt_s: float
    direction: np.ndarray
    section: int


def pulses(packets, rate, *, threshold=THRESHOLD_MG):
    """Find sharply rising motion using received samples and the device clock."""
    if rate not in (100, 200) or not np.isfinite(threshold) or threshold <= 0:
        raise ValueError(
            "Provide the native 100 or 200 Hz profile and a positive threshold"
        )
    if not packets:
        return []
    period_ns = NS // int(rate)
    stamps = np.array([p.sensor_ns for p in packets], dtype=np.int64)
    receipts = np.array([p.received_s for p in packets])
    sizes = np.array([len(p.xyz_mg) for p in packets])
    xyz = np.concatenate([p.xyz_mg for p in packets])
    if (
        np.any(np.diff(stamps) <= 0)
        or np.any(np.diff(receipts) < 0)
        or np.any(sizes == 0)
        or np.any(stamps <= 0)
        or not np.isfinite(xyz).all()
        or not np.isfinite(receipts).all()
    ):
        raise ValueError("Expected finite, ordered ACC packets from one device clock")
    intervals = np.diff(stamps) / NS
    expected = sizes[1:] / rate
    gap = abs(intervals - expected) > np.maximum(2 / rate, expected / 10)
    sections = np.repeat(np.cumsum(np.r_[False, gap]), sizes)
    sensor_ns = np.concatenate(
        [
            stamp + np.arange(1 - size, 1) * period_ns
            for stamp, size in zip(stamps, sizes, strict=True)
        ]
    )
    packet_index = np.repeat(np.arange(len(packets)), sizes)
    lag = round(0.020 * rate)
    motion = xyz[lag:] - xyz[:-lag]
    sizes_mg = np.linalg.norm(motion, axis=1)
    active = (sizes_mg >= threshold) & (sections[lag:] == sections[:-lag])
    hits = np.flatnonzero(active & ~np.r_[False, active[:-1]])
    picked = []
    for row in hits:
        sample = row + lag
        stamp = int(sensor_ns[sample])
        group = int(sections[sample])
        if (
            picked
            and group == picked[-1].section
            and stamp - picked[-1].sensor_ns < NS * REFRACTORY_S
        ):
            continue
        i = packet_index[sample]
        picked.append(
            Pulse(
                stamp,
                int(stamps[i]),
                float(receipts[i]),
                motion[row] / sizes_mg[row],
                group,
            )
        )
    return picked


def matching_trains(picked, intervals=INTERVALS_S):
    """Keep ordered, same-direction pulse trains within one uninterrupted section."""
    size = len(intervals) + 1
    for index in range(len(picked) - size + 1):
        run = picked[index : index + size]
        if run[0].section != run[-1].section:
            continue
        stamps = [p.sensor_ns for p in run]
        if np.max(abs(np.diff(stamps) / NS - intervals)) > INTERVAL_TOLERANCE_S:
            continue
        if min(p.direction @ run[0].direction for p in run) >= 0.60:
            yield run


def contact_brackets(time, contact, *, sample_uncertainty_s=0.0, repetitions=1):
    if len(time) < 2 or not np.isin(contact, (0, 1)).all() or contact[0] or contact[-1]:
        raise ValueError("Record a binary contact signal starting and ending at zero")
    edges = np.flatnonzero((contact[1:] == 1) & (contact[:-1] == 0))
    edges = np.column_stack((time[edges], time[edges + 1]))
    if len(edges) != 4 * repetitions or (
        np.max(np.diff(edges, axis=1)) > MAX_CONTACT_GAP_S
        or np.max(
            abs(np.diff(edges.mean(axis=1).reshape(repetitions, 4)) - INTERVALS_S)
        )
        > INTERVAL_TOLERANCE_S
    ):
        raise ValueError(
            "Expected four correctly timed contact edges per train with tight time brackets"
        )
    return edges + sample_uncertainty_s * np.array([-1, 1])


def contact_uncertainty(info):
    desc = (info.get("desc") or [{}])[0]
    method = (desc.get("timestamp_method") or [None])[0]
    if method != "host_request_reply_midpoint":
        return 0.0
    try:
        roundtrip = float(desc["max_roundtrip_ms"][0]) / 1000
    except (KeyError, IndexError, TypeError, ValueError) as error:
        raise ValueError(
            "The contact stream requires the serial round-trip bound"
        ) from error
    if not 0 < roundtrip <= MAX_CONTACT_GAP_S:
        raise ValueError("The serial contact round-trip bound must be within 10 ms")
    return roundtrip / 2


def contact_matched_trains(picked, edges, tolerance_s):
    return [
        run
        for run in matching_trains(picked, np.diff(edges.mean(axis=1)))
        if all(
            lo - tolerance_s <= p.receipt_s <= hi + MAX_MATCH_DELAY_S
            for p, (lo, hi) in zip(run, edges, strict=True)
        )
    ]


def timing_anchor(picked, edges, tolerance_s):
    matches = contact_matched_trains(picked, edges, tolerance_s)
    report = {
        "detected_pulses": len(picked),
        "matching_trains": len(matches),
        "qualified": False,
        "confirmation_not_before_s": float(edges[-1, 1] + MAX_MATCH_DELAY_S),
    }
    if len(matches) != 1:
        return report
    train = matches[0]
    mark = train[-1].sensor_ns
    earliest = max(
        lo - tolerance_s + (mark - p.sensor_ns) / NS * (1 - CLOCK_DRIFT)
        for p, (lo, _) in zip(train, edges, strict=True)
    )
    latest = min(
        p.receipt_s
        + tolerance_s
        + (
            (mark - p.sensor_ns) * (1 + CLOCK_DRIFT)
            - (p.packet_ns - p.sensor_ns) * (1 - CLOCK_DRIFT)
        )
        / NS
        for p in train
    )
    report.update(
        device_marker_ns=mark,
        last_marker_packet_receipt_s=train[-1].receipt_s,
        marker_host_bracket_s=[earliest, latest],
        marker_uncertainty_s=latest - earliest,
        qualified=0 <= latest - earliest <= MAX_ANCHOR_WIDTH_S,
    )
    return report


def inspect_xdf(xdf, setup, *, tolerance_s):
    if not np.isfinite(tolerance_s) or not 0 < tolerance_s <= 0.010:
        raise ValueError("Set the XDF clock tolerance to no more than 10 ms")
    streams, _ = load_xdf(
        str(xdf),
        synchronize_clocks=False,
        dejitter_timestamps=False,
        select_streams=[
            {"type": RAW_ACC_TYPE, "source_id": setup["raw_osc_source_id"]},
            {"type": CONTACT_TYPE},
        ],
    )
    receipts, decoded, raw = recorded_raw_acc(streams, setup, tolerance_s)
    packets = [
        Packet(p.sensor_ns, corrected, p.xyz_mg)
        for corrected, (_, p) in zip(receipts, decoded, strict=True)
    ]
    contacts = [
        stream for stream in streams if stream["info"]["type"] == [CONTACT_TYPE]
    ]
    if len(contacts) != 1:
        raise ValueError("Record one independent PolarSetupContact stream")
    time, contact, _, residual = recorded_stream(
        contacts, CONTACT_TYPE, CONTACT_LABELS, tolerance_s
    )
    uncertainty = contact_uncertainty(contacts[0]["info"])
    edges = contact_brackets(time, contact[:, 0], sample_uncertainty_s=uncertainty)
    if min(time[-1], receipts[-1]) < edges[-1, 1] + MAX_MATCH_DELAY_S:
        raise ValueError("Keep both streams running past the marker matching deadline")
    return {
        "raw_acc": raw,
        "contact_clock_fit_residual_s": residual,
        "contact_sample_uncertainty_s": uncertainty,
        **timing_anchor(
            pulses(packets, setup["sample_rate_hz"]),
            edges,
            tolerance_s,
        ),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("xdf", type=Path)
    cli.add_argument("setup", type=Path)
    cli.add_argument("--clock-tolerance-s", type=float, required=True)
    args = cli.parse_args()
    report = inspect_xdf(
        args.xdf,
        json.loads(args.setup.read_bytes()),
        tolerance_s=args.clock_tolerance_s,
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["qualified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
