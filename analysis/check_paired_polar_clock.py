# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pyxdf==1.17.5"]
# ///

"""Check two locked Polar clocks on a reserved shared motion sequence."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_polar_timing_marker import (
    MAX_MATCH_DELAY_S,
    NS,
    contact_brackets,
    contact_matched_trains,
    contact_uncertainty,
    pulses,
)
from export_wearer_control import recorded_raw_acc, recorded_stream
from polar_acc_capture import RAW_ACC_TYPE
from polar_packet_readout import Packet
from pyxdf import load_xdf
from stream_combiner_gauges import CONTACT_LABELS, CONTACT_TYPE


def fit_relative_clock(rotor, support, max_skew_s):
    rotor_ref = int(rotor[0])
    support_ref = int(support[0])
    rotor_s = (rotor - rotor_ref) / NS
    support_s = (support - support_ref) / NS
    calibration = slice(0, 8)
    ratio, offset = np.polyfit(support_s[calibration], rotor_s[calibration], 1)
    residual = rotor_s - (offset + ratio * support_s)
    fit_max = float(np.max(abs(residual[calibration])))
    validation_max = float(np.max(abs(residual[8:])))
    return {
        "mapping": {
            "rotor_reference_ns": rotor_ref,
            "support_reference_ns": support_ref,
            "rotor_offset_s": float(offset),
            "rotor_seconds_per_support_second": float(ratio),
        },
        "calibration_span_s": float(rotor_s[7]),
        "calibration_max_abs_residual_s": fit_max,
        "validation_residuals_s": residual[8:].tolist(),
        "validation_max_abs_residual_s": validation_max,
        "qualified": max(fit_max, validation_max) <= max_skew_s,
    }


def packet_end_phase(rotor, support, mapping):
    """Compare packet boundaries after alignment of the device clocks."""
    rotor_s = (rotor - mapping["rotor_reference_ns"]) / NS
    support_s = mapping["rotor_offset_s"] + (
        (support - mapping["support_reference_ns"])
        / NS
        * mapping["rotor_seconds_per_support_second"]
    )
    overlap = rotor_s[(rotor_s >= support_s[0]) & (rotor_s <= support_s[-1])]
    right = np.searchsorted(support_s, overlap)
    left = np.maximum(0, right - 1)
    distance = np.minimum(
        abs(overlap - support_s[left]), abs(support_s[right] - overlap)
    )
    quarter = max(1, len(distance) // 4)
    return {
        "overlapping_rotor_packets": len(overlap),
        "rotor_median_period_s": float(np.median(np.diff(rotor_s))),
        "support_median_period_s": float(np.median(np.diff(support_s))),
        "median_nearest_support_end_s": float(np.median(distance))
        if len(distance)
        else None,
        "p95_nearest_support_end_s": float(np.quantile(distance, 0.95))
        if len(distance)
        else None,
        "first_quarter_median_nearest_end_s": float(np.median(distance[:quarter]))
        if len(distance)
        else None,
        "last_quarter_median_nearest_end_s": float(np.median(distance[-quarter:]))
        if len(distance)
        else None,
    }


def inspect_xdf(xdf, rotor, support, *, tolerance_s, max_skew_s):
    if not 0 < tolerance_s <= 0.010:
        raise ValueError("Set the XDF clock tolerance to no more than 10 ms")
    if not np.isfinite(max_skew_s) or max_skew_s <= 0:
        raise ValueError("Set a positive finite residual limit for the paired clocks")
    setups = {"rotor": rotor, "support": support}
    sources = [setup["raw_osc_source_id"] for setup in setups.values()]
    if sources[0] == sources[1]:
        raise ValueError("Record distinct raw Polar stream source IDs")
    streams, _ = load_xdf(
        str(xdf),
        synchronize_clocks=False,
        dejitter_timestamps=False,
        select_streams=[
            *({"type": RAW_ACC_TYPE, "source_id": source} for source in sources),
            {"type": CONTACT_TYPE},
        ],
    )
    contacts = [s for s in streams if s["info"]["type"] == [CONTACT_TYPE]]
    if len(contacts) != 1:
        raise ValueError("Record one independent PolarSetupContact stream")
    time, contact, _, contact_residual = recorded_stream(
        contacts, CONTACT_TYPE, CONTACT_LABELS, tolerance_s
    )
    edges = contact_brackets(
        time,
        contact[:, 0],
        sample_uncertainty_s=contact_uncertainty(contacts[0]["info"]),
        repetitions=3,
    ).reshape(3, 4, 2)
    if np.any(edges[1:, 0, 0] - edges[:-1, -1, 1] <= MAX_MATCH_DELAY_S + tolerance_s):
        raise ValueError(
            "Separate the three contact trains beyond the matching deadline"
        )
    deadline = float(edges[-1, -1, 1] + MAX_MATCH_DELAY_S)
    report = {
        "confirmation_not_before_s": deadline,
        "contact_clock_fit_residual_s": contact_residual,
        "max_skew_s": max_skew_s,
        "raw_acc": {},
        "matching_trains": {},
        "qualified": False,
    }
    results, endpoints = {}, {}
    for role, setup in setups.items():
        receipts, decoded, raw = recorded_raw_acc(streams, setup, tolerance_s)
        if min(time[-1], receipts[-1]) < deadline:
            raise ValueError(
                "Keep all three streams running past the marker matching deadline"
            )
        packets = [
            Packet(packet.sensor_ns, corrected, packet.xyz_mg)
            for corrected, (_, packet) in zip(receipts, decoded, strict=True)
        ]
        picked = pulses(packets, setup["sample_rate_hz"])
        endpoints[role] = np.array(
            [packet.sensor_ns for packet in packets], dtype=np.int64
        )
        matches = [
            contact_matched_trains(picked, train, tolerance_s) for train in edges
        ]
        counts = [len(candidates) for candidates in matches]
        raw.setdefault("stream_uid", None)
        raw["last_device_endpoint_ns"] = decoded[-1][1].sensor_ns
        raw["sample_rate_hz"] = setup["sample_rate_hz"]
        report["raw_acc"][role] = raw
        report["matching_trains"][role] = counts
        if counts == [1, 1, 1]:
            results[role] = np.array(
                [pulse.sensor_ns for (train,) in matches for pulse in train],
                dtype=np.int64,
            )
    if len(results) == 2:
        report.update(
            fit_relative_clock(results["rotor"], results["support"], max_skew_s)
        )
        report["rotor_reference_recorder_lower_s"] = float(edges[0, 0, 0] - tolerance_s)
        if report["qualified"]:
            report["packet_end_phase"] = packet_end_phase(
                endpoints["rotor"], endpoints["support"], report["mapping"]
            )
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("xdf", type=Path)
    cli.add_argument("rotor_setup", type=Path)
    cli.add_argument("support_setup", type=Path)
    cli.add_argument("--clock-tolerance-s", type=float, required=True)
    cli.add_argument("--max-skew-s", type=float, required=True)
    args = cli.parse_args()
    report = inspect_xdf(
        args.xdf,
        json.loads(args.rotor_setup.read_bytes()),
        json.loads(args.support_setup.read_bytes()),
        tolerance_s=args.clock_tolerance_s,
        max_skew_s=args.max_skew_s,
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["qualified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
