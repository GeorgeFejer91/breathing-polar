# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pyxdf==1.17.5", "scipy==1.17.0"]
# ///
"""Extract raw acceleration rows and packet boundaries from an XDF capture."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from export_wearer_control import recorded_raw_acc
from polar_acc_capture import RAW_ACC_TYPE
from pyxdf import load_xdf
from wearer_control_identity import recording_fingerprint


def export_raw_acc(xdf, setup_path, destination, tolerance):
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Clock tolerance must be positive and finite")
    setup = json.loads(setup_path.read_bytes())
    selector = {"type": RAW_ACC_TYPE, "source_id": setup["raw_osc_source_id"]}
    with recording_fingerprint(xdf) as fingerprint:
        streams, _ = load_xdf(
            str(xdf),
            synchronize_clocks=False,
            dejitter_timestamps=False,
            select_streams=[selector],
        )
    receipts, packets, report = recorded_raw_acc(streams, setup, tolerance)
    with destination.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            (
                "receive_sequence",
                "receipt_lsl_s",
                "receipt_recorder_s",
                "device_endpoint_ns",
                "sample_index",
                "sample_count",
                "x_mg",
                "y_mg",
                "z_mg",
            )
        )
        for corrected, (sequence, packet) in zip(receipts, packets, strict=True):
            writer.writerows(
                (
                    sequence,
                    packet.received_s,
                    corrected,
                    packet.sensor_ns,
                    index,
                    len(packet.xyz_mg),
                    *map(float, xyz),
                )
                for index, xyz in enumerate(packet.xyz_mg)
            )
    return {**report, "xdf_sha256": fingerprint}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("xdf", type=Path)
    cli.add_argument("setup", type=Path)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--clock-tolerance-s", required=True, type=float)
    args = cli.parse_args()
    try:
        report = export_raw_acc(
            args.xdf, args.setup, args.destination, args.clock_tolerance_s
        )
    except (OSError, ValueError, KeyError) as error:
        cli.exit(1, f"{error}\n")
    print(json.dumps(report, indent=2, allow_nan=False))
