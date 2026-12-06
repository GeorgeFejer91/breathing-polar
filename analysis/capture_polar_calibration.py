# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0"]
# ///
"""Capture the H10's stationary XYZ windows for the gravity calibration audit."""

import argparse
import json
import time
from itertools import combinations, product
from pathlib import Path

import numpy as np
from polar_packet_readout import PolarOscInlet, osc_address_field
from polar_voluntary_tracker import anchor_rows, capture_anchor

FACE_HINTS = tuple(sign + axis for axis in "XYZ" for sign in "+-")
EDGE_HINTS = tuple(
    f"{first_sign}{first} {second_sign}{second}"
    for first, second in combinations("XYZ", 2)
    for first_sign, second_sign in product("+-", repeat=2)
)
CHECK_HINTS = ("+X +Y +Z", "-X +Y +Z", "+X -Y +Z", "+X +Y -Z")


def capture_poses(inlet, clock, duration, max_motion_mg):
    measurements = {}
    result = {"measurements": measurements}
    for key, group, hints in (
        ("poses", "Calibration", (*FACE_HINTS, *EDGE_HINTS)),
        ("validation", "Check", CHECK_HINTS),
    ):
        result[key] = []
        measurements[key] = []
        for number, hint in enumerate(hints, 1):
            while True:
                input(
                    f"{group} pose {number}/{len(hints)}. Face roughly {hint} up. "
                    "Keep the sensor still, then press Enter. "
                )
                try:
                    rows, window = capture_anchor(
                        inlet, clock, duration, contiguous=True
                    )
                    xyz = anchor_rows(rows)
                    distance = np.linalg.norm(xyz - np.median(xyz, axis=0), axis=1)
                    motion = float(np.quantile(distance, 0.95))
                    if motion > max_motion_mg:
                        raise ValueError(
                            f"Measured {motion:.1f} mg of variation (limit {max_motion_mg:g} mg)"
                        )
                except (SystemExit, ValueError) as error:
                    print(f"{error} Retry this pose, or press Ctrl+C to stop.")
                    continue
                print(
                    f"Captured {len(xyz)} samples. Within-pose variation {motion:.1f} mg."
                )
                result[key].append(xyz.tolist())
                measurements[key].append(
                    {
                        "pose_hint": hint,
                        "window_monotonic_s": window,
                        "p95_distance_from_median_mg": motion,
                    }
                )
                break
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--osc-acc-address",
        required=True,
        help="exact Polar Stream Mini raw ACC OSC address",
    )
    parser.add_argument(
        "--osc-acc-rate", type=int, required=True, choices=(25, 50, 100, 200)
    )
    parser.add_argument("--osc-port", type=int, default=9000)
    parser.add_argument(
        "--pose-s", type=float, default=1.5, help="seconds per pose (default 1.5)"
    )
    parser.add_argument(
        "--max-motion-mg",
        type=float,
        default=15,
        help="95th-percentile XYZ distance limit for a stationary pose (default 15 mg)",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="new stationary capture JSON"
    )
    args = parser.parse_args(argv)
    try:
        osc_address_field(args.osc_acc_address)
    except ValueError as error:
        parser.error(str(error))
    if (
        not np.isfinite([args.pose_s, args.max_motion_mg]).all()
        or args.pose_s <= 0
        or args.max_motion_mg <= 0
    ):
        parser.error(
            "Pose duration and motion tolerance must be positive finite values"
        )
    if not 1 <= args.osc_port <= 65535:
        parser.error("Choose an OSC port from 1 through 65535")
    if args.pose_s * args.osc_acc_rate < 12:
        parser.error(
            "The pose duration must allow at least 12 samples at the configured rate"
        )
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Choose a new file within an existing output directory")
    try:
        inlet = PolarOscInlet(
            args.osc_acc_address,
            args.osc_acc_rate,
            time.perf_counter,
            port=args.osc_port,
        )
        try:
            result = capture_poses(
                inlet, time.perf_counter, args.pose_s, args.max_motion_mg
            )
        finally:
            inlet.close_stream()
        result.update(
            osc_address=args.osc_acc_address,
            sample_rate_hz=args.osc_acc_rate,
            pose_duration_s=args.pose_s,
            max_motion_mg=args.max_motion_mg,
        )
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(result, file, allow_nan=False, indent=2)
            file.write("\n")
    except (KeyboardInterrupt, EOFError):
        raise SystemExit("Stationary capture stopped.") from None
    except OSError as error:
        raise SystemExit(f"Stationary capture failed: {error}") from error
    print(f"Saved 18 calibration poses and 4 check poses to {args.output}.")


if __name__ == "__main__":
    main()
