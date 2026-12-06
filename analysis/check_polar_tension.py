# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "pyxdf==1.17.5"]
# ///
"""Score the Polar tension fixture against known, independently applied loads."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_polar_linkage import fixture_emissions
from check_polar_linkage import level_to_mm as interpolate_level
from check_vernier_static_load import EDGE_S, static_load_scores
from pyxdf import load_xdf


def check_loads(time, levels, protocol, setup_end, *, settle, tolerance, max_gap):
    anchors = np.asarray(protocol["setup_loads_n"], dtype=float)
    if (
        anchors.shape != (3,)
        or not np.isfinite(anchors).all()
        or np.any(np.diff(anchors) <= 0)
    ):
        raise ValueError("Supply three increasing, finite known setup loads")
    if not (
        np.isfinite(tolerance)
        and tolerance > 0
        and np.isfinite(max_gap)
        and max_gap > 0
    ):
        raise ValueError("Use finite positive height and gap tolerances")
    windows = protocol["plateaus"]
    if any(
        row["start_s"] < setup_end or row["end_s"] - row["start_s"] < 4 - 1e-8
        for row in windows
    ):
        raise ValueError(
            "Score plateaus of at least four seconds after the Polar setup"
        )
    force = interpolate_level(levels, anchors)
    rows = static_load_scores(time, force, windows, settle)
    for row, window in zip(rows, windows, strict=True):
        late = force[(time >= row["end_s"] - EDGE_S) & (time < row["end_s"])]
        finite = late[np.isfinite(late)]
        row["late_width_n"] = float(np.ptp(finite)) if len(finite) >= 3 else None
        row["hold_pass"] = bool(
            row["max_gap_s"] <= max_gap
            and row["late_force_error_n"] is not None
            and row["force_drift_n"] is not None
            and row["late_width_n"] is not None
            and max(
                abs(row["late_force_error_n"]),
                abs(row["force_drift_n"]),
                row["late_width_n"],
            )
            <= tolerance
        )
        row["check_reversal"] = bool(window.get("check_reversal", False))
    for i, row in enumerate(rows):
        gain = row["gain_from_prior_load"]
        row["reversal_pass"] = (
            bool(
                i > 0
                and rows[i - 1]["hold_pass"]
                and row["hold_pass"]
                and gain is not None
                and 0.8 <= gain <= 1.2
            )
            if row["check_reversal"]
            else None
        )
    return {
        "setup_loads_n": anchors.tolist(),
        "passed_holds": sum(row["hold_pass"] for row in rows),
        "checked_reversals": sum(row["check_reversal"] for row in rows),
        "passed_reversals": sum(row["reversal_pass"] is True for row in rows),
        "plateaus": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xdf", type=Path)
    parser.add_argument("setup", type=Path)
    parser.add_argument("loads", type=Path)
    parser.add_argument("--settle-s", type=float, required=True)
    parser.add_argument("--height-tolerance-n", type=float, required=True)
    parser.add_argument("--max-gap-s", type=float, required=True)
    parser.add_argument("--clock-tolerance-s", type=float, required=True)
    args = parser.parse_args()
    if not np.isfinite(args.clock_tolerance_s) or args.clock_tolerance_s <= 0:
        parser.error("--clock-tolerance-s must be positive and finite")
    streams, _ = load_xdf(
        str(args.xdf),
        synchronize_clocks=False,
        dejitter_timestamps=False,
        select_streams=[{"type": "PolarControl"}],
    )
    time, levels, setup_end, _, metadata = fixture_emissions(
        streams, args.setup, args.clock_tolerance_s
    )
    result = check_loads(
        time,
        levels,
        json.loads(args.loads.read_bytes()),
        setup_end,
        settle=args.settle_s,
        tolerance=args.height_tolerance_n,
        max_gap=args.max_gap_s,
    )
    print(json.dumps({**metadata, **result}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
