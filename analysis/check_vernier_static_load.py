# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pyxdf==1.17.5"]
# ///
"""Check recorded Vernier Force against independently applied static loads."""

import argparse
import json
from pathlib import Path

import numpy as np
from export_wearer_control import recorded_stream
from pyxdf import load_xdf

EDGE_S = 0.5


def static_load_scores(time, force, plateaus, settle):
    """Report plateau retention and step gain without fitting force to the fixture."""
    expected = np.asarray(
        [
            [window["start_s"], window["end_s"], window["force_n"]]
            for window in plateaus
        ],
        dtype=float,
    )
    if (
        len(expected) < 3
        or not np.isfinite(expected).all()
        or not np.isfinite(settle)
        or settle < 0
        or np.any(expected[:, 1] - expected[:, 0] < settle + 2 * EDGE_S)
        or np.any(expected[1:, 0] < expected[:-1, 1])
        or expected[0, 0] < time[0]
        or expected[-1, 1] > time[-1]
    ):
        raise ValueError(
            "Expected ordered fixture plateaus inside the recording, with time to settle"
        )
    changes = np.diff(expected[:, 2])
    if not ((changes > 0).any() and (changes < 0).any()):
        raise ValueError("Include independently measured load increases and decreases")
    output = []
    for start, stop, load in expected:
        interval = (time >= start) & (time < stop)
        early = force[
            interval & (time >= start + settle) & (time < start + settle + EDGE_S)
        ]
        late = force[interval & (time >= stop - EDGE_S)]
        usable_early = early[np.isfinite(early)]
        usable_late = late[np.isfinite(late)]
        beginning = float(np.median(usable_early)) if len(usable_early) >= 3 else None
        ending = float(np.median(usable_late)) if len(usable_late) >= 3 else None
        row = {
            "start_s": float(start),
            "end_s": float(stop),
            "known_force_n": float(load),
            "early_force_n": beginning,
            "late_force_n": ending,
            "early_finite_samples": len(usable_early),
            "late_finite_samples": len(usable_late),
            "missing_force_samples": int(
                np.count_nonzero(interval & ~np.isfinite(force))
            ),
            "gain_from_prior_load": None,
            "retained_step_fraction": None,
        }
        data = time[interval & np.isfinite(force)]
        row["max_gap_s"] = float(np.max(np.diff(np.r_[start, data, stop])))
        row["force_drift_n"] = (
            ending - beginning if ending is not None and beginning is not None else None
        )
        row["late_force_error_n"] = ending - load if ending is not None else None
        if output and ending is not None:
            previous = output[-1]
            prior_force = previous["late_force_n"]
            true_change = load - previous["known_force_n"]
            if prior_force is not None and abs(true_change) > 1e-8:
                row["gain_from_prior_load"] = (ending - prior_force) / true_change
                if beginning is not None and abs(beginning - prior_force) > 1e-8:
                    row["retained_step_fraction"] = (ending - prior_force) / (
                        beginning - prior_force
                    )
        output.append(row)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xdf", type=Path)
    parser.add_argument("plateaus", type=Path)
    parser.add_argument("--settle-s", type=float, required=True)
    parser.add_argument("--clock-tolerance-s", type=float, required=True)
    args = parser.parse_args()
    if not np.isfinite(args.clock_tolerance_s) or args.clock_tolerance_s <= 0:
        parser.error("--clock-tolerance-s must be positive and finite")
    streams, _ = load_xdf(
        str(args.xdf),
        synchronize_clocks=False,
        dejitter_timestamps=False,
        select_streams=[{"type": "Respiration"}],
    )
    time, readings, _, clock_error = recorded_stream(
        streams, "Respiration", ("Force",), args.clock_tolerance_s
    )
    protocol = json.loads(args.plateaus.read_bytes())
    report = {
        "force_clock_fit_max_residual_s": clock_error,
        "settle_s": args.settle_s,
        "plateaus": static_load_scores(
            time, readings[:, 0], protocol["plateaus"], args.settle_s
        ),
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
