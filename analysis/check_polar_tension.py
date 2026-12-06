# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "pyxdf==1.17.5"]
# ///
"""Score the Polar tension fixture against known, independently applied loads."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_pivot_load import first_sustained
from check_polar_combiner import observations
from check_polar_linkage import fixture_emissions
from check_polar_linkage import level_to_mm as interpolate_level
from check_vernier_static_load import EDGE_S, static_load_scores
from export_wearer_control import recorded_stream
from pyxdf import load_xdf
from score_wearer_control import observed_at
from stream_combiner_gauges import TENSION_LABELS, TENSION_TYPE

FORCE_CHANNELS = (*TENSION_LABELS, "polar_force_n")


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


def confirmation(time, force, start, baseline, step, max_gap):
    within = (time >= start) & (time < start + 1) & np.isfinite(force)
    elapsed = time[within] - start
    complete = bool(np.max(np.diff(np.r_[0, elapsed, 1])) <= max_gap)
    reached = (
        first_sustained(
            elapsed,
            np.sign(step) * (force[within] - baseline),
            max_gap,
            threshold=0.8 * abs(step),
        )
        if complete
        else None
    )
    return {"first_second_covered": complete, "confirmed_s": reached}


def check_transfer(
    time, polar, gauge_time, gauges, windows, *, settle, tolerance, max_gap, gauge_gap
):
    """Attribute settled and timed load changes to each link on the corrected clock."""
    at_polar = np.column_stack(
        (
            *(
                observed_at(np.column_stack((gauge_time, channel)), time, gauge_gap)
                for channel in gauges.T
            ),
            polar,
        )
    )
    plateaus, steps = [], []
    for window in windows:
        start, stop, target = window["start_s"], window["end_s"], window["force_n"]
        gauge_coverage, native = observations(
            gauge_time, gauges, start + settle, stop, gauge_gap
        )
        coverage, values = observations(time, at_polar, start + settle, stop, max_gap)
        input_pass = bool(
            native is not None
            and max(
                abs(native["late"][0] - target),
                abs(native["early"][0] - target),
                native["range"][0],
            )
            <= tolerance
        )
        row = {
            "start_s": float(start),
            "end_s": float(stop),
            "commanded_n": float(target),
            "gauge_coverage": gauge_coverage,
            "paired_coverage": coverage,
            "input_load_pass": input_pass,
        }
        if values is not None:
            front, drum, shown = map(float, values["late"])
            row.update(
                input_force_n=front,
                drum_force_n=drum,
                polar_force_n=shown,
                cable_error_n=drum - front,
                rotor_readout_error_n=shown - drum,
                end_to_end_error_n=shown - front,
                stage_range_n=dict(
                    zip(FORCE_CHANNELS, values["range"].tolist(), strict=True)
                ),
                stage_drift_n=dict(
                    zip(
                        FORCE_CHANNELS,
                        (values["late"] - values["early"]).tolist(),
                        strict=True,
                    )
                ),
            )
        if window.get("check_reversal") and plateaus:
            previous = plateaus[-1]
            step = {"to_start_s": float(start), "input_step_pass": False}
            commanded = target - previous["commanded_n"]
            both_have_samples = all(
                p["input_load_pass"] and p["paired_coverage"]["usable"]
                for p in (previous, row)
            )
            if both_have_samples:
                delta_in, delta_drum, delta_polar = (
                    row[key] - previous[key] for key in FORCE_CHANNELS
                )
                step["input_step_n"] = delta_in
                step["commanded_step_n"] = commanded
                if commanded and 0.8 <= delta_in / commanded <= 1.2:
                    step.update(
                        input_step_pass=True,
                        drum_step_n=delta_drum,
                        polar_step_n=delta_polar,
                        cable_gain=delta_drum / delta_in,
                        overall_gain=delta_polar / delta_in,
                        cable_step_error_n=delta_drum - delta_in,
                        rotor_readout_step_error_n=delta_polar - delta_drum,
                    )
                    if "change_start_s" in window:
                        onset = float(window["change_start_s"])
                        if not previous["end_s"] <= onset <= start:
                            raise ValueError(
                                "The change marker must lie between the two load plateaus"
                            )
                        step["timing"] = {
                            key: confirmation(
                                clock, signal, onset, previous[key], delta_in, gap
                            )
                            for key, clock, signal, gap in zip(
                                FORCE_CHANNELS,
                                (gauge_time, gauge_time, time),
                                (*gauges.T, polar),
                                (gauge_gap, gauge_gap, max_gap),
                                strict=True,
                            )
                        }
            steps.append(step)
        plateaus.append(row)
    return {"plateaus": plateaus, "reversals": steps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xdf", type=Path)
    parser.add_argument("setup", type=Path)
    parser.add_argument("loads", type=Path)
    parser.add_argument("--settle-s", type=float, required=True)
    parser.add_argument("--height-tolerance-n", type=float, required=True)
    parser.add_argument("--max-gap-s", type=float, required=True)
    parser.add_argument("--clock-tolerance-s", type=float, required=True)
    parser.add_argument("--gauge-source-id")
    parser.add_argument("--gauge-max-gap-s", type=float)
    args = parser.parse_args()
    if not np.isfinite(args.clock_tolerance_s) or args.clock_tolerance_s <= 0:
        parser.error("--clock-tolerance-s must be positive and finite")
    selectors = [{"type": "PolarControl"}]
    if args.gauge_source_id:
        if (
            args.gauge_max_gap_s is None
            or not np.isfinite(args.gauge_max_gap_s)
            or args.gauge_max_gap_s <= 0
        ):
            parser.error("--gauge-source-id requires a positive --gauge-max-gap-s")
        selectors.append({"type": TENSION_TYPE, "source_id": args.gauge_source_id})
    elif args.gauge_max_gap_s is not None:
        parser.error("--gauge-max-gap-s requires --gauge-source-id")
    streams, _ = load_xdf(
        str(args.xdf),
        synchronize_clocks=False,
        dejitter_timestamps=False,
        select_streams=selectors,
    )
    time, levels, setup_end, _, metadata = fixture_emissions(
        streams, args.setup, args.clock_tolerance_s
    )
    protocol = json.loads(args.loads.read_bytes())
    result = check_loads(
        time,
        levels,
        protocol,
        setup_end,
        settle=args.settle_s,
        tolerance=args.height_tolerance_n,
        max_gap=args.max_gap_s,
    )
    if args.gauge_source_id:
        gauge_time, gauges, _, gauge_clock_error = recorded_stream(
            streams,
            TENSION_TYPE,
            TENSION_LABELS,
            args.clock_tolerance_s,
            args.gauge_source_id,
        )
        result["force_transfer"] = check_transfer(
            time,
            interpolate_level(levels, result["setup_loads_n"]),
            gauge_time,
            gauges,
            protocol["plateaus"],
            settle=args.settle_s,
            tolerance=args.height_tolerance_n,
            max_gap=args.max_gap_s,
            gauge_gap=args.gauge_max_gap_s,
        )
        result["gauge_clock_fit_max_residual_s"] = gauge_clock_error
    print(json.dumps({**metadata, **result}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
