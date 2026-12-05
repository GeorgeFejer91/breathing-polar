# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0"]
# ///
"""Compare fixed accelerometer projections on later human holds and rest."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_auricle_reference import BREATH_HOLD, CHANNELS, HZ, read_channels
from score_wearer_control import cycle_intervals, cycle_score, waveform

AXES = tuple(f"Accelerometer_{axis}" for axis in "XYZ")
MIN_CHANGE = 0.10


def activity_runs(activity):
    edges = np.r_[0, np.flatnonzero(np.diff(activity) != 0) + 1, len(activity)]
    return [(activity[start], start, stop) for start, stop in zip(edges, edges[1:])]


def trailing_mean(accel):
    """Use three completed 100 ms blocks, preserving missing observations."""
    if len(accel) < 3:
        return np.full_like(accel, np.nan, dtype=float)
    return np.vstack(
        (np.full((2, 3), np.nan), (accel[:-2] + accel[1:-1] + accel[2:]) / 3)
    )


def hold_levels(values, start):
    windows = (
        values[start - 15 : start - 5],
        values[start + 20 : start + 30],
        values[start + 60 : start + 70],
    )
    return tuple(np.median(window, axis=0) for window in windows)


def normalize(values, setup):
    low, high = np.percentile(values[setup], [5, 95])
    return (values - (high + low) / 2) / (high - low) if high - low > 1e-8 else None


def calibrate(accel, runs):
    """Fit scale at rest and orient both fixed projections with the first hold."""
    setup = next(
        (
            slice(start + 10 * HZ, start + 40 * HZ)
            for mark, start, stop in runs
            if mark == 0
            and stop - start >= 40 * HZ
            and np.isfinite(accel[start + 10 * HZ : start + 40 * HZ]).all()
        ),
        None,
    )
    if setup is None:
        return None
    quiet = accel[setup]
    centered = accel - quiet.mean(axis=0)
    _, _, directions = np.linalg.svd(centered[setup], full_matrices=False)
    rest_axis = directions[0]
    for mark, start, stop in runs:
        if mark != BREATH_HOLD or start < setup.stop or stop - start < 3 * HZ:
            continue
        before = np.median(accel[start - 15 : start - 5], axis=0)
        early = np.median(accel[start + 20 : start + 30], axis=0)
        direction = early - before
        size = np.linalg.norm(direction)
        if not np.isfinite(size) or size <= 1e-8:
            continue
        hold_axis = direction / size
        quiet_range = np.ptp(np.percentile(centered[setup] @ hold_axis, [5, 95]))
        if size < MIN_CHANGE * quiet_range:
            continue
        oriented_rest = -rest_axis if rest_axis @ direction < 0 else rest_axis
        traces = {
            "rest_axis": normalize(centered @ oriented_rest, setup),
            "hold_axis": normalize(centered @ hold_axis, setup),
        }
        return setup, start + 3 * HZ, traces
    return None


def score_hold(reference, estimate, start):
    ref_before, ref_early, ref_later = hold_levels(reference, start)
    est_before, est_early, est_later = hold_levels(estimate, start)
    if not np.isfinite(
        [ref_before, ref_early, ref_later, est_before, est_early, est_later]
    ).all():
        return None
    ref_entry, est_entry = ref_early - ref_before, est_early - est_before
    ref_drift, est_drift = ref_later - ref_early, est_later - est_early
    held_chest = estimate[start + 25 : start + 65]
    chest_span = np.ptp(np.percentile(held_chest, [5, 95]))
    return {
        "belt_entry": float(ref_entry),
        "chest_entry": float(est_entry),
        "entry_same_direction": bool(np.sign(ref_entry) == np.sign(est_entry))
        if abs(ref_entry) >= MIN_CHANGE and abs(est_entry) >= MIN_CHANGE
        else None,
        "belt_drift": float(ref_drift),
        "chest_drift": float(est_drift),
        "chest_held_span": float(chest_span) if np.isfinite(chest_span) else None,
        "chest_entry_over_0_10_span": bool(abs(est_entry) >= MIN_CHANGE),
        "chest_steady_to_0_10_span": bool(
            abs(est_drift) <= MIN_CHANGE and chest_span <= MIN_CHANGE
        ),
    }


def score_rest(time, reference, estimate):
    cycles = cycle_score(time, reference, estimate, MIN_CHANGE)
    starts, peaks, _ = cycle_intervals(time, reference, MIN_CHANGE, 0.25).T
    depth = reference[peaks] - reference[starts]
    observed_depth = estimate[peaks] - estimate[starts]
    usable = np.isfinite(observed_depth)
    raw = waveform(reference, estimate)
    return {
        **raw,
        "absolute_r": abs(raw["signed_r"]) if raw["signed_r"] is not None else None,
        **cycles,
        "depth_r": waveform(depth, observed_depth)["signed_r"],
        "depth_gain": float(np.median(observed_depth[usable] / depth[usable]))
        if usable.any()
        else None,
    }


def fit_rest_with_reference(accel, reference):
    """Diagnostic ceiling for any same-time linear projection on this window."""
    paired = np.isfinite(reference) & np.isfinite(accel).all(axis=1)
    if paired.sum() < 5:
        return {"signed_r": None}
    observed, target = accel[paired], reference[paired]
    centered = observed - observed.mean(axis=0)
    weights = np.linalg.lstsq(centered, target - target.mean(), rcond=None)[0]
    return waveform(target, centered @ weights)


def compare_record(time, accel, belt, activity):
    runs = activity_runs(activity)
    smoothed = trailing_mean(accel)
    fit = calibrate(smoothed, runs)
    if fit is None:
        return {"status": "no_accelerometer_setup"}
    setup, available_at, estimates = fit
    reference = normalize(belt, setup)
    if reference is None or not np.isfinite(reference[setup]).all():
        return {"status": "no_belt_scale"}
    rests = [
        slice(start + 2 * HZ, stop - 2 * HZ)
        for mark, start, stop in runs
        if mark == 0 and start >= available_at and stop - start >= 34 * HZ
    ]
    holds = [
        start
        for mark, start, stop in runs
        if mark == BREATH_HOLD and start - 15 >= available_at and stop - start >= 8 * HZ
    ]
    return {
        "status": "scored",
        "setup_end_s": float(time[available_at - 1]),
        "eligible_holds": len(holds),
        "eligible_rest_segments": len(rests),
        "rest_diagnostic": [
            fit_rest_with_reference(smoothed[period], reference[period])
            for period in rests
        ],
        "outputs": {
            name: {
                "rest": [
                    score_rest(time[period], reference[period], trace[period])
                    for period in rests
                ],
                "holds": [
                    result
                    for start in holds
                    if (result := score_hold(reference, trace, start)) is not None
                ],
            }
            for name, trace in estimates.items()
            if trace is not None
        },
    }


def median_metric(rows, field):
    available = [row[field] for row in rows if row[field] is not None]
    return float(np.median(available)) if available else None


def summarize(records, name):
    outputs = [
        record["outputs"][name]
        for record in records
        if name in record.get("outputs", {})
    ]
    rest_fields = (
        "signed_r",
        "absolute_r",
        "phase_locking",
        "phase_coverage",
        "mean_phase_offset_degrees",
        "depth_r",
        "depth_gain",
        "peak_mae",
        "trough_mae",
    )
    participants = [
        {field: median_metric(output["rest"], field) for field in rest_fields}
        for output in outputs
    ]
    holds = [hold for output in outputs for hold in output["holds"]]
    paired_entries = [
        hold["entry_same_direction"]
        for hold in holds
        if hold["entry_same_direction"] is not None
    ]
    responsive = [hold for hold in holds if hold["chest_entry_over_0_10_span"]]
    return {
        "rest_segments": sum(len(output["rest"]) for output in outputs),
        "rest_medians_across_participants": {
            field: median_metric(participants, field) for field in rest_fields
        },
        "scored_holds": len(holds),
        "chest_hold_entries_over_0_10_span": len(responsive),
        "same_direction_entries": sum(paired_entries),
        "scorable_entry_directions": len(paired_entries),
        "responsive_holds_with_drift_at_most_0_10_span": sum(
            hold["chest_steady_to_0_10_span"] for hold in responsive
        ),
        "median_abs_chest_drift": float(
            np.median([abs(hold["chest_drift"]) for hold in responsive])
        )
        if responsive
        else None,
        "median_abs_belt_drift": float(
            np.median([abs(hold["belt_drift"]) for hold in responsive])
        )
        if responsive
        else None,
    }


def benchmark(headers):
    records = []
    for header in headers:
        time, values = read_channels(
            header, (*AXES, *CHANNELS), average_channels=(*AXES, CHANNELS[0])
        )
        accel = np.column_stack([values[axis] for axis in AXES])
        records.append(
            {
                "record": header.stem,
                **compare_record(
                    time, accel, values[CHANNELS[0]], np.round(values[CHANNELS[1]])
                ),
            }
        )
    return {
        "records": records,
        "rest_same_window_linear_fit_median_r": median_metric(
            [
                {
                    "signed_r": median_metric(
                        record.get("rest_diagnostic", []), "signed_r"
                    )
                }
                for record in records
            ],
            "signed_r",
        ),
        "summary": {
            name: summarize(records, name) for name in ("rest_axis", "hold_axis")
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("headers", nargs="+", type=Path)
    print(json.dumps(benchmark(cli.parse_args().headers), indent=2, allow_nan=False))
