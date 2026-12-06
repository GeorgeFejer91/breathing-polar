# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8", "pandas==3.0.1", "pyxdf==1.17.5"]
# ///
"""Compare calibration mark durations on matching poses and archived Polar timing."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from benchmark_rest_breaks import rest_breaks
from benchmark_setup_packet_coverage import pilot_packet_clock
from benchmark_voluntary_anchors import (
    posture_range_samples,
    score_posture_range_readouts,
)
from polar_depth_posture import fit_two_lean_sizes
from polar_voluntary_tracker import (
    MIN_ANCHOR_SAMPLES,
    POSTURE_PROMPTS,
    anchor_tilt_shift,
    quieter_anchor_window,
)
from reconstruct_pilot_feedback import ROOT, parse_markers, read_recording
from threadpoolctl import threadpool_limits

WINDOWS_S = {"first_0.75": (0, 0.75), "first_1.0": (0, 1), "last_1.0": (0.5, 1.5), "full_1.5": (0, 1.5)}
LEVELS = (0, 0.5, 1)
SCENARIO = "curved_shift"


def packets_for_mark(bursts, ends, confirmed, start, duration=1.5):
    first = np.searchsorted(ends, start, side="left")
    last = np.searchsorted(ends, start + duration, side="right")
    indices = first + np.flatnonzero(confirmed[first:last])
    sample_time = (bursts[indices] - start).ravel()
    receipts = np.repeat(ends[indices] - start, bursts.shape[1])
    return indices, sample_time, receipts


def rows_in_window(sample_time, receipt, first, last):
    return (sample_time >= first) & (receipt <= last)


def pilot_rest_angles(streams, packet_clock, *, check_shifts=False):
    bursts, ends, confirmed = packet_clock
    raw_t, xyz, _ = streams["Accelerometer"]
    packet_rows = xyz.reshape(*bursts.shape, 3)
    markers = streams["markers"][:2]
    trials = parse_markers(*markers)[-1]
    rests = rest_breaks(*markers, trials, streams["stim"][0])
    belt_time, force, _ = streams["Respiration"]
    results = []
    for _, begin, end, _ in rests:
        for start in np.arange(begin + 2, end - 1.5, 1.5):
            indices, sample_time, receipt = packets_for_mark(bursts, ends, confirmed, start - raw_t[0])
            rows = packet_rows[indices].reshape(-1, 3)
            early = rows[rows_in_window(sample_time, receipt, 0, 1)]
            full = rows[rows_in_window(sample_time, receipt, 0, 1.5)]
            lo, hi = np.searchsorted(belt_time, (start, start + 1.5))
            if min(len(early), len(full)) < MIN_ANCHOR_SAMPLES or hi - lo < 10:
                continue
            force_span = np.ptp(np.quantile(force[lo:hi, 0], (0.05, 0.95)))
            a, b = np.median(early, axis=0), np.median(full, axis=0)
            difference = np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b)))
            if check_shifts:
                shift = anchor_tilt_shift(rows, sample_time, receipt, 0, 1.5)
                results.append((force_span, difference, shift is not None and shift["flagged"]))
            else:
                results.append((force_span, difference))
    return np.asarray(results)


def rest_summary(results):
    spans, differences = results[:, :2].T
    threshold = np.quantile(spans, 0.25)
    quiet = differences[spans <= threshold]
    return quiet, {
        "windows": len(results),
        "quietest_windows": len(quiet),
        "quiet_belt_span_cutoff_n": float(threshold),
        "quiet_median_angle_difference_deg": float(np.median(quiet)),
        "quiet_90th_percentile_angle_difference_deg": float(np.quantile(quiet, 0.90)),
        **({"quietest_windows_with_shift": int(results[spans <= threshold, 2].sum())}
           if results.shape[1] == 3 else {}),
    }


def calibration_poses(rng):
    leans = dict(zip(POSTURE_PROMPTS, (0.03, -0.03, 0.017, -0.017), strict=True))
    for role, size in (
        ("fit_upright", 0), ("fit_near", 1), ("fit_far", 2.2),
        ("repeat_upright", 0), ("repeat_near", 0.82), ("repeat_far", 1.82),
    ):
        poses = leans if size else {"upright": 0}
        for cue, amount in poses.items():
            side = amount * size + rng.normal(0, 0.001) if size else 0
            forward = rng.normal(0, 0.0003) if size else 0
            for k, level in enumerate(LEVELS):
                yield (role, k, cue), level + rng.normal(0, 0.006), side, forward


def sampled_pose(packet_clock, forward, rng):
    bursts, ends, confirmed = packet_clock
    i = rng.integers(10, len(ends) - 8)
    start = rng.uniform(ends[i - 1], ends[i])
    _, stamp, arrival = packets_for_mark(bursts, ends, confirmed, start)
    usable = stamp >= 0
    t, arrival = stamp[usable], arrival[usable]
    dx = forward + rng.normal(0, 0.00065, len(t)) + rng.normal(0, 0.0003) * np.sin(2 * np.pi * t / 1.25)
    dy = rng.normal(0, 0.00040, len(t))
    return t, arrival, dx, dy


def simulated_marks(packet_clock, condition, rng):
    windows = {key: {} for key in (*WINDOWS_S, "quieter_1.0")}
    for key, level, side, forward in calibration_poses(rng):
        t, arrival, dx, dy = sampled_pose(packet_clock, forward, rng)
        a, b = rng.normal(size=2)
        if condition == "finishing_movement":
            dx += 0.011 * a * np.exp(-t / 0.32)
            dy += 0.007 * b * np.exp(-t / 0.32)
        elif condition == "late_drift":
            dx += 0.009 * a * np.clip((t - 0.72) / 0.65, 0, 1)
            dy += 0.005 * b * np.clip((t - 0.72) / 0.65, 0, 1)
        xyz = posture_range_samples(level, side, SCENARIO, dx, dy)
        for name, (first, last) in WINDOWS_S.items():
            windows[name][key] = xyz[rows_in_window(t, arrival, first, last)]
        windows["quieter_1.0"][key], _ = quieter_anchor_window(xyz, t, arrival, 0, 1.5)
    return windows


def fit_and_score_marks(marks):
    def stage(role):
        return [{cue: rows for (label, i, cue), rows in marks.items() if label == role and i == depth}
                for depth in range(3)]

    def upright(role):
        return [captures["upright"] for captures in stage(role)]

    try:
        models, setup = fit_two_lean_sizes(
            upright("fit_upright"), stage("fit_near"), stage("fit_far"),
            upright("repeat_upright"), stage("repeat_near"), stage("repeat_far"),
        )
    except ValueError as error:
        return {"error": str(error)}
    chosen = setup["selected"]
    return {"chosen": chosen, **score_posture_range_readouts({chosen: models[chosen]}, SCENARIO)[chosen]}


def simulation_report(clocks):
    rng = np.random.default_rng(6929)
    conditions = {}
    metrics = ("signed_r", "worst_hold_error", "min_same_lean_gain")
    for condition in ("settled", "finishing_movement", "late_drift"):
        runs = [
            {name: fit_and_score_marks(marks) for name, marks in simulated_marks(clocks[i % 2], condition, rng).items()}
            for i in range(24)
        ]
        summary = {}
        for name in runs[0]:
            rows = [run[name] for run in runs if "chosen" in run[name]]
            summary[name] = {
                "mapping_counts": dict(Counter(row["chosen"] for row in rows)),
                "setup_failures": len(runs) - len(rows),
                "medians": {key: float(np.median([row[key] for row in rows])) if rows else None for key in metrics},
            }
        conditions[condition] = {"summary": summary, "runs": runs}
    return conditions


def recheck_report(clocks):
    """Replay paired fits with and without one fresh attempt on flagged marks."""
    rng = np.random.default_rng(8149)
    retry_rng = np.random.default_rng(8150)
    conditions = {}
    for condition in ("settled", "finishing_movement", "late_drift", "step_late", "step_early", "wrong_throughout"):
        observations = []
        edited = flagged_edits = flagged_other = checked = 0
        for i in range(24):
            clock = clocks[i % len(clocks)]
            original, repeated = {}, {}
            for n, (key, level, side, forward) in enumerate(calibration_poses(rng)):
                t, arrival, dx, dy = sampled_pose(clock, forward, rng)
                a, b = rng.normal(size=2)
                affected = n % 3 != 1 and condition in ("step_late", "step_early", "wrong_throughout")
                if condition == "finishing_movement":
                    dx += 0.011 * a * np.exp(-t / 0.32)
                    dy += 0.007 * b * np.exp(-t / 0.32)
                elif condition == "late_drift":
                    dx += 0.009 * a * np.clip((t - 0.72) / 0.65, 0, 1)
                    dy += 0.005 * b * np.clip((t - 0.72) / 0.65, 0, 1)
                elif affected:
                    cut = rng.uniform(0.25, 1.25)
                    step = {"step_late": t > cut, "step_early": t < cut, "wrong_throughout": 1}[condition]
                    dx += np.copysign(0.011, a) * step
                    dy += np.copysign(0.005, b) * step
                xyz = posture_range_samples(level, side, SCENARIO, dx, dy)
                original[key], _ = quieter_anchor_window(xyz, t, arrival, 0, 1.5)
                repeated[key] = original[key]
                check = anchor_tilt_shift(xyz, t, arrival, 0, 1.5)
                flagged = check is not None and check["flagged"]
                edited += affected
                checked += 1
                flagged_edits += flagged and affected
                flagged_other += flagged and not affected
                if flagged:
                    # The replacement is a fresh, settled attempt at the intended posture.
                    t, arrival, dx, dy = sampled_pose(clock, forward + retry_rng.normal(0, 0.0004), retry_rng)
                    replacement = posture_range_samples(
                        level + retry_rng.normal(0, 0.004), side + retry_rng.normal(0, 0.0007), SCENARIO, dx, dy,
                    )
                    repeated[key], _ = quieter_anchor_window(replacement, t, arrival, 0, 1.5)
            observations.append({"original": fit_and_score_marks(original), "rechecked": fit_and_score_marks(repeated)})
        summary = {}
        for key in ("original", "rechecked"):
            rows = [item[key] for item in observations if "chosen" in item[key]]
            summary[key] = {
                "mapping_counts": dict(Counter(row["chosen"] for row in rows)),
                "medians": {metric: float(np.median([row[metric] for row in rows])) if rows else None
                            for metric in ("signed_r", "worst_hold_error", "min_same_lean_gain")},
            }
        conditions[condition] = {
            "marks": checked, "injected_steps_or_offsets": edited, "flagged_steps_or_offsets": flagged_edits,
            "flagged_other_motion": flagged_other, "summary": summary, "runs": observations,
        }
    return conditions


def report(data, *, rechecks=False):
    clocks, pilots, quiet_by_pilot = [], [], []
    for pilot, meta in enumerate(sorted((data / "xdf-csv").glob("*/metadata.json")), 1):
        streams = read_recording(meta.parent)
        stamps, _, rate = streams["Accelerometer"]
        clock = pilot_packet_clock(stamps, rate)
        clocks.append(clock)
        quiet, stats = rest_summary(pilot_rest_angles(streams, clock, check_shifts=rechecks))
        quiet_by_pilot.append(quiet)
        pilots.append({"pilot": pilot, **stats})
    if len(clocks) != 2:
        raise ValueError("Expected both archived pilot exports")
    combined = np.concatenate(quiet_by_pilot)
    return {
        "archived_rest_comparison": {
            "pilots": pilots, "quietest_windows": len(combined),
            "quiet_median_angle_difference_deg": float(np.median(combined)),
            "quiet_90th_percentile_angle_difference_deg": float(np.quantile(combined, 0.90)),
        },
        "simulated_mark_accuracy": simulation_report(clocks),
        **({"simulated_shift_rechecks": recheck_report(clocks)} if rechecks else {}),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--rechecks", action="store_true", help="compare one fresh attempt after a tilt shift")
    args = parser.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, rechecks=args.rechecks), indent=2, allow_nan=False))
