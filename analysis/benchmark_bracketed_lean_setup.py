# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8", "pandas==3.0.1", "pyxdf==1.17.5"]
# ///
"""Compare a lean and upright return in one breath with separate depth marks."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_calibration_mark_duration import packets_for_mark, rows_in_window
from benchmark_overrange_posture_setup import (
    MIN_PROBE_CHANGE,
    fit_overrange_checks,
    median_scores,
    score_readouts,
    simulate_posture,
    simulated_probes,
    two_pilot_clocks,
)
from benchmark_robust_posture_setup import simulated_setup, unpack_setup_marks
from polar_depth_posture import fit_two_lean_sizes, tilt_coordinates
from polar_voluntary_tracker import ANGLE_SEPARATION, anchor_rows
from reconstruct_pilot_feedback import ROOT
from threadpoolctl import threadpool_limits

MAX_RETURN_CHANGE = 0.08
MAX_SIDE_RETURN = 3 * ANGLE_SEPARATION
WINDOWS = ((0.15, 0.95), (1.60, 2.40), (3.05, 3.85))


def summarize_maneuver(table, maneuver, edge):
    sign = -1 if edge == 0 else 1
    observed_times, spans, angles, spreads = [], [], [], []
    for time, capture in maneuver:
        try:
            rows = anchor_rows(capture)
        except ValueError:
            return None
        values = sign * (table.levels(rows) - edge)
        observed_times.append(time)
        spans.append(float(np.median(values)))
        angles.append(float(np.median(tilt_coordinates(table.calibration, rows)[1])))
        spreads.append(float(np.ptp(np.quantile(values, (0.25, 0.75))) / 2))
    if (
        not np.isfinite(observed_times).all()
        or np.min(np.diff(observed_times)) <= 0
        or min(spans) < MIN_PROBE_CHANGE
        or abs(angles[2] - angles[0]) > MAX_SIDE_RETURN
        or abs(spans[2] - spans[0]) > MAX_RETURN_CHANGE
    ):
        return None
    baseline = float(np.interp(observed_times[1], observed_times[::2], spans[::2]))
    neutral = float(np.interp(observed_times[1], observed_times[::2], angles[::2]))
    return angles[1], neutral, spans[1] / baseline, max(spreads[::2]) / baseline


def bracketed_probe_values(table, captures, edge):
    left, right = (summarize_maneuver(table, held, edge) for held in captures)
    if left is None or right is None:
        return None
    if left[1] - left[0] < ANGLE_SEPARATION or right[0] - right[1] < ANGLE_SEPARATION:
        return None
    if abs(left[1] - right[1]) > MAX_SIDE_RETURN:
        return None
    sides = [left[0], (left[1] + right[1]) / 2, right[0]]
    if np.min(np.diff(sides)) < ANGLE_SEPARATION:
        return None
    return sides, np.array([left[2], 1, right[2]]), max(left[3], right[3])


def simulate_maneuver(clock, endpoint, lean, condition, repeat, rng):
    bursts, ends, confirmed = clock
    index = rng.integers(10, len(ends) - 25)
    start = rng.uniform(ends[index - 1], ends[index])
    _, time, arrival = packets_for_mark(bursts, ends, confirmed, start, duration=4)
    lean_envelope = np.interp(time, [0.95, 1.60, 2.40, 3.05], [0, 1, 1, 0])
    depth = endpoint + rng.normal(0, 0.005) + rng.uniform(-0.02, 0.02) * (time - 2)
    if condition == "between_holds":
        depth += 0.125 * np.sign(lean)
    if condition == "during_lean":
        depth += 0.125 * np.sign(lean) * lean_envelope
    if condition == "failed_return" and repeat and lean < 0 and endpoint < 0:
        depth -= 0.14 * np.interp(time, [2.40, 3.05], [0, 1])
    changing_gain = condition in ("true_gain", "failed_return")
    xyz = simulate_posture(
        depth,
        lean * lean_envelope,
        changing_gain,
        rng.normal(0, 0.00065, len(time)),
        rng.normal(0, 0.0004, len(time)),
    )
    held = []
    for lo, hi in WINDOWS:
        mask = rows_in_window(time, arrival, lo, hi)
        observed = float(np.median(time[mask])) if mask.any() else np.nan
        held.append((observed, xyz[mask]))
    return held


def simulated_maneuvers(clock, condition, rng):
    return [
        [
            [
                simulate_maneuver(clock, edge, lean, condition, repeat, rng)
                for lean in leans
            ]
            for edge in (-0.26, 1.26)
        ]
        for repeat, leans in enumerate(((-0.047, 0.047), (-0.043, 0.052)))
    ]


def report(data):
    clocks = two_pilot_clocks(data)
    setups = 48
    results = {}
    for condition, separate_condition in (
        ("true_gain", "changing_tail_gain"),
        ("between_holds", "repeated_depth_mismatch"),
        ("during_lean", "repeated_depth_mismatch"),
        ("failed_return", "changing_tail_gain"),
    ):
        runs = []
        for index in range(setups):
            clock = clocks[index % len(clocks)]
            rng = np.random.default_rng(5351 + index)
            marks = simulated_setup(clock, "fit_sweep", rng)
            models, choice = fit_two_lean_sizes(
                *unpack_setup_marks(marks), robust_fallback=True
            )
            table = models[choice["selected"]]
            separate = bracketed = table
            separate_accept = bracketed_accept = (False, False)
            eligible = choice["selected"] == "two_lean_sizes"
            if eligible:
                separate, separate_accept = fit_overrange_checks(
                    table, *simulated_probes(clock, separate_condition, rng)
                )
                bracketed, bracketed_accept = fit_overrange_checks(
                    table,
                    *simulated_maneuvers(clock, condition, rng),
                    read_probes=bracketed_probe_values,
                )
            scores = score_readouts(
                {"existing": table, "separate": separate, "bracketed": bracketed},
                condition in ("true_gain", "failed_return"),
            )
            runs.append(
                {
                    "eligible": eligible,
                    "separate_accept": separate_accept,
                    "bracketed_accept": bracketed_accept,
                    **scores,
                }
            )
        results[condition] = {
            "qualified_tables": sum(run["eligible"] for run in runs),
            "separate_accepted": [
                sum(run["separate_accept"][i] for run in runs) for i in range(2)
            ],
            "bracketed_accepted": [
                sum(run["bracketed_accept"][i] for run in runs) for i in range(2)
            ],
            "medians": median_scores(runs, ("existing", "separate", "bracketed")),
            "runs": runs,
        }
    return {"simulated_setups_per_condition": setups, "conditions": results}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    with threadpool_limits(1):
        print(json.dumps(report(cli.parse_args().data), indent=2, allow_nan=False))
