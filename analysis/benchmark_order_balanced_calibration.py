# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8", "pandas==3.0.1", "pyxdf==1.17.5"]
# ///
"""Check whether reversing the order of upright depth marks separates slow drift."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_calibration_mark_duration import (
    packets_for_mark,
    quieter_anchor_window,
)
from benchmark_overrange_posture_setup import (
    median_scores,
    score_readouts,
    two_pilot_clocks,
)
from benchmark_voluntary_anchors import posture_range_samples
from polar_voluntary_tracker import ThreeLevelCalibration, anchor_rows, direction
from reconstruct_pilot_feedback import ROOT
from threadpoolctl import threadpool_limits

LEVELS = (0, 0.5, 1)
ORDERS = {
    "same_order": (*LEVELS, *LEVELS),
    "reversed_order": (*LEVELS, *reversed(LEVELS)),
}
DRIFT_TOLERANCE = 0.065


def fit_anchors(order, times, captures, final_time, final_middle):
    pairs = [np.flatnonzero(np.asarray(order) == level) for level in LEVELS]
    unit_rows = [anchor_rows(rows) for rows in captures]
    unit_rows = [
        rows / np.linalg.norm(rows, axis=1, keepdims=True) for rows in unit_rows
    ]
    points = np.array([np.median(rows, axis=0) for rows in unit_rows])
    final_middle = anchor_rows(final_middle)
    times = np.asarray(times)

    def fitted(correction, take=slice(None)):
        low, high = (
            np.vstack([unit_rows[i] + correction[i] for i in pair[take]])
            for pair in (pairs[0], pairs[2])
        )
        return ThreeLevelCalibration.fit(low, final_middle, high)

    no_correction = np.zeros_like(points)
    pooled = fitted(no_correction)
    first, last = np.asarray(pairs).T
    elapsed = times[last] - times[first]
    moved = points[last] - points[first]
    drift = elapsed @ moved / (elapsed @ elapsed)
    residual = np.linalg.norm(moved - elapsed[:, None] * drift, axis=1)
    breath_span = np.linalg.norm(
        points[pairs[2]].mean(axis=0) - points[pairs[0]].mean(axis=0)
    )
    tolerance = DRIFT_TOLERANCE * breath_span
    checked = pooled
    pairs_agree = bool(residual.max() <= tolerance)
    adjustment = (final_time - times)[:, None] * drift
    if pairs_agree:
        try:
            checked = fitted(adjustment)
        except ValueError:
            pairs_agree = False

    neutral = direction(np.median(final_middle, axis=0))
    middle_pair = points[pairs[1]]
    predicted = (middle_pair + adjustment[pairs[1]]).mean(axis=0)
    final_agrees = pairs_agree and bool(
        np.linalg.norm(predicted - neutral) <= tolerance
    )
    final_check = checked if final_agrees else pooled
    fallback = None if final_agrees else "pooled"
    if not final_agrees:
        distances = np.linalg.norm(middle_pair - neutral, axis=1)
        closest = int(distances.argmin())
        if distances[closest] <= tolerance and np.ptp(distances) > tolerance:
            try:
                final_check = fitted(no_correction, slice(closest, closest + 1))
            except ValueError:
                pass
            else:
                fallback = ("first", "second")[closest]
    return (
        {"pooled": pooled, "checked": checked, "final_check": final_check},
        {"pairs": pairs_agree, "final": final_agrees, "fallback": fallback},
    )


def simulate_captures(clock, order, condition, rng):
    bursts, ends, confirmed = clock
    index = rng.integers(10, len(ends) - 100)
    start = rng.uniform(ends[index - 1], ends[index])
    drift = rng.choice((-1, 1)) * rng.uniform(0.0025, 0.0035, size=2)
    stamps, captures = [], []
    for i, depth in enumerate((*order, 0.5)):
        _, stamp, arrival = packets_for_mark(bursts, ends, confirmed, start + 3 * i)
        elapsed = (stamp - 0.75) / 3 + i
        forward = rng.normal(0, 0.00055, len(stamp))
        sideways = rng.normal(0, 0.00035, len(stamp))
        if condition == "linear_drift":
            forward += elapsed * drift[0]
            sideways += elapsed * drift[1]
        if condition == "second_pass_depth_shift" and 3 <= i < 6:
            depth += 0.23
        if condition == "second_pass_span_shift" and 3 <= i < 6:
            depth = 0.5 + 1.45 * (depth - 0.5)
        rows = posture_range_samples(depth, 0, "curved_shift", forward, sideways)
        capture, (lo, hi) = quieter_anchor_window(rows, stamp, arrival, 0, 1.5)
        used = (stamp >= lo) & (stamp <= hi) & (arrival <= hi)
        stamps.append(float(np.median(elapsed[used])))
        captures.append(capture)
    pose = stamps[-1] * drift if condition == "linear_drift" else np.zeros(2)
    return (
        *fit_anchors(order, stamps[:-1], captures[:-1], stamps[-1], captures[-1]),
        pose,
    )


def report(data):
    clocks = two_pilot_clocks(data)
    count = 48
    results = {}
    for condition in (
        "settled",
        "linear_drift",
        "second_pass_depth_shift",
        "second_pass_span_shift",
    ):
        runs = []
        for i in range(count):
            readouts, accepted = {}, {}
            for name, order in ORDERS.items():
                rng = np.random.default_rng(7630 + i)
                models, accepted[name], pose = simulate_captures(
                    clocks[i % len(clocks)], order, condition, rng
                )
                readouts.update(
                    {f"{name}_{method}": model for method, model in models.items()}
                )
            scores = score_readouts(
                readouts,
                False,
                lean_angles=(0, 0),
                jitter=pose[0],
                side_jitter=pose[1],
            )
            runs.append({"accepted": accepted, **scores})
        results[condition] = {
            "check_counts": {
                name: {
                    "pairs": sum(run["accepted"][name]["pairs"] for run in runs),
                    "final": sum(run["accepted"][name]["final"] for run in runs),
                    "fallback_pass": sum(
                        run["accepted"][name]["fallback"] in ("first", "second")
                        for run in runs
                    ),
                }
                for name in ORDERS
            },
            "medians": median_scores(runs, tuple(readouts)),
            "runs": runs,
        }
    return {"simulated_setups_per_condition": count, "conditions": results}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    with threadpool_limits(1):
        print(json.dumps(report(cli.parse_args().data), indent=2, allow_nan=False))
