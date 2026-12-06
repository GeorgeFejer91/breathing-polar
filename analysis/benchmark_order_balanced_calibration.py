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


def unit_capture(capture):
    rows = anchor_rows(capture)
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    if np.any(norms <= 1e-8):
        raise ValueError("An upright mark needs a valid gravity direction")
    return rows / norms


def endpoint_error(calibration, rows):
    levels = [np.median(calibration.levels(capture)) for capture in rows]
    return float(np.max(np.abs(levels - np.array([0, 1]))))


def choose_endpoint_fit(checks, attempts, final_time, drift):
    times, captures = zip(*checks, strict=True)
    try:
        rows = [unit_capture(capture) for capture in captures]
    except ValueError:
        return "unqualified"
    errors = {}
    for name, calibration in attempts.items():
        observations = (
            [
                capture + (final_time - time) * drift
                for time, capture in zip(times, rows, strict=True)
            ]
            if name == "drift"
            else rows
        )
        error = endpoint_error(calibration, observations)
        if error <= DRIFT_TOLERANCE:
            errors[name] = error
    return min(errors, key=errors.get) if errors else "unqualified"


def fit_anchors(
    order, times, captures, final_time, final_middle, *, endpoint_checks=None
):
    pairs = [np.flatnonzero(np.asarray(order) == level) for level in LEVELS]
    unit_rows = [unit_capture(rows) for rows in captures]
    points = np.array([np.median(rows, axis=0) for rows in unit_rows])
    final_middle = anchor_rows(final_middle)
    times = np.asarray(times)

    def fitted(correction, take=slice(None)):
        low, high = (
            np.vstack([unit_rows[i] + correction[i] for i in pair[take]])
            for pair in (pairs[0], pairs[2])
        )
        try:
            return ThreeLevelCalibration.fit(low, final_middle, high)
        except ValueError:
            return None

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
        corrected = fitted(adjustment)
        if corrected is None:
            pairs_agree = False
        else:
            checked = corrected

    neutral = direction(np.median(final_middle, axis=0))
    middle_pair = points[pairs[1]]
    predicted = (middle_pair + adjustment[pairs[1]]).mean(axis=0)
    final_agrees = pairs_agree and bool(
        np.linalg.norm(predicted - neutral) <= tolerance
    )
    final_check = checked if final_agrees else pooled
    fallback = "pooled" if not final_agrees and pooled is not None else None
    distances = np.linalg.norm(middle_pair - neutral, axis=1)
    if not final_agrees:
        closest = int(distances.argmin())
        if distances[closest] <= tolerance and np.ptp(distances) > tolerance:
            candidate = fitted(no_correction, slice(closest, closest + 1))
            if candidate is not None:
                final_check = candidate
                fallback = ("first", "second")[closest]
    fits = {"pooled": pooled, "checked": checked, "final_check": final_check}
    outcomes = {"pairs": pairs_agree, "final": final_agrees, "fallback": fallback}
    if endpoint_checks is not None:
        attempts = {"drift": checked} if final_agrees else {}
        if pooled is not None and max(distances) <= tolerance:
            attempts["pooled"] = pooled
        for i, name in enumerate(("first", "second")):
            if distances[i] <= tolerance:
                candidate = fitted(no_correction, slice(i, i + 1))
                if candidate is not None:
                    attempts[name] = candidate
        choice = choose_endpoint_fit(endpoint_checks, attempts, final_time, drift)
        fits["endpoint_check"] = attempts.get(choice, final_check)
        outcomes["endpoints"] = choice
    return fits, outcomes


def simulate_captures(clock, order, condition, rng, *, check_endpoints=False):
    bursts, ends, confirmed = clock
    index = rng.integers(10, len(ends) - 100)
    start = rng.uniform(ends[index - 1], ends[index])
    drift = rng.choice((-1, 1)) * rng.uniform(0.0025, 0.0035, size=2)
    stamps, captures = [], []
    marks = (*order, 0, 1, 0.5) if check_endpoints else (*order, 0.5)
    for i, depth in enumerate(marks):
        _, stamp, arrival = packets_for_mark(bursts, ends, confirmed, start + 3 * i)
        elapsed = (stamp - 0.75) / 3 + i
        forward = rng.normal(0, 0.00055, len(stamp))
        sideways = rng.normal(0, 0.00035, len(stamp))
        if condition == "linear_drift":
            forward += elapsed * drift[0]
            sideways += elapsed * drift[1]
        if condition == "second_pass_depth_shift" and 3 <= i < 6:
            depth += 0.23
        if (
            condition
            in ("second_pass_span_shift", "repeat_wider_range", "mixed_range_check")
            and 3 <= i < 6
        ):
            depth = 0.5 + 1.45 * (depth - 0.5)
        if condition == "repeat_wider_range" and i in (6, 7):
            depth = 0.5 + 1.45 * (depth - 0.5)
        if condition == "mixed_range_check" and i in (6, 7):
            depth = (-0.1125, 1.225)[i - 6]
        rows = posture_range_samples(depth, 0, "curved_shift", forward, sideways)
        capture, (lo, hi) = quieter_anchor_window(rows, stamp, arrival, 0, 1.5)
        used = (stamp >= lo) & (stamp <= hi) & (arrival <= hi)
        stamps.append(float(np.median(elapsed[used])))
        captures.append(capture)
    pose = stamps[-1] * drift if condition == "linear_drift" else np.zeros(2)
    checks = (
        tuple(zip(stamps[6:8], captures[6:8], strict=True)) if check_endpoints else None
    )
    return (
        *fit_anchors(
            order,
            stamps[:6],
            captures[:6],
            stamps[-1],
            captures[-1],
            endpoint_checks=checks,
        ),
        pose,
    )


def report(data, *, check_endpoints=False):
    clocks = two_pilot_clocks(data)
    count = 48
    results = {}
    conditions = (
        "settled",
        "linear_drift",
        "second_pass_depth_shift",
        "second_pass_span_shift",
    )
    if check_endpoints:
        conditions += ("repeat_wider_range", "mixed_range_check")
    for condition in conditions:
        runs = []
        for i in range(count):
            readouts, accepted = {}, {}
            for name, order in ORDERS.items():
                rng = np.random.default_rng(7630 + i)
                models, accepted[name], pose = simulate_captures(
                    clocks[i % len(clocks)],
                    order,
                    condition,
                    rng,
                    check_endpoints=check_endpoints,
                )
                readouts.update(
                    {f"{name}_{method}": model for method, model in models.items()}
                )
            scores = score_readouts(
                {name: model for name, model in readouts.items() if model is not None},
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
            "medians": {
                name: median_scores([run for run in runs if name in run], (name,)).get(
                    name
                )
                for name in readouts
            },
            "runs": runs,
        }
        if check_endpoints:
            results[condition]["setup_coverage"] = {
                name: sum(name in run for run in runs) for name in readouts
            }
            results[condition]["endpoint_choices"] = {
                name: {
                    choice: sum(
                        run["accepted"][name]["endpoints"] == choice for run in runs
                    )
                    for choice in ("drift", "pooled", "first", "second", "unqualified")
                }
                for name in ORDERS
            }
    return {"simulated_setups_per_condition": count, "conditions": results}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    cli.add_argument(
        "--check-endpoints", action="store_true", help="add fresh low and high checks"
    )
    args = cli.parse_args()
    with threadpool_limits(1):
        print(
            json.dumps(
                report(args.data, check_endpoints=args.check_endpoints),
                indent=2,
                allow_nan=False,
            )
        )
