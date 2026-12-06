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
from polar_upright_calibration import ORDERS, fit_anchors
from reconstruct_pilot_feedback import ROOT
from threadpoolctl import threadpool_limits


def simulated_marks(
    clock, order, condition, rng, *, check_endpoints=False, step_mark=None
):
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
        if step_mark is not None and i >= step_mark:
            if condition == "depth_shift":
                depth += 0.30
            else:
                forward += 0.015
        if condition == "wrong_high" and i == 7:
            depth += 0.40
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
    if step_mark is not None and condition != "depth_shift":
        pose[0] = 0.015
    return stamps, captures, pose


def simulate_captures(
    clock, order, condition, rng, *, check_endpoints=False, equal_mark_weight=True
):
    stamps, captures, pose = simulated_marks(
        clock, order, condition, rng, check_endpoints=check_endpoints
    )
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
            equal_mark_weight=equal_mark_weight,
        ),
        pose,
    )


def report(data, *, check_endpoints=False, equal_mark_weight=True):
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
                    equal_mark_weight=equal_mark_weight,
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
    cli.add_argument(
        "--pool-samples",
        action="store_true",
        help="reproduce the original per-sample pooling",
    )
    args = cli.parse_args()
    with threadpool_limits(1):
        print(
            json.dumps(
                report(
                    args.data,
                    check_endpoints=args.check_endpoints,
                    equal_mark_weight=not args.pool_samples,
                ),
                indent=2,
                allow_nan=False,
            )
        )
