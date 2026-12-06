# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8", "pandas==3.0.1", "pyxdf==1.17.5"]
# ///
"""Test a single targeted Polar recapture for ambiguous setup posture shifts."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_calibration_mark_duration import quieter_anchor_window, sampled_pose
from benchmark_order_balanced_calibration import simulated_marks
from benchmark_overrange_posture_setup import (
    median_scores,
    score_readouts,
    two_pilot_clocks,
)
from benchmark_setup_posture_step import STEP_CASES
from benchmark_voluntary_anchors import posture_range_samples
from polar_upright_calibration import (
    ORDERS,
    fit_anchors,
    fit_setup_step,
    recheck_setup_endpoint,
)
from reconstruct_pilot_feedback import ROOT
from threadpoolctl import threadpool_limits


def repeat_capture(clock, pose, final_time, rng, depth_offset):
    def recapture(endpoint):
        stamps, arrivals, forward, sideways = sampled_pose(clock, pose[0], rng)
        xyz = posture_range_samples(
            endpoint + depth_offset, 0, "curved_shift", forward, sideways
        )
        rows, (lo, hi) = quieter_anchor_window(xyz, stamps, arrivals, 0, 1.5)
        used = (stamps >= lo) & (stamps <= hi) & (arrivals <= hi)
        elapsed = (float(np.median(stamps[used])) - 0.75) / 3
        return final_time + 1 + elapsed, rows

    return recapture


def score_setup(clock, order, condition, boundary, index, depth_offset):
    times, rows, pose = simulated_marks(
        clock,
        order,
        condition,
        np.random.default_rng(7630 + index),
        check_endpoints=True,
        step_mark=boundary,
    )
    args = (order, times[:6], rows[:6], times[-1], rows[-1])
    checks = list(zip(times[6:8], rows[6:8], strict=True))
    original, status = fit_anchors(*args, endpoint_checks=checks)
    baseline = original["endpoint_check"]
    step, first_boundary = (
        fit_setup_step(order, rows[:6], rows[-1], rows[6:8])
        if status["endpoints"] == "unqualified"
        else (None, None)
    )
    rechecked, decision = recheck_setup_endpoint(
        *args,
        checks,
        repeat_capture(
            clock, pose, times[-1], np.random.default_rng(9874 + index), depth_offset
        ),
    )
    alternatives = {
        "original": baseline,
        "single_step": step if first_boundary is not None else baseline,
        "rechecked": rechecked,
    }
    scores = score_readouts(
        {name: model for name, model in alternatives.items() if model is not None},
        False,
        lean_angles=(0, 0),
        jitter=pose[0],
        side_jitter=pose[1],
    )
    return {"unchecked_boundary": first_boundary, **decision, **scores}


def report(data):
    clocks = two_pilot_clocks(data)
    order = ORDERS["reversed_order"]
    results = {}
    cases = [(*case, 0) for case in STEP_CASES]
    cases.extend(
        [
            ("depth_error_repeats", "depth_shift", 4, 0.30),
            ("wrong_high_repeats", "wrong_high", 2, 0.40),
        ]
    )
    for label, condition, boundary, offset in cases:
        runs = [
            score_setup(clocks[i % len(clocks)], order, condition, boundary, i, offset)
            for i in range(48)
        ]
        names = ("original", "single_step", "rechecked")
        paired = [run for run in runs if all(name in run for name in names)]
        results[label] = {
            "repeated_low": sum(run["repeated_endpoint"] == 0 for run in runs),
            "repeated_high": sum(run["repeated_endpoint"] == 1 for run in runs),
            "choices": {
                status: sum(run["chosen"] == status for run in runs)
                for status in (
                    "original",
                    "original_after_repeat",
                    "step_confirmed",
                    "unqualified",
                )
            },
            "wrong_step_chosen": sum(
                run["boundary"] is not None
                and (condition == "depth_shift" or run["boundary"] != boundary)
                for run in runs
            ),
            "paired_scores_available": len(paired),
            "paired_medians": median_scores(paired, names),
            "runs": runs,
        }
    return {"simulated_setups_per_condition": 48, "conditions": results}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    with threadpool_limits(1):
        print(json.dumps(report(cli.parse_args().data), indent=2, allow_nan=False))
