# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8", "pandas==3.0.1", "pyxdf==1.17.5"]
# ///
"""Test an endpoint-checked correction for one posture change between setup marks."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_order_balanced_calibration import simulated_marks
from benchmark_overrange_posture_setup import (
    median_scores,
    score_readouts,
    two_pilot_clocks,
)
from polar_upright_calibration import ORDERS, fit_anchors, fit_setup_step
from reconstruct_pilot_feedback import ROOT
from threadpoolctl import threadpool_limits


def report(data):
    clocks = two_pilot_clocks(data)
    order = ORDERS["reversed_order"]
    results = {}
    for label, condition, boundary in (
        ("settled", "settled", None),
        ("step_before_first_high", "posture_step", 2),
        ("step_between_highs", "posture_step", 3),
        ("step_after_second_high", "posture_step", 4),
        ("step_before_last_low", "posture_step", 5),
        ("depth_shift_after_second_high", "depth_shift", 4),
        ("step_before_first_high_wrong_high_check", "wrong_high", 2),
    ):
        runs = []
        for i in range(48):
            times, rows, pose = simulated_marks(
                clocks[i % len(clocks)],
                order,
                condition,
                np.random.default_rng(7630 + i),
                check_endpoints=True,
                step_mark=boundary,
            )
            original, choice = fit_anchors(
                order,
                times[:6],
                rows[:6],
                times[-1],
                rows[-1],
                endpoint_checks=list(zip(times[6:8], rows[6:8], strict=True)),
            )
            qualified = choice["endpoints"] != "unqualified"
            model = original["endpoint_check"]
            candidate, step = (
                (None, None)
                if qualified
                else fit_setup_step(order, rows[:6], rows[-1], rows[6:8])
            )
            alternatives = {
                "original": model,
                "with_step": candidate if step is not None else model,
            }
            scores = score_readouts(
                {name: fit for name, fit in alternatives.items() if fit is not None},
                False,
                lean_angles=(0, 0),
                jitter=pose[0],
                side_jitter=pose[1],
            )
            runs.append(
                {
                    "original_qualified": qualified,
                    "first_mark_after_step": step,
                    **scores,
                }
            )
        matched = [run for run in runs if "original" in run and "with_step" in run]
        results[label] = {
            "original_qualified": sum(run["original_qualified"] for run in runs),
            "step_selected": sum(
                run["first_mark_after_step"] is not None for run in runs
            ),
            "correct_step_time": sum(
                condition != "depth_shift"
                and boundary is not None
                and run["first_mark_after_step"] == boundary
                for run in runs
            ),
            "with_step_available": sum("with_step" in run for run in runs),
            "paired_scores_available": len(matched),
            "paired_medians": median_scores(matched, ("original", "with_step")),
            "runs": runs,
        }
    return {"simulated_setups_per_condition": 48, "conditions": results}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    with threadpool_limits(1):
        print(json.dumps(report(cli.parse_args().data), indent=2, allow_nan=False))
