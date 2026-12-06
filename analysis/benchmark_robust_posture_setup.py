# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8", "pandas==3.0.1", "pyxdf==1.17.5"]
# ///
"""Compare robust Polar-only posture calibration on simulated lean errors."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from benchmark_calibration_mark_duration import (
    SCENARIO,
    calibration_poses,
    sampled_pose,
)
from benchmark_setup_packet_coverage import pilot_packet_clock
from benchmark_voluntary_anchors import (
    posture_range_samples,
    score_posture_range_readouts,
)
from polar_depth_posture import (
    combine_posture_repeats,
    fit_robust_posture_table,
    fit_two_lean_sizes,
    robust_fallback_selected,
    validate_posture_repeats,
)
from polar_voluntary_tracker import (
    POSTURE_PROMPTS,
    quieter_anchor_window,
)
from reconstruct_pilot_feedback import ROOT, read_recording
from threadpoolctl import threadpool_limits


def simulated_setup(clock, condition, rng):
    captures = {}
    for role, size in (
        ("fit", "near"),
        ("fit", "far"),
        ("repeat", "near"),
        ("repeat", "far"),
    ):
        for depth in range(3):
            captures[(f"{role}_{size}", depth)] = (
                rng.choice(tuple(POSTURE_PROMPTS)),
                rng.choice((-0.018, 0.018)),
            )
    marks = {}
    for key, level, side, forward in calibration_poses(rng):
        stage, depth, cue = key
        fault, deviation = captures.get((stage, depth), (None, 0))
        inject = condition == "both_sweeps" or (
            condition == "fit_sweep" and stage.startswith("fit")
        )
        t, arrival, dx, dy = sampled_pose(
            clock, forward + (deviation if inject and fault == cue else 0), rng
        )
        xyz = posture_range_samples(level, side, SCENARIO, dx, dy)
        marks[key], _ = quieter_anchor_window(xyz, t, arrival, 0, 1.5)
    return marks


def unpack_setup_marks(marks):
    def stage(role):
        return [
            {
                cue: rows
                for (label, i, cue), rows in marks.items()
                if label == role and i == depth
            }
            for depth in range(3)
        ]

    levels, repeat_levels = (
        [pose["upright"] for pose in stage(f"{role}_upright")]
        for role in ("fit", "repeat")
    )
    near, far, repeat_near, repeat_far = (
        stage(role) for role in ("fit_near", "fit_far", "repeat_near", "repeat_far")
    )
    return levels, near, far, repeat_levels, repeat_near, repeat_far


def score_setup(marks):
    levels, near, far, repeat_levels, repeat_near, repeat_far = unpack_setup_marks(
        marks
    )
    models, original = fit_two_lean_sizes(
        levels, near, far, repeat_levels, repeat_near, repeat_far
    )
    try:
        models["robust"] = fit_robust_posture_table(levels, near, far)
    except ValueError:
        models["robust"] = None
    augmented = validate_posture_repeats(
        models, repeat_levels, combine_posture_repeats(repeat_near, repeat_far)
    )
    standard, added = original["selected"], augmented["selected"]
    choices = {
        "existing": standard,
        "with_robust": added,
        "rescue_only": added if robust_fallback_selected(standard, added) else standard,
    }
    candidates = score_posture_range_readouts(
        {name: models[name] for name in set(choices.values())}, SCENARIO
    )
    return {
        "table_available": models["two_lean_sizes"] is not None,
        "robust_available": models["robust"] is not None,
        **{
            method: {"selected": name, **candidates[name]}
            for method, name in choices.items()
        },
    }


def report(data):
    clocks = []
    for meta in sorted((data / "xdf-csv").glob("*/metadata.json")):
        stamps, _, rate = read_recording(meta.parent)["Accelerometer"]
        clocks.append(pilot_packet_clock(stamps, rate))
    if len(clocks) != 2:
        raise ValueError("Expected both archived pilot exports")
    setups = 48
    results = {}
    for condition in ("settled", "fit_sweep", "both_sweeps"):
        rng = np.random.default_rng(9457)
        runs = [
            score_setup(simulated_setup(clocks[i % len(clocks)], condition, rng))
            for i in range(setups)
        ]
        results[condition] = {
            "table_available": sum(run["table_available"] for run in runs),
            "robust_available": sum(run["robust_available"] for run in runs),
            "summary": {
                method: {
                    "selected": dict(Counter(run[method]["selected"] for run in runs)),
                    "median_signed_r": float(
                        np.median([run[method]["signed_r"] for run in runs])
                    ),
                    "setups_at_least_0_90": sum(
                        run[method]["signed_r"] >= 0.9 for run in runs
                    ),
                    "median_gain": float(
                        np.median([run[method]["min_same_lean_gain"] for run in runs])
                    ),
                    "median_worst_hold_error": float(
                        np.median([run[method]["worst_hold_error"] for run in runs])
                    ),
                    "p90_worst_hold_error": float(
                        np.quantile(
                            [run[method]["worst_hold_error"] for run in runs], 0.9
                        )
                    ),
                    "worse_hold_error_than_existing": sum(
                        run[method]["worst_hold_error"]
                        > run["existing"]["worst_hold_error"] + 1e-8
                        for run in runs
                    ),
                }
                for method in ("existing", "with_robust", "rescue_only")
            },
            "runs": runs,
        }
    return {"simulated_setups_per_condition": setups, "conditions": results}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data), indent=2, allow_nan=False))
