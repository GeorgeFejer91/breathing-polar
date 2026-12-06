# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8", "pandas==3.0.1", "pyxdf==1.17.5"]
# ///
"""Compare separate repeated Polar setup marks with simulated stable angle errors."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_calibration_mark_duration import (
    SCENARIO,
    calibration_poses,
    fit_and_score_marks,
    sampled_pose,
)
from benchmark_setup_packet_coverage import pilot_packet_clock
from benchmark_voluntary_anchors import posture_range_samples
from polar_voluntary_tracker import quieter_anchor_window
from reconstruct_pilot_feedback import ROOT, read_recording
from threadpoolctl import threadpool_limits

METHODS = {"single_capture": 54, "repeat_upright": 66, "repeat_every_pose": 162}
METRICS = ("signed_r", "worst_hold_error", "min_same_lean_gain")


def central_capture(captures):
    """Keep the original rows of the mark closest to the other two marks."""
    medians = np.array([np.median(rows, axis=0) for rows in captures])
    unit_directions = medians / np.linalg.norm(medians, axis=1, keepdims=True)
    distances = np.linalg.norm(
        unit_directions[:, None] - unit_directions[None, :], axis=2
    )
    return captures[int(distances.sum(axis=1).argmin())]


def simulate_setup(clock, condition, rng):
    """Give each capture its own packet timing and within-mark measurement noise."""
    single, repeat_upright, repeat_every_pose = {}, {}, {}
    persistent_offsets = rng.choice((-0.011, 0.011), size=3)
    for key, level, side, forward in calibration_poses(rng):
        _, depth, cue = key
        is_upright = cue == "upright"
        local_offsets = rng.random(3) < 0.25
        offsets = rng.choice((-0.011, 0.011), size=3) * local_offsets
        if condition == "settled" or (
            condition.startswith("upright") and not is_upright
        ):
            offsets = np.zeros(3)
        elif condition == "upright_persistent_offsets":
            offsets = np.repeat(persistent_offsets[depth], 3)
        captures = []
        for offset in offsets:
            t, arrival, dx, dy = sampled_pose(clock, forward + offset, rng)
            actual_level = level + rng.normal(0, 0.004)
            actual_side = side + rng.normal(0, 0.0007)
            xyz = posture_range_samples(actual_level, actual_side, SCENARIO, dx, dy)
            captures.append(quieter_anchor_window(xyz, t, arrival, 0, 1.5)[0])
        selected = central_capture(captures)
        single[key] = captures[0]
        repeat_upright[key] = selected if is_upright else captures[0]
        repeat_every_pose[key] = selected
    return dict(zip(METHODS, (single, repeat_upright, repeat_every_pose), strict=True))


def summarize(runs):
    matched = [run for run in runs if all("chosen" in row for row in run.values())]
    return {
        "common_successful_setups": len(matched),
        "by_method": {
            method: {
                "successful_setups": sum("chosen" in run[method] for run in runs),
                "sampled_marks": marks,
                "median_on_common_setups": {
                    metric: float(np.median([run[method][metric] for run in matched]))
                    if matched
                    else None
                    for metric in METRICS
                },
                "hold_error_p90_on_common_setups": (
                    float(
                        np.quantile(
                            [run[method]["worst_hold_error"] for run in matched], 0.9
                        )
                    )
                    if matched
                    else None
                ),
            }
            for method, marks in METHODS.items()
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
    conditions = {}
    for condition in (
        "settled",
        "upright_independent_offsets",
        "all_independent_offsets",
        "upright_persistent_offsets",
    ):
        rng = np.random.default_rng(8154)
        runs = [
            {
                method: fit_and_score_marks(marks)
                for method, marks in simulate_setup(
                    clocks[i % len(clocks)], condition, rng
                ).items()
            }
            for i in range(setups)
        ]
        conditions[condition] = {**summarize(runs), "runs": runs}
    return {"simulated_setups_per_condition": setups, "conditions": conditions}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data), indent=2, allow_nan=False))
