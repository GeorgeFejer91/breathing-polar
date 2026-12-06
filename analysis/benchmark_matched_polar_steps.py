# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "matplotlib==3.10.8", "numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5",
#     "scikit-learn==1.8.0", "scipy==1.17.1", "threadpoolctl==3.6.0",
# ]
# ///
"""Match apparent Polar height steps with and without a simultaneous Vernier step."""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import recorded_rest_blocks
from benchmark_marked_rest_offset import interval
from benchmark_packet_coupling import levels
from benchmark_pilot_baselines import prepare_baselines
from benchmark_polar_only import packet_grid
from benchmark_quiet_levels import PRIMARY, TICKS, level_windows
from polar_repeat_setup import HZ, MAX_AGE
from polar_stage_centers import packet_static_level
from polar_vibration import REPLAY_RECIPE
from reconstruct_pilot_feedback import ROOT, read_recording
from scipy.optimize import linear_sum_assignment, linprog
from threadpoolctl import threadpool_limits
from verify_rest_gain_live import incremental_parent

MATCH_SIZE = 0.15
MATCH_SENSITIVITY = (0.075, MATCH_SIZE, 0.25)
QUIET_STEP_MAX = 0.05
MEAN_TICKS = HZ // 2
ACCEPTED_GAIN = (0.8, 1.2)
METHODS = ("direct tilt", "live rest + gain", "vibration-corrected tilt")


@dataclass(frozen=True)
class Step:
    block: str
    seconds: float
    polar: tuple[float, float, float]
    belt: float
    width: float


def window_steps(windows):
    """Use linear endpoint averages so the correction terms add up exactly."""
    return windows[:, -MEAN_TICKS:].mean(axis=1) - windows[:, :MEAN_TICKS].mean(axis=1)


def step_kind(step):
    full = step.polar[-1]
    if abs(full) < PRIMARY:
        return None
    if abs(step.belt) < QUIET_STEP_MAX and step.width <= PRIMARY:
        return "quiet"
    if abs(step.belt) >= PRIMARY and full * step.belt > 0:
        return "matching"
    return None


def match_steps(quiet, agreeing, max_difference):
    """Maximize coverage, then minimize total difference without reusing a comparison."""
    cost = np.full((len(quiet), len(agreeing) + len(quiet)), np.inf)
    cost[:, len(agreeing) :] = 1 + max_difference * len(quiet)
    for row, still in enumerate(quiet):
        for col, move in enumerate(agreeing):
            delta = abs(still.polar[-1] - move.polar[-1])
            if (
                still.block != move.block
                and still.polar[-1] * move.polar[-1] > 0
                and delta <= max_difference + 1e-12
            ):
                cost[row, col] = delta
    rows, cols = linear_sum_assignment(cost)
    return [
        (quiet[i], agreeing[j])
        for i, j in zip(rows, cols, strict=True)
        if j < len(agreeing)
    ]


def tolerance(step, quiet):
    if quiet:
        return step.belt - QUIET_STEP_MAX, step.belt + QUIET_STEP_MAX
    return tuple(sorted(step.belt * gain for gain in ACCEPTED_GAIN))


def available_blend(step, quiet):
    low, high = tolerance(step, quiet)
    return bool(min(step.polar) <= high and max(step.polar) >= low)


def shared_blend(quiet, agreeing, indices):
    """Allow the same convex blend at both ends of both recorded episodes."""
    a = np.array([quiet.polar, agreeing.polar])[:, indices]
    lower = [tolerance(quiet, True)[0], tolerance(agreeing, False)[0]]
    upper = [tolerance(quiet, True)[1], tolerance(agreeing, False)[1]]
    constraints = np.concatenate((a, -a))
    bounds = np.r_[upper, -np.asarray(lower)]
    fit = linprog(
        np.zeros(len(indices)),
        A_ub=constraints,
        b_ub=bounds,
        A_eq=np.ones((1, len(indices))),
        b_eq=[1.0],
        bounds=(0, 1),
        method="highs",
    )
    if fit.status == 2:
        return False
    if not fit.success or np.any(constraints @ fit.x > bounds + 1e-8):
        raise ValueError(f"Could not verify the convex blend: {fit.message}")
    return True


def compare_pair(quiet, agreeing):
    return {
        "belt_step_difference": abs(quiet.belt - agreeing.belt),
        "polar_step_difference": abs(quiet.polar[-1] - agreeing.polar[-1]),
        "separate_blends_can_pass_both": available_blend(quiet, True)
        and available_blend(agreeing, False),
        "same_direct_to_full_blend": shared_blend(quiet, agreeing, [0, 2]),
        "same_three_way_blend": shared_blend(quiet, agreeing, [0, 1, 2]),
    }


def summarize(windows):
    quiet = [w for w in windows if step_kind(w) == "quiet"]
    agreeing = [w for w in windows if step_kind(w) == "matching"]
    paired = {}
    primary = []
    for delta in MATCH_SENSITIVITY:
        pairs = match_steps(quiet, agreeing, delta)
        comparisons = [compare_pair(*pair) for pair in pairs]
        paired[str(delta)] = {
            "pairs": len(pairs),
            "separate_blends_can_pass_both": sum(
                c["separate_blends_can_pass_both"] for c in comparisons
            ),
            "same_direct_to_full_blend": sum(
                c["same_direct_to_full_blend"] for c in comparisons
            ),
            "same_three_way_blend": sum(c["same_three_way_blend"] for c in comparisons),
        }
        if delta == MATCH_SIZE:
            primary = [
                {"quiet": asdict(still), "matching": asdict(move), **result}
                for (still, move), result in zip(pairs, comparisons, strict=True)
            ]
    return {
        "covered_four_second_windows": len(windows),
        "apparent_steps_during_vernier_quiet": len(quiet),
        "same_direction_material_steps": len(agreeing),
        "quiet_step_pass_by_readout": {
            method: sum(abs(w.polar[i] - w.belt) <= QUIET_STEP_MAX for w in quiet)
            for i, method in enumerate(METHODS)
        },
        "quiet_step_feasible_with_any_blend": sum(
            available_blend(w, True) for w in quiet
        ),
        "quiet_step_examples": [
            {
                "block": w.block,
                "start_s": w.seconds,
                "vernier_step": w.belt,
                "direct_tilt_step": w.polar[0],
                "timing_step": w.polar[1] - w.polar[0],
                "vibration_step": w.polar[2] - w.polar[1],
                "vibration_corrected_step": w.polar[2],
            }
            for w in quiet
        ],
        "pairs_by_max_apparent_step_difference": paired,
        "matched_steps": primary,
    }


def collect(streams, settings):
    timeline, belt = prepare_baselines(streams)
    parent, tracker = incremental_parent(timeline)
    base, vibration = levels(
        timeline, streams, parent, settings, tilt_training=True, recipe=REPLAY_RECIPE
    ).T
    xyz, fresh, _ = packet_grid(
        timeline.packet, timeline.xyz, timeline.clock, max_age=MAX_AGE
    )
    direct = np.where(
        fresh, settings["gain"] * packet_static_level(tracker, xyz), np.nan
    )
    tracks = np.column_stack((direct, base, vibration, belt))
    windows = []
    for block, start, stop in recorded_rest_blocks(streams, timeline):
        if block == "9":
            continue
        part = interval(timeline.clock, start, stop)
        w = level_windows(
            block,
            stop - start,
            timeline.clock[part] - start,
            belt[part],
            vibration[part],
            streams["Respiration"][0] - start,
            timeline.packet - start,
            TICKS,
        )
        closed = [row for row in w if row.start_s >= 10 and np.isfinite(row.mae)]
        indices = np.array([row.first for row in closed], dtype=int)[
            :, None
        ] + np.arange(TICKS)
        paired = tracks[part][indices]
        if not np.isfinite(paired).all():
            raise ValueError("An eligible interval is missing a same-clock comparison")
        for row, change in zip(closed, window_steps(paired), strict=True):
            windows.append(
                Step(
                    block,
                    row.start_s,
                    tuple(map(float, change[:3])),
                    float(change[3]),
                    row.belt_motion,
                )
            )
    return windows


def simulation():
    """A modeled hinge displacement and rigid lean can have identical XYZ input."""
    t = np.arange(400) / 100
    change = np.interp(t, [0.0, 1.0, 1.8, 4], [0.0, 0.0, 0.18, 0.18])
    idle = np.zeros_like(change)

    def packets(breath, lean):
        angle = 0.06 * (breath + lean)
        xyz = 1000 * np.column_stack(
            (np.sin(angle), np.zeros_like(angle), np.cos(angle))
        )
        return np.rint(xyz).astype(np.int16)

    quiet = Step("lean", 0, (0.18, 0.18, 0.18), 0.0, 0.0)
    agreeing = Step("breath", 0, (0.18, 0.18, 0.18), 0.18, 0.18)
    return {
        "same_quantized_xyz": bool(
            np.array_equal(packets(idle, change), packets(change, idle))
        ),
        "quiet_reference_step": quiet.belt,
        "moving_reference_step": agreeing.belt,
        "minimax_endpoint_error_for_identical_input": (agreeing.belt - quiet.belt) / 2,
        "one_common_output_step_can_pass": tolerance(quiet, True)[1]
        >= tolerance(agreeing, False)[0],
        "timing_only_artifact_control_can_pass": shared_blend(
            Step("timing", 0, (0, 0.18, 0.18), 0.0, 0.0), agreeing, [0, 2]
        ),
    }


def report(data, replay):
    setup = json.loads((replay / "pilot-rest-gain.json").read_bytes())["pilots"]
    files = sorted(data.glob("*/metadata.json"))
    if len(files) != 2:
        raise ValueError("Expected the two original Polar and Vernier recordings")
    return {
        "pilots": [
            summarize(collect(read_recording(path.parent), setup[str(p)]))
            for p, path in enumerate(files, 1)
        ],
        "simulation": simulation(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
