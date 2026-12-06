# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8", "pandas==3.0.1", "threadpoolctl==3.6.0"]
# ///
"""Test separate causal posture corrections on each side of the Polar rest position."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import BASE, choose, read_pilots, summarize
from benchmark_joint_correction import turn_limits
from benchmark_marked_rest_offset import interval
from benchmark_packet_coupling import pace_in_pilot_rests
from benchmark_polar_height_correction import one_second_means
from benchmark_polar_pose_steps import (
    HALF_STEP_METHOD,
    pose_replay_episodes,
    pose_replay_inputs,
)
from benchmark_quiet_levels import PRIMARY
from benchmark_volitional_feedback import belt_extrema
from polar_pose_step import (
    HALF_STEP_THRESHOLD,
    HISTORY_LENGTH,
    WINDOW,
    fit_sideways_coupling,
    pose_steps,
)
from polar_repeat_setup import HZ
from polar_stage_centers import components
from reconstruct_pilot_feedback import ROOT
from threadpoolctl import threadpool_limits

PENALTIES = (0.03, 0.30)
RECIPES = tuple(
    product(PENALTIES, ("original detector", "direction-specific detector"), (0.5, 1.0))
)
NAMES = (
    BASE,
    HALF_STEP_METHOD,
    *(
        f"bend penalty {penalty:g} · {detector} · strength {strength:g}"
        for penalty, detector, strength in RECIPES
    ),
)


def sides(displacement):
    return np.stack((np.minimum(displacement, 0), np.maximum(displacement, 0)), axis=-1)


def fit_profile(height, side, baseline, penalty):
    """Fit signed hinge slopes to rest deviations within complete 30-second blocks."""
    data = np.column_stack((height, side))
    blocks = [
        one_second_means(data[start : start + 30 * HZ])
        for start in range(0, len(data) - 30 * HZ + 1, 30 * HZ)
    ]
    blocks = [block for block in blocks if len(block) >= 5]
    if not blocks:
        raise ValueError("No complete Polar rest group for the directional fit")
    center = float(np.median(np.concatenate(blocks)[:, 1]))
    rows = []
    for block in blocks:
        basis = np.column_stack((block[:, 0], sides(block[:, 1] - center)))
        rows.append((basis - basis.mean(axis=0)) / np.sqrt(len(block)))
    y, *columns = np.concatenate(rows).T
    design = np.column_stack(columns)
    gram = design.T @ design
    scale = np.trace(gram)
    if scale <= 1e-10:
        return center, np.full(2, baseline)
    prior = 0.05 * scale
    different = np.array([1.0, -1.0])
    normal = gram + prior * np.eye(2) + penalty * scale * np.outer(different, different)
    slopes = np.linalg.solve(normal, design.T @ y + prior * baseline)
    return center, np.clip(slopes, -3.0, 3.0)


def pose_bias(side, profile):
    center, slopes = profile
    return sides(np.asarray(side) - center) @ slopes


def gate_slopes(side, profile):
    """Use the predicted height difference across the detector's two completed windows."""
    if len(side) < HISTORY_LENGTH:
        return np.empty(0)
    history = np.lib.stride_tricks.sliding_window_view(side, HISTORY_LENGTH)
    older = np.median(history[:, :WINDOW], axis=1)
    newer = np.median(history[:, -WINDOW:], axis=1)
    change = newer - older
    return np.divide(
        pose_bias(newer, profile) - pose_bias(older, profile),
        change,
        out=np.zeros_like(change),
        where=np.isfinite(change) & (abs(change) > 1e-8),
    )


def readouts(side, measured, anchor, base_coupling, profiles):
    symmetric, steps = pose_steps(
        side, anchor, HALF_STEP_THRESHOLD, height=measured, coupling=base_coupling
    )
    poses = {
        penalty: pose_steps(
            side,
            anchor,
            HALF_STEP_THRESHOLD,
            height=measured,
            coupling=gate_slopes(side, profile),
        )
        for penalty, profile in profiles.items()
    }
    bends = []
    counts = [0, len(steps)]
    for penalty, detector, strength in RECIPES:
        pose, ticks = (
            (symmetric, steps) if detector == "original detector" else poses[penalty]
        )
        profile = profiles[penalty]
        bias = pose_bias(pose, profile) - pose_bias(anchor, profile)
        bends.append(measured - strength * bias)
        counts.append(len(ticks))
    return np.column_stack(
        (measured, measured - 0.5 * (symmetric - anchor) * base_coupling, *bends)
    ), counts


def build_levels(streams, timeline, parent, tracker, settings, diagnostics):
    fixed, side, coupling = pose_replay_inputs(
        streams, timeline, parent, tracker, settings
    )
    points, _ = components(tracker, timeline.packet, timeline.xyz, timeline.clock)
    height = (points @ tracker.direction) * (tracker.pause_gain * settings["gain"])
    early = interval(timeline.clock, *timeline.periods["pre_baseline"])
    profiles = {
        penalty: fit_profile(height[early], side[early], coupling, penalty)
        for penalty in PENALTIES
    }
    bank = np.repeat(fixed[:, None], len(NAMES), axis=1)
    episodes = []
    for kind, identifier, take, rest in pose_replay_episodes(
        streams, timeline, fixed, side
    ):
        anchor = float(np.median(side[rest]))
        bank[take], counts = readouts(
            side[take], fixed[take], anchor, coupling, profiles
        )
        episodes.append((kind, identifier, counts))
    diagnostics.append(
        {
            "symmetric_coupling": coupling,
            "gain_by_direction": {
                str(penalty): slopes.tolist()
                for penalty, (_, slopes) in profiles.items()
            },
            "episodes": episodes,
        }
    )
    return bank


def simulations():
    time = np.arange(240) / HZ
    shape = np.interp(
        time,
        [0, 1, 2, 6, 6.4, 10.4, 11.4, 15.4, 15.8, 24],
        [0.2, 0.2, 1.4, 1.4, 1.46, 1.46, -0.5, -0.5, -0.56, -0.56],
    )
    side = np.interp(time, [0, 3, 3.3, 12, 12.3, 24], [0, 0, 1.4, 1.4, -1.4, -1.4])
    training = np.tile(np.r_[np.linspace(-1.4, 1.4, 15), np.linspace(1.4, -1.4, 15)], 6)
    training = np.repeat(training, HZ)
    actual = (0.0, np.array([0.3, 0.8]))
    height = pose_bias(training, actual)
    coupling = fit_sideways_coupling(height, training)
    profiles = {
        penalty: fit_profile(height, training, coupling, penalty)
        for penalty in PENALTIES
    }
    exposed = shape + pose_bias(side, actual)
    waves, counts = readouts(side, exposed, 0, coupling, profiles)
    samples = np.array([np.arange(start, start + HZ) for start in (50, 90, 144, 188)])
    result = {}
    for i, method in enumerate(NAMES):
        y = waves[:, i]
        result[method] = {
            "detected_steps": counts[i],
            "settled_mae": float(np.mean(abs(y[samples] - shape[samples]))),
            "maximum_settled_width": float(np.ptp(y[samples], axis=1).max()),
            "height_removed_if_level_change_was_voluntary": float(
                np.mean(abs(y[samples] - exposed[samples]))
            ),
            "high_continuation": float(np.median(y[90:100]) - np.median(y[50:60])),
            "low_continuation": float(np.median(y[188:198]) - np.median(y[144:154])),
        }
    return result


def report(data, replay):
    diagnostics, turns_passed = [], []

    def build(streams, timeline, parent, tracker, settings):
        return build_levels(streams, timeline, parent, tracker, settings, diagnostics)

    def observe(trial, _ticks, reference, wave):
        if trial.repeat < 5:
            return
        span = np.ptp(np.quantile(reference, (0.05, 0.95)))
        matrix, upper = turn_limits(
            wave[:, 0], reference, belt_extrema(reference, span)
        )
        turns_passed.append(
            np.all(matrix @ (wave - wave[:, :1]) <= upper[:, None] + 1e-10, axis=0)
        )

    pilots = read_pilots(
        data,
        replay,
        build,
        chronological=True,
        observe_trial=observe,
        fixed_columns=range(len(NAMES)),
    )
    development, _ = summarize(pilots, True, names=NAMES)
    selected, eligible = choose(development, names=NAMES)
    reserved, rests = summarize(pilots, False, names=NAMES)
    quiet = np.concatenate(
        [(row["errors"] <= PRIMARY) & (row["motion"] <= PRIMARY) for row in rests]
    )
    for i, method in enumerate(NAMES):
        reserved[method]["quiet_pass"] = int(quiet[:, i].sum())
        reserved[method]["joint_turn_trials"] = int(
            np.sum(np.asarray(turns_passed)[:, i])
        )
        reserved[method]["pace"] = pace_in_pilot_rests(rests, i)
    return {
        "development_trials": sum(
            repeat < 5 for paced, _ in pilots for repeat, _ in paced
        ),
        "reserved_trials": len(turns_passed),
        "selected": selected,
        "eligible": eligible,
        "reserved": reserved,
        "polar_setup": diagnostics,
        "simulation": simulations(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
