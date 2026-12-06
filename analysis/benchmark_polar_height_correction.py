# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "matplotlib==3.10.8", "numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5",
#     "scikit-learn==1.8.0", "scipy==1.17.1", "threadpoolctl==3.6.0",
# ]
# ///
"""Test whether off-path sideways tilt and acceleration magnitude recover height."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import (
    BASE,
    choose,
    read_pilots,
    replay_with_marked_rest,
    summarize,
)
from benchmark_breath_error_components import readout
from benchmark_marked_rest_offset import interval
from benchmark_off_path_control import hindsight_r
from benchmark_packet_coupling import pace_in_pilot_rests
from benchmark_polar_error_timescales import block_selection
from benchmark_polar_only import spans
from benchmark_quiet_discrimination import normalized_axes
from benchmark_quiet_levels import PRIMARY
from polar_posture_correction import fit_path
from polar_repeat_setup import HZ
from polar_stage_centers import components
from reconstruct_pilot_feedback import ROOT
from threadpoolctl import threadpool_limits

FEATURES = {"sideways": [0], "magnitude": [1], "joint": [0, 1]}
SOURCES = ("early rest", "setup repeat differences", "both")
WIDTHS = (1, HZ)
RECIPES = tuple(product(FEATURES, SOURCES, WIDTHS, (0.03, 0.20)))
ORIGINAL = tuple(
    f"{axes} · {source} · {width / HZ:g} s · {penalty:g}"
    for axes, source, width, penalty in RECIPES
)
NAMES = (
    BASE,
    *ORIGINAL,
    *(f"{name} · same correction at rest mark" for name in ORIGINAL),
)


def path_residual(setup, measured):
    """Use a fixed affine path, including beyond the setup heights."""
    center, slope = fit_path(setup)
    expected = center[1:] + (measured[:, :1] - center[0]) * slope
    return measured[:, 1:] - expected, slope


def fit_nuisance(groups, slope, penalty):
    """Estimate height coupled to off-path motion, keeping positive height gain."""
    centered = [(g - g.mean(axis=0)) / np.sqrt(len(g)) for g in groups]
    design = np.concatenate(centered)
    signal, aux = design[:, 0], design[:, 1:]
    scatter = aux.T @ aux
    regularizer = penalty * np.mean(np.diag(scatter))
    weights = np.linalg.lstsq(
        scatter + regularizer * np.eye(len(slope)), aux.T @ signal, rcond=1e-8
    )[0]
    limit = max(1.0, np.linalg.norm(weights) / 3.0, abs(weights @ slope) / 0.75)
    return weights / limit


def trailing_features(values, width):
    """Use available history since the last missing completed packet."""
    result = np.full_like(values, np.nan, dtype=float)
    for portion in spans(np.isfinite(values).all(axis=1)):
        part = values[portion]
        ends = np.arange(1, len(part) + 1)
        starts = np.maximum(0, ends - width)
        cumulative = np.vstack((np.zeros(part.shape[1]), np.cumsum(part, axis=0)))
        result[portion] = (cumulative[ends] - cumulative[starts]) / (ends - starts)[
            :, None
        ]
    return result


def one_second_means(rows):
    count = len(rows) // HZ
    blocks = rows[: count * HZ].reshape(count, HZ, rows.shape[1])
    return blocks[np.isfinite(blocks).all(axis=(1, 2))].mean(axis=1)


def fit_groups(height, residual, early_rest, setup):
    data = np.column_stack((height, residual))
    quiet = data[early_rest]
    rest = [
        one_second_means(quiet[i : i + 10 * HZ])
        for i in range(0, len(quiet) - 10 * HZ + 1, 10 * HZ)
    ]
    earlier, later = np.split(data[setup], 2)
    repeats = [one_second_means(later - earlier)]
    rest = [g for g in rest if len(g) >= 3]
    if not rest or len(repeats[0]) < 3:
        raise ValueError("Missing complete Polar rest and normal setup windows")
    return dict(zip(SOURCES, (rest, repeats, rest + repeats), strict=True))


def simulation():
    setup_height = np.linspace(0, 1, 200)
    setup = np.column_stack(
        (setup_height, 0.3 + 0.1 * setup_height, 1 - 0.2 * setup_height)
    )
    beta = np.array([0.72, 0.48])
    levels = np.array([-0.4, -0.34, 0.46, 1.4, 1.34, -0.4])
    true = np.repeat(levels, 4 * HZ)
    disturbance = np.random.default_rng(42).normal(0, 0.1, size=(len(true), 2))
    fit_height = 0.45 + disturbance @ beta
    fit_aux = np.array([0.3, 1.0]) + 0.45 * np.array([0.1, -0.2]) + disturbance
    fit_residual, slope = path_residual(setup, np.column_stack((fit_height, fit_aux)))
    weights = fit_nuisance([np.column_stack((fit_height, fit_residual))], slope, 0)
    # Keep a static nuisance within each hold, including both small deliberate steps.
    offsets = np.repeat(disturbance[: len(levels)], 4 * HZ, axis=0)
    measured = true + offsets @ beta
    aux = np.array([0.3, 1.0]) + true[:, None] * slope + offsets
    residual, _ = path_residual(setup, np.column_stack((measured, aux)))
    output = measured - trailing_features(residual, HZ) @ weights
    settled = output.reshape(len(levels), 4 * HZ)[:, HZ:]
    return {
        "measured_mae": float(np.mean(abs(measured - true))),
        "settled_max_error": float(np.max(abs(settled - levels[:, None]))),
        "settled_max_drift": float(np.max(np.ptp(settled, axis=1))),
        "settled_height": settled[:, 0].tolist(),
        "steady_gain_at_fixed_aux": float(1 + weights @ slope),
    }


def setup_geometry(timeline, tracker, settings):
    """Return original height and auxiliary axes together with their setup slices."""
    axes = normalized_axes(timeline, tracker, settings)
    points, _ = components(tracker, timeline.packet, timeline.xyz, timeline.clock)
    axes[:, 0] = (points @ tracker.direction) * (tracker.pause_gain * settings["gain"])
    start = timeline.windows[settings["gain_setup_trial"] - 1][-2]
    setup = interval(timeline.clock, start, start + 20)
    early_rest = interval(timeline.clock, *timeline.periods["pre_baseline"])
    if not np.isfinite(axes[setup]).all() or len(axes[setup]) != 20 * HZ:
        raise ValueError("Expected complete Polar setup")
    return axes, setup, early_rest


def report(data, replay):
    residuals, observations = {}, []

    def build(streams, timeline, parent, tracker, settings):
        baseline = readout(streams, timeline, parent, tracker, settings)[:, 1]
        axes, setup, early_rest = setup_geometry(timeline, tracker, settings)
        height = axes[:, 0]
        start = timeline.windows[settings["gain_setup_trial"] - 1][-2]
        residual, slope = path_residual(axes[setup], axes)
        residuals.clear()
        residuals.update(
            {width: trailing_features(residual, width) for width in WIDTHS}
        )
        groups = {
            w: fit_groups(height, residuals[w], early_rest, setup) for w in WIDTHS
        }
        ready = timeline.clock >= start + 20
        outputs, corrected_marks = [baseline], []
        for kind, source, width, penalty in RECIPES:
            columns = FEATURES[kind]
            fit_columns = [0, *(column + 1 for column in columns)]
            weights = fit_nuisance(
                [g[:, fit_columns] for g in groups[width][source]],
                slope[columns],
                penalty,
            )
            delta = residuals[width][:, columns] @ weights
            delta = np.where(ready & np.isfinite(delta), delta, 0.0)
            outputs.append(baseline - delta)
            corrected_marks.append(
                replay_with_marked_rest(
                    streams,
                    timeline,
                    parent - delta / settings["gain"],
                    baseline - delta,
                    settings,
                )
            )
        return np.column_stack((*outputs, *corrected_marks))

    def observe(trial, ticks, reference, wave):
        if trial.repeat < 5:
            return
        time = trial.elapsed_ms[trial.score_span] / 1000
        selected = block_selection(time, reference, wave[:, 0], 0).ravel()
        mean_error = (
            (wave[selected] - reference[selected, None])
            .reshape(-1, HZ, len(NAMES))
            .mean(axis=1)
        )
        predictors = np.column_stack([residuals[w][ticks] for w in WIDTHS])
        predictors = np.where(np.isfinite(predictors), predictors, 0)
        upper = hindsight_r(wave[:, 0], predictors, reference)
        observations.append((trial.pilot, np.mean(mean_error**2, axis=0), upper))

    pilots = read_pilots(
        data,
        replay,
        build,
        chronological=True,
        observe_trial=observe,
        fixed_columns=range(1 + len(ORIGINAL), len(NAMES)),
    )
    development, _ = summarize(pilots, True, names=NAMES)
    reserved, rests = summarize(pilots, False, names=NAMES)
    selected, _ = choose(development, names=NAMES)
    selected_joint, _ = choose(
        development, names=(BASE, *(n for n in NAMES if n.startswith("joint")))
    )
    joint = [n for n in NAMES if n.startswith("joint")]
    width = np.concatenate([r["motion"] for r in rests])
    error = np.concatenate([r["errors"] for r in rests])
    slow_mse = np.mean(
        [
            np.mean([m for p, m, _ in observations if p == wearer], axis=0)
            for wearer in (1, 2)
        ],
        axis=0,
    )
    for i, method in enumerate(NAMES):
        reserved[method]["quiet_joint_pass"] = int(
            ((width[:, i] <= PRIMARY) & (error[:, i] <= PRIMARY)).sum()
        )
        reserved[method]["one_second_level_rmse"] = float(np.sqrt(slow_mse[i]))
    comparison = tuple(
        dict.fromkeys(
            (
                BASE,
                selected,
                selected_joint,
                max(NAMES, key=lambda n: reserved[n]["paced"]["r"]),
                max(joint, key=lambda n: reserved[n]["paced"]["r"]),
                min(joint, key=lambda n: reserved[n]["one_second_level_rmse"]),
                min(NAMES, key=lambda n: reserved[n]["one_second_level_rmse"]),
            )
        )
    )
    for method in comparison:
        reserved[method]["pace"] = pace_in_pilot_rests(rests, NAMES.index(method))
    return {
        "baseline": "vibration-corrected tilt with live rest and gain",
        "earlier_selection": selected,
        "earlier_selection_joint_or_baseline": selected_joint,
        "reserved_trials": len(observations),
        "reserved": reserved,
        "comparison": comparison,
        "hindsight_r": float(
            np.mean(
                [
                    np.mean([u for p, _, u in observations if p == wearer])
                    for wearer in (1, 2)
                ]
            )
        ),
        "simulation": simulation(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
