# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8", "pandas==3.0.1"]
# ///
"""Estimate a fixed Polar offset at the first and later observed turning points."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import BASE, choose, read_pilots, summarize
from benchmark_off_path_control import hindsight_r
from benchmark_packet_coupling import pace_in_pilot_rests
from benchmark_polar_cycle_offsets import observed_turns
from benchmark_polar_error_timescales import block_selection
from benchmark_polar_height_correction import (
    FEATURES,
    WIDTHS,
    fit_groups,
    fit_nuisance,
    path_residual,
    setup_geometry,
    trailing_features,
)
from benchmark_polar_pose_steps import (
    HALF_STEP_METHOD,
    pose_replay_episodes,
    pose_replay_inputs,
)
from benchmark_quiet_levels import PRIMARY
from polar_pose_step import HALF_STEP_THRESHOLD, pose_steps
from polar_repeat_setup import HZ
from reconstruct_pilot_feedback import ROOT
from threadpoolctl import threadpool_limits

SOURCES = ("early rest", "setup repeat differences")
TIMING = ("continuous", "extremum", "confirmation")
BASELINE = (BASE, HALF_STEP_METHOD)
MODELS = tuple(product(FEATURES, SOURCES, WIDTHS))
RECIPES = tuple(product(MODELS, TIMING, (0.50, 1.00)))
NAMES = (
    *BASELINE,
    *(
        f"{axes} · {source} · {width / HZ:g} s · {when} · {fraction:.2f}"
        for (axes, source, width), when, fraction in RECIPES
    ),
)


def frozen_models(axes, setup, early_rest):
    """Fit the same Polar-only geometry and positive-gain correction for all timings."""
    residual, slopes = path_residual(axes[setup], axes)
    history = {width: trailing_features(residual, width) for width in WIDTHS}
    fit = {
        width: fit_groups(axes[:, 0], series, early_rest, setup)
        for width, series in history.items()
    }
    models = {}
    for model in MODELS:
        axes_name, source, width = model
        columns = FEATURES[axes_name]
        fit_columns = [0, *(column + 1 for column in columns)]
        weights = fit_nuisance(
            [group[:, fit_columns] for group in fit[width][source]],
            slopes[columns],
            0.10,
        )
        models[model] = history[width][:, columns] @ weights
    return models, np.column_stack([history[width] for width in WIDTHS])


def apply_schedule(proposal, turns, when):
    """Use only the last finite proposal whose update has already occurred."""
    trace = proposal
    if when != "continuous":
        trace = np.full_like(proposal, np.nan)
        for _, observed, confirmed, _ in turns:
            trace[confirmed] = proposal[observed if when == "extremum" else confirmed]
    latest = np.maximum.accumulate(
        np.where(np.isfinite(trace), np.arange(len(trace)), -1)
    )
    return np.where(latest >= 0, trace[latest], 0.0)


def episode_bank(time, height, side, anchor, coupling, models, rest, take):
    step, _ = pose_steps(
        side, anchor, HALF_STEP_THRESHOLD, height=height, coupling=coupling
    )
    turns = tuple(observed_turns(time, height, side))
    bank = [height, height - 0.5 * (step - anchor) * coupling]
    anchor_relative = {
        key: proposal[take] - np.median(proposal[rest])
        for key, proposal in models.items()
    }
    offsets = {
        (key, when): apply_schedule(proposal, turns, when)
        for key, proposal in anchor_relative.items()
        for when in TIMING
    }
    bank.extend(
        height - fraction * offsets[key, when] for key, when, fraction in RECIPES
    )
    return np.column_stack(bank), turns


def report(data, replay):
    slow_errors = []
    changed_trials = np.zeros(len(NAMES), dtype=int)
    first_turn_counts = np.zeros(len(NAMES), dtype=int)
    first_ticks = {}
    first_turn_trials = 0
    predictors = {}
    hindsight = []

    def build(streams, timeline, parent, tracker, settings):
        axes, setup, early = setup_geometry(timeline, tracker, settings)
        models, history = frozen_models(axes, setup, early)
        fixed, side, coupling = pose_replay_inputs(
            streams, timeline, parent, tracker, settings
        )
        bank = np.repeat(fixed[:, None], len(NAMES), axis=1)
        first_ticks.clear()
        predictors.clear()
        predictors.update({when: np.zeros_like(history) for when in TIMING})
        for kind, identifier, take, rest in pose_replay_episodes(
            streams, timeline, fixed, side
        ):
            if take.start < setup.stop:
                continue
            bank[take], turns = episode_bank(
                timeline.clock[take],
                fixed[take],
                side[take],
                float(np.median(side[rest])),
                coupling,
                models,
                rest,
                take,
            )
            if kind != "trial":
                continue
            centered = history[take] - np.median(history[rest], axis=0)
            for when, trace in predictors.items():
                trace[take] = np.column_stack(
                    [apply_schedule(axis, turns, when) for axis in centered.T]
                )
            if turns:
                first = turns[0][2]
                first_ticks[identifier] = (take.start + first, bank[take.start + first])
        return bank

    def observe(trial, ticks, reference, wave):
        nonlocal first_turn_trials
        if trial.repeat < 5:
            return
        time = trial.elapsed_ms[trial.score_span] / 1000
        keep = block_selection(time, reference, wave[:, 0], 0).ravel()
        errors = (
            (wave[keep] - reference[keep, None])
            .reshape(-1, HZ, len(NAMES))
            .mean(axis=1)
        )
        slow_errors.append((trial.pilot, np.mean(errors**2, axis=0)))
        hindsight.append(
            (
                trial.pilot,
                {
                    when: hindsight_r(wave[:, 0], trace[ticks], reference)
                    for when, trace in predictors.items()
                },
            )
        )
        changed_trials[:] += np.any(np.abs(wave - wave[:, :1]) >= 0.01, axis=0)
        first = first_ticks.get(trial.number)
        if first is not None and first[0] <= ticks[-1]:
            first_turn_trials += 1
            first_turn_counts[:] += np.abs(first[1] - first[1][0]) >= 0.01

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
    scores, rests = summarize(pilots, False, names=NAMES)
    slow_rmse = np.sqrt(
        np.mean(
            [
                np.mean([error for p, error in slow_errors if p == pilot], axis=0)
                for pilot in (1, 2)
            ],
            axis=0,
        )
    )
    quiet_mae = np.concatenate([r["errors"] for r in rests])
    quiet_motion = np.concatenate([r["motion"] for r in rests])
    for i, name in enumerate(NAMES):
        scores[name]["quiet_pass"] = int(
            np.sum((quiet_mae[:, i] <= PRIMARY) & (quiet_motion[:, i] <= PRIMARY))
        )
        scores[name]["pace"] = pace_in_pilot_rests(rests, i)
        scores[name]["one_second_rmse"] = float(slow_rmse[i])
        scores[name]["changed_reserved_trials"] = int(changed_trials[i])
        scores[name]["first_turn_changes"] = int(first_turn_counts[i])
    return {
        "development_trials": sum(
            repeat < 5 for paced, _ in pilots for repeat, _ in paced
        ),
        "reserved_trials": len(slow_errors),
        "reserved_trials_with_first_turn": first_turn_trials,
        "selected": selected,
        "eligible": eligible,
        "hindsight_linear_bound": {
            when: float(
                np.mean(
                    [
                        np.mean(
                            [results[when] for p, results in hindsight if p == pilot]
                        )
                        for pilot in (1, 2)
                    ]
                )
            )
            for when in TIMING
        },
        "highest_reserved_by_timing": {
            when: max(
                (
                    name
                    for name, (_, timing, _) in zip(
                        NAMES[len(BASELINE) :], RECIPES, strict=True
                    )
                    if timing == when
                ),
                key=lambda name: scores[name]["paced"]["r"],
            )
            for when in TIMING
        },
        "scores": scores,
        "simulation": simulation(),
    }


def simulation():
    time = np.arange(500) / HZ
    levels = np.interp(
        time,
        (0, 3, 5, 9.5, 13, 17, 21, 24),
        (0.25, 0.85, 0.25, 0.95, 0.25, 0.9, 0.25, 1.40),
    )
    levels[time >= 29] += 0.12
    levels[time >= 38] = -0.30
    slope = np.array([0.3, -0.2])
    coupling = np.array([0.65, 0.42])

    def readings(truth, nuisance):
        return np.column_stack(
            (truth + nuisance @ coupling, truth[:, None] * slope + nuisance)
        )

    setup_height = np.linspace(0, 1, 200)
    setup = readings(setup_height, np.zeros((200, 2)))
    changes = np.random.default_rng(42).normal(0, 0.25, size=(100, 2))
    quiet = readings(np.full(100, 0.4), changes)
    quiet_residual, learned_slope = path_residual(setup, quiet)
    weights = fit_nuisance(
        [np.column_stack((quiet[:, 0], quiet_residual))], learned_slope, 0
    )
    nuisance = np.broadcast_to(np.array([0.80, 0.30]), (len(time), 2))
    biased = readings(levels, nuisance)
    measured = {
        "fixed starting lean": (biased, levels),
        "deliberate change with same sensor readings": (biased, biased[:, 0]),
        "deliberate change following the setup path": (
            readings(levels, np.zeros_like(nuisance)),
            levels,
        ),
        "lean starts during a hold": (
            readings(levels, np.where(time[:, None] >= 34, nuisance, 0)),
            levels,
        ),
    }
    report = {}
    for name, (signal, truth) in measured.items():
        residual, _ = path_residual(setup, signal)
        turns = tuple(observed_turns(time, signal[:, 0], signal[:, 1]))
        first = turns[0][2]
        result = report[name] = {"first_turn_confirmation_s": time[first]}
        for when in TIMING:
            output = signal[:, 0] - apply_schedule(residual @ weights, turns, when)
            high = (time >= 30) & (time < 34)
            low = (time >= 42) & (time < 46)
            partial = (time >= 34.1) & (time < 37.9)
            rise = np.searchsorted(time, (28.8, 29.5))
            result[when] = {
                "error_before_first_turn": float(output[first - 1] - truth[first - 1]),
                "error_at_first_turn": float(output[first] - truth[first]),
                "high_hold_mae": float(np.mean(abs(output[high] - truth[high]))),
                "low_hold_mae": float(np.mean(abs(output[low] - truth[low]))),
                "high_hold_width": float(np.ptp(output[high])),
                "low_hold_width": float(np.ptp(output[low])),
                "voluntary_high_rise": float(np.diff(output[rise])[0]),
                "late_high_hold_mae": float(
                    np.mean(abs(output[partial] - truth[partial]))
                ),
            }
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
