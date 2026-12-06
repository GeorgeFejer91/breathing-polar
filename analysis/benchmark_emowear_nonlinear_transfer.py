# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib==3.10.8", "numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5", "scikit-learn==1.8.0", "scipy==1.17.1", "threadpoolctl==3.6.0"]
# ///
"""Transfer nonlinear off-axis level and motion corrections to Polar without belt setup."""

import argparse
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from benchmark_adaptive_feedback import read_pilots, replay_with_marked_rest, summarize
from benchmark_emowear_to_polar import archive_signals, h10_signals, period_moments
from benchmark_emowear_transfer import (
    MAX_TRAINING_ID,
    choose_population_axis,
    load_records,
)
from benchmark_joint_correction import turn_limits
from benchmark_packet_coupling import pace_in_pilot_rests
from benchmark_polar_height_correction import path_residual
from benchmark_polar_history_forecast import causal_history
from benchmark_quiet_levels import PRIMARY
from benchmark_stillness_transfer import score_window
from benchmark_volitional_feedback import belt_extrema
from polar_repeat_setup import HZ
from reconstruct_pilot_feedback import ROOT
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

ANGLES = np.arange(8) * (np.pi / 8)
DIRECTIONS = np.repeat(np.column_stack((np.cos(ANGLES), np.sin(ANGLES))), 3, axis=0)
KNOTS = np.tile([-1.0, 0.0, 1.0], len(ANGLES))
STATIC_COUNT = len(KNOTS)
RECIPES = ("height only", "motion only", "joint")
BASE = "vibration-corrected tilt"
FITS = (*RECIPES, *(f"48 wearers · {recipe}" for recipe in RECIPES))
RECENTERED = (0, 2, 3, 5)
NAMES = (BASE, *FITS, *(f"{FITS[i]} · corrected rest mark" for i in RECENTERED))


class Person(NamedTuple):
    base: np.ndarray
    reference: np.ndarray
    fields: tuple
    periods: list


def design(signals, setup):
    if len(setup) < 2 or not np.isfinite(setup).all() or np.ptp(setup[:, 0]) <= 1e-8:
        raise ValueError(
            "The Polar setup path needs finite measurements spanning distinct heights"
        )
    residual, slope = path_residual(setup, signals)
    residual = np.where(np.isfinite(residual), residual, 0.0)
    steady = np.tanh(residual @ DIRECTIONS.T + KNOTS) - np.tanh(KNOTS)
    derivative_bound = abs(DIRECTIONS @ slope)
    scale = np.maximum(1.0, derivative_bound)
    history, allowance = causal_history(signals, 2)
    recent = (allowance / 0.45)[:, None] * np.tanh(history[:, 3:])
    # The interactions are bounded and all carry the same zero-motion gate.
    moving = np.column_stack(
        (
            recent,
            recent * np.tanh(history[:, :1] - np.median(setup[:, 0])),
            recent * np.tanh(residual[:, :1]),
        )
    )
    return (
        np.column_stack((steady / scale, moving)),
        allowance,
        derivative_bound / scale,
    )


def corrections(fields, coefficients):
    x, allowance, derivative = fields
    weights = coefficients[:STATIC_COUNT]
    maximum_steady_derivative = abs(weights) @ derivative
    guard = 0.75 / max(0.75, maximum_steady_derivative)
    offset = guard * (x[:, :STATIC_COUNT] @ weights)
    motion = x[:, STATIC_COUNT:] @ coefficients[STATIC_COUNT:]
    return offset, np.clip(motion, -allowance, allowance), float(guard)


def evaluate(base, fields, coefficients):
    offset, motion, guard = corrections(fields, coefficients)
    return base + offset + motion, guard


def archive_people(records, orientation):
    return [
        Person(base, truth, design(signals, signals[setup]), periods)
        for base, truth, signals, setup, periods in archive_signals(
            records, orientation
        )
    ]


def block_mean(values, width):
    count = len(values) // width
    return values[: count * width].reshape(count, width, *values.shape[1:]).mean(axis=1)


def normal_equations(people):
    grouped = []
    for base, truth, fields, periods in people:
        designs = fields[0]
        moments = []
        for part in periods:
            x = designs[part]
            residual = truth[part] - base[part]
            gram, rhs = period_moments(x, residual, "depth", truth[part])
            # Keep separately measured depth and shape while adding physical height.
            for width in (HZ, 4 * HZ):
                level, error = block_mean(x, width), block_mean(residual, width)
                gram += 0.5 * (level.T @ level) / len(level)
                rhs += 0.5 * (level.T @ error) / len(level)
            moments.append((gram, rhs))
        grouped.append(
            tuple(np.mean(group, axis=0) for group in zip(*moments, strict=True))
        )
    return tuple(np.mean(group, axis=0) for group in zip(*grouped, strict=True))


def fit(equations, recipe, penalty):
    gram, rhs = equations
    active = {
        "height only": slice(0, STATIC_COUNT),
        "motion only": slice(STATIC_COUNT, None),
        "joint": slice(None),
    }[recipe]
    subspace = gram[active, active]
    weights = np.zeros(len(rhs))
    regularized = subspace + penalty * np.eye(len(subspace))
    target = rhs[active]
    if recipe == "motion only":
        weights[active] = np.linalg.solve(regularized, target)
        return weights

    # Split the static weights into positive and negative parts so the
    # derivative budget is a single linear inequality in the fit.
    size = len(regularized)
    split = np.column_stack((np.eye(size), -np.eye(size)[:, :STATIC_COUNT]))
    cost = split.T @ regularized @ split
    linear = split.T @ target
    budget = np.r_[
        np.ones(STATIC_COUNT), np.zeros(size - STATIC_COUNT), np.ones(STATIC_COUNT)
    ]

    def objective(values):
        return (0.5 * (cost @ values) - linear) @ values

    solution = minimize(
        objective,
        np.zeros(len(linear)),
        jac=lambda values: cost @ values - linear,
        method="SLSQP",
        bounds=[(0, None)] * STATIC_COUNT
        + [(None, None)] * (size - STATIC_COUNT)
        + [(0, None)] * STATIC_COUNT,
        constraints={
            "type": "ineq",
            "fun": lambda values: 0.75 - budget @ values,
            "jac": lambda _values: -budget,
        },
        options={"ftol": 1e-10, "maxiter": 200},
    )
    if not solution.success or budget @ solution.x > 0.75 + 1e-8:
        raise ValueError(f"Unverified constrained transfer fit: {solution.message}")
    weights[active] = split @ solution.x
    return weights


def selection_loss(people, weights):
    by_person = []
    for base, reference, fields, periods in people:
        waveform, _ = evaluate(base, fields, weights)
        errors = []
        for part in periods:
            residual = waveform[part] - reference[part]
            change_error = np.diff(block_mean(residual, HZ))
            # Weight typical signed errors and changes without letting a large offset dominate.
            errors.append(
                np.std(residual)
                + 0.20 * min(abs(np.mean(residual)), 2.0)
                + 0.5 * np.sqrt(np.mean(change_error**2))
            )
        by_person.append(np.median(errors))
    return float(np.mean(by_person))


def learn(development, external):
    train_orientation = choose_population_axis(development[:-4])
    training = archive_people(development[:-4], train_orientation)
    selection = archive_people(development[-4:], train_orientation)
    equations = normal_equations(training)
    penalties = {}
    for name in RECIPES:
        choices = (
            (selection_loss(selection, fit(equations, name, penalty)), penalty)
            for penalty in (0.01, 0.1, 0.5)
        )
        loss, penalty = min(choices)
        penalties[name] = {"penalty": penalty, "validation_loss": loss}

    orientation = choose_population_axis(development)
    full = archive_people(development, orientation)
    independent = archive_people(external, orientation)
    small, large = (normal_equations(people) for people in (full, full + independent))
    frozen = [fit(small, name, penalties[name]["penalty"]) for name in RECIPES]
    expanded = [fit(large, name, penalties[name]["penalty"]) for name in RECIPES]
    return frozen, expanded, independent, penalties


def independent_scores(people, models):
    results = []
    fields = ("r", "phase_locking", "rise_gain", "fall_gain")
    for base, reference, design_fields, periods in people:
        waves = np.column_stack(
            (base, *(evaluate(base, design_fields, w)[0] for w in models))
        )
        rows = []
        for part in periods:
            score = score_window(reference[part], waves[part])
            rows.append(
                [
                    [
                        *(row[key] for key in fields),
                        np.sqrt(np.mean((estimate - reference[part]) ** 2)),
                    ]
                    for row, estimate in zip(score, waves[part].T, strict=True)
                ]
            )
        results.append(np.nanmedian(np.array(rows, dtype=float), axis=0))
    typical = np.nanmedian(results, axis=0)
    return {
        name: dict(zip((*fields, "rmse"), row.tolist(), strict=True))
        for name, row in zip(("simulated H10 packets", *RECIPES), typical, strict=True)
    }


def transfer(data, replay, models):
    guards, trials = [], []

    def build(streams, timeline, parent, tracker, settings):
        signals, setup, raw = h10_signals(streams, timeline, parent, tracker, settings)
        base = signals[0][:, 0]
        current = np.column_stack((raw[0], signals[0][:, 1:]))
        fields = design(current, current[setup])
        parts = [corrections(fields, w) for w in models]
        guards.append(dict(zip(FITS, (row[2] for row in parts), strict=True)))
        waves = [base + offset + motion for offset, motion, _ in parts]
        for i in RECENTERED:
            offset, motion, _ = parts[i]
            waves.append(
                replay_with_marked_rest(
                    streams,
                    timeline,
                    parent + offset / settings["gain"],
                    raw[0] + offset + motion,
                    settings,
                )
            )
        processed = np.column_stack(waves)
        processed[: setup.stop] = base[: setup.stop, None]
        return np.column_stack((base, processed))

    def observe(trial, _ticks, reference, wave):
        if trial.repeat < 5:
            return
        error = block_mean(wave - reference[:, None], HZ)
        span = np.ptp(np.percentile(reference, (5, 95)))
        matrix, limit = turn_limits(reference, reference, belt_extrema(reference, span))
        turn_match = (
            matrix @ (wave - reference[:, None]) <= limit[:, None] + 1e-8
        ).all(axis=0)
        trials.append((trial.pilot, np.mean(error**2, axis=0), turn_match))

    pilots = read_pilots(
        data,
        replay,
        build,
        chronological=True,
        observe_trial=observe,
        fixed_columns=range(len(NAMES)),
    )
    reserved, rests = summarize(pilots, False, names=NAMES)
    motion = np.concatenate([r["motion"] for r in rests])
    height = np.concatenate([r["errors"] for r in rests])
    mse = np.mean(
        [np.mean([m for p, m, _ in trials if p == pilot], axis=0) for pilot in (1, 2)],
        axis=0,
    )
    turns = np.sum([row for _, _, row in trials], axis=0)
    for i, method in enumerate(NAMES):
        reserved[method].update(
            quiet_joint_pass=int(
                ((motion[:, i] <= PRIMARY) & (height[:, i] <= PRIMARY)).sum()
            ),
            joint_turn_trials=int(turns[i]),
            pace=pace_in_pilot_rests(rests, i),
            one_second_level_rmse=float(np.sqrt(mse[i])),
        )
    return len(trials), reserved, guards


def simulate(models):
    z = np.linspace(0, 1, 200)
    setup = np.column_stack((z, 0.2 + 0.35 * z, 0.1 - 0.2 * z))
    base = np.repeat([-0.45, -0.39, 1.39, 1.45], 4 * HZ)
    direction = np.array([1.0, 0.35, -0.20])
    readings = base[:, None] * direction + np.array([0.0, 0.3, -0.15])
    fields = design(readings, setup)
    result = {}
    for name, weights in zip(FITS, models, strict=True):
        wave, _ = evaluate(base, fields, weights)
        levels = wave.reshape(-1, 4 * HZ)[:, 5:]
        result[name] = {
            "max_drift_after_half_second": float(np.ptp(levels, axis=1).max()),
            "outside_setup_steps": (levels[[1, 3], 0] - levels[[0, 2], 0]).tolist(),
            "steady_offset": float(levels[0, 0] - base[0]),
        }
    return result


def report(emowear, data, replay):
    records, _ = load_records(emowear)
    development = [record for record in records if record[0] <= MAX_TRAINING_ID]
    external = [record for record in records if record[0] > MAX_TRAINING_ID]
    frozen, expanded, independent, penalties = learn(development, external)
    count, results, guards = transfer(data, replay, frozen + expanded)
    return {
        "development_wearers": len(development),
        "external_wearers": len(independent),
        "external_periods": sum(len(row.periods) for row in independent),
        "penalties": penalties,
        "external_scores": independent_scores(independent, frozen),
        "reserved_h10_trials": count,
        "h10_scores": results,
        "h10_static_guards": guards,
        "simulation": simulate(frozen + expanded),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("emowear", type=Path)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(
            json.dumps(
                report(args.emowear, args.data, args.replay), indent=2, allow_nan=False
            )
        )
