# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Correct only sideways tilt that departs from the Polar setup breathing path."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import BASE, choose, read_pilots, summarize
from benchmark_marked_rest_offset import interval
from benchmark_packet_coupling import levels, pace_in_pilot_rests
from benchmark_paired_deviations import evaluate
from benchmark_polar_only import spans
from benchmark_quiet_levels import PRIMARY
from benchmark_volitional_feedback import OUTCOMES
from polar_repeat_setup import HZ, lag_deltas
from polar_stage_centers import components
from polar_vibration import REPLAY_RECIPE
from reconstruct_pilot_feedback import ROOT
from threadpoolctl import threadpool_limits

PARENT = "vibration-corrected tilt"
PATHS = {
    "parallel": ("parallel", False),
    "line": ("line", False),
    "five bins": ("five bins", False),
    "line with linear tails": ("line", True),
    "five bins with linear tails": ("five bins", True),
}
SOURCES = ("relaxation", "repeated breaths", "both")
RECIPES = tuple(product(PATHS, SOURCES, (0.03, 0.20)))
STATIC_NAMES = (
    PARENT,
    *(f"{path} · {source} · {penalty:g}" for path, source, penalty in RECIPES),
)
LAG_PATHS = ("line with linear tails", "five bins with linear tails")
LAGS = (2, 4, 8, 12)
LAG_PENALTY = 0.03
LAG_RECIPES = tuple(product(LAG_PATHS, SOURCES, LAGS))
NAMES = (
    *STATIC_NAMES,
    *(
        f"{path} · {source} · {lag / HZ:g} s history"
        for path, source, lag in LAG_RECIPES
    ),
)


def breathing_path(points, mode):
    height, sideways = points.T
    central = np.array([np.median(height)]), np.array([np.median(sideways)])
    if mode == "parallel":
        return central
    if mode == "line":
        low, high = np.quantile(height, (0.05, 0.95))
        if high - low <= 1e-9:
            return central
        offset = height - height.mean()
        slope = (offset @ (sideways - sideways.mean())) / (offset @ offset)
        knots = np.array([low, high])
        return knots, sideways.mean() + slope * (knots - height.mean())
    parts = np.array_split(points[np.argsort(height, kind="stable")], 5)
    knots, expected = np.array([np.median(part, axis=0) for part in parts]).T
    if np.any(np.diff(knots) <= 1e-9):
        return central
    return knots, expected


def off_path(points, path, *, extend=False):
    height, sideways = points.T
    expected = np.interp(height, *path)
    knots, lateral = path
    if extend and len(knots) > 1:
        slopes = np.diff(lateral) / np.diff(knots)
        expected += np.minimum(0, height - knots[0]) * slopes[0]
        expected += np.maximum(0, height - knots[-1]) * slopes[-1]
    return np.column_stack((height, sideways - expected))


def weight_limit(path):
    knots, sideways = path
    maximum_slope = np.max(abs(np.diff(sideways) / np.diff(knots)), initial=0)
    return min(3.0, 0.75 / maximum_slope) if maximum_slope > 0 else 3.0


def limited_weight(weight, path):
    """Keep the change in output per unit measured height between 0.25 and 1.75."""
    limit = weight_limit(path)
    return float(np.clip(weight, -limit, limit))


def fit_weight(groups, path, penalty, *, repeats=(), extend=False):
    pairs = [off_path(group, path, extend=extend) for group in groups]
    pairs.extend(
        off_path(later, path, extend=extend) - off_path(earlier, path, extend=extend)
        for earlier, later in repeats
    )
    centered = [(p - np.mean(p, axis=0)) / np.sqrt(len(p)) for p in pairs]
    pooled = np.concatenate(centered)
    scatter = pooled.T @ pooled
    weight = scatter[0, 1] / max(1e-10, scatter[1, 1] + penalty * np.trace(scatter))
    return limited_weight(weight, path)


def correct_level(points, path, weight, *, extend=False):
    height, residual = off_path(points, path, extend=extend).T
    return height - weight * residual


def past_difference(residual, lag):
    """Compare only with available history, starting over after missing input."""
    delta = np.full_like(residual, np.nan)
    for portion in spans(np.isfinite(residual)):
        delta[portion] = lag_deltas(residual[portion], (lag,))[:, 0]
    return delta


def fit_delay(groups, beta, limit, penalty):
    centered = [(group - group.mean(axis=0)) / np.sqrt(len(group)) for group in groups]
    height, residual, motion = np.concatenate(centered).T
    ridge = penalty * (residual @ residual + motion @ motion)
    gamma = (motion @ (height - beta * residual)) / max(1e-10, motion @ motion + ridge)
    # Effective current and delayed weights are beta - gamma and gamma.
    return float(np.clip(gamma, (beta - limit) / 2, (beta + limit) / 2))


def with_history(points, path, lag):
    height, residual = off_path(points, path, extend=True).T
    return np.column_stack((height, residual, past_difference(residual, lag)))


def delayed_simulation():
    """A sideways disturbance transfers to height after 0.4 seconds."""
    ticks = np.arange(240)
    time = ticks / HZ
    imposed_lag = np.maximum(0, ticks - round(0.4 * HZ))
    rest = 0.25 * np.sin(2 * np.pi * 0.7 * time) + 0.10 * np.sin(2 * np.pi * 1.3 * time)
    side_step = np.interp(time, [0, 8, 8.2, 15, 15.3, 24], [0, 0, 0.4, 0.4, -0.3, -0.3])
    truth = np.interp(
        time, [0, 4, 8, 12, 16, 20, 24], [0.2, 0.8, 0.8, -0.5, -0.5, 1.4, 1.4]
    )
    beta = 0.5  # Fixed from the specified settled relationship.
    training = beta * rest[imposed_lag]
    measured = truth + beta * side_step[imposed_lag]
    instant = measured - beta * side_step
    results = {"instant_max_error": float(np.max(abs(instant - truth)))}
    for lag in LAGS:
        features = np.column_stack((training, rest, past_difference(rest, lag)))
        gamma = fit_delay([features], beta, limit=1.0, penalty=LAG_PENALTY)
        recovered = instant - gamma * past_difference(side_step, lag)
        results[f"{lag / HZ:g} s"] = {
            "weight": gamma,
            "max_error": float(np.max(abs(recovered - truth))),
            "over_setup_hold": float(np.median(recovered[-HZ:])),
        }
    return results


def simulation():
    normal = np.linspace(0.1, 0.9, 200)
    path = (np.array([0.1, 0.9]), np.array([0.03, 0.27]))
    time = np.arange(240) / HZ
    known_level = np.interp(
        time, [0, 4, 8, 12, 16, 20, 24], [0.2, 0.8, 0.8, -0.5, -0.5, 1.4, 1.4]
    )
    lean = np.interp(
        time, [0, 5, 6, 12, 13, 14, 21, 22, 24], [0, 0, 0.2, 0.2, 0, 0, 0, -0.2, -0.2]
    )
    control = breathing_path(np.column_stack((normal, 0.30 * normal)), "parallel")
    results = {}
    for label, direction in (
        ("oblique lean", 2.0),
        ("same direction as breathing", 0.30),
    ):
        training_lean = np.linspace(-0.2, 0.2, 18)
        rest = np.column_stack((0.5 + training_lean, 0.15 + direction * training_lean))
        points = np.column_stack(
            (known_level + lean, 0.30 * known_level + direction * lean)
        )
        estimates = {
            "original": points[:, 0],
            "subtract all sideways motion": correct_level(
                points, control, fit_weight([rest], control, 0.03)
            ),
            "subtract off-path motion": correct_level(
                points, path, fit_weight([rest], path, 0.03)
            ),
            "subtract off-path motion with linear tails": correct_level(
                points, path, fit_weight([rest], path, 0.03, extend=True), extend=True
            ),
        }
        results[label] = {
            method: {
                "inside_setup_during_lean": float(np.median(values[70:80])),
                "outside_setup_during_lean": float(np.median(values[230:240])),
                "high_hold_step": float(
                    np.median(values[70:80]) - np.median(values[40:50])
                ),
            }
            for method, values in estimates.items()
        }
    return results


def hindsight_r(original, residual, reference):
    design = np.column_stack((original, residual))
    design -= design.mean(axis=0)
    centered = reference - reference.mean()
    predicted = design @ np.linalg.lstsq(design, centered, rcond=1e-8)[0]
    return float(np.linalg.norm(predicted) / np.linalg.norm(centered))


def report(data, replay):
    matched_trials, estimates, bounds, weights = [], {}, [], []
    residuals = {}
    histories = {}

    def build(streams, timeline, parent, tracker, settings):
        _, feedback = levels(
            timeline,
            streams,
            parent,
            settings,
            tilt_training=True,
            recipe=REPLAY_RECIPE,
        ).T
        points, _ = components(tracker, timeline.packet, timeline.xyz, timeline.clock)
        measured = np.column_stack((points @ tracker.direction, points[:, 1]))
        start = timeline.windows[settings["gain_setup_trial"] - 1][-2]
        setup = measured[interval(timeline.clock, start, start + 20)]
        early_rest = measured[
            interval(timeline.clock, *timeline.periods["pre_baseline"])
        ]
        if len(setup) != 20 * HZ or not np.isfinite(setup).all():
            raise ValueError("Expected two completed normal setup breaths")
        rest_spans = len(early_rest) // (10 * HZ)
        rest = early_rest[: rest_spans * 10 * HZ].reshape(-1, 10 * HZ, 2)
        rest = rest[np.isfinite(rest).all(axis=(1, 2))]
        quiet = np.median(rest, axis=1)
        if len(quiet) < 3:
            raise ValueError("Expected at least three complete early rest intervals")
        shapes = {
            name: breathing_path(setup, mode) for name, (mode, _) in PATHS.items()
        }
        residuals.clear()
        residuals.update(
            {
                name: off_path(measured, shape, extend=PATHS[name][1])[:, 1]
                for name, shape in shapes.items()
            }
        )
        original_scale = settings["gain"] * tracker.pause_gain
        parameters = {}
        output = [feedback]
        for key, (shape, source, penalty) in zip(
            STATIC_NAMES[1:], RECIPES, strict=True
        ):
            groups = [quiet] if source != "repeated breaths" else []
            repeats = [np.split(setup, 2)] if source != "relaxation" else []
            beta = fit_weight(
                groups, shapes[shape], penalty, repeats=repeats, extend=PATHS[shape][1]
            )
            parameters[key] = beta
            output.append(feedback - original_scale * beta * residuals[shape])
        histories.clear()
        for shape in LAG_PATHS:
            histories[shape] = np.column_stack(
                [past_difference(residuals[shape], lag) for lag in LAGS]
            )
        delayed = {}
        for key, (shape, source, lag) in zip(
            NAMES[len(STATIC_NAMES) :], LAG_RECIPES, strict=True
        ):
            path = shapes[shape]
            beta = parameters[f"{shape} · {source} · {LAG_PENALTY:g}"]
            groups = (
                [with_history(window, path, lag)[lag:] for window in rest]
                if source != "repeated breaths"
                else []
            )
            if source != "relaxation":
                earlier, later = (
                    with_history(part, path, lag)[lag:] for part in np.split(setup, 2)
                )
                groups.append(later - earlier)
            gamma = fit_delay(groups, beta, weight_limit(path), LAG_PENALTY)
            delayed[key] = {"static": beta, "lagged_motion": gamma}
            motion = histories[shape][:, LAGS.index(lag)]
            output.append(
                feedback - original_scale * (beta * residuals[shape] + gamma * motion)
            )
        parameters.update(delayed)
        weights.append(parameters)
        return np.column_stack(output)

    def observe(trial, indexes, reference, wave):
        if trial.repeat >= 5:
            full = np.full((len(trial.elapsed_ms), len(NAMES)), np.nan)
            full[trial.score_span] = wave
            matched_trials.append(trial)
            estimates[trial.pilot, trial.number] = full
            row = {
                name: hindsight_r(wave[:, 0], residual[indexes], reference)
                for name, residual in residuals.items()
            }
            for name in LAG_PATHS:
                columns = np.column_stack(
                    (residuals[name][indexes], histories[name][indexes])
                )
                row[f"{name} · all delays"] = hindsight_r(
                    wave[:, 0], columns, reference
                )
            bounds.append(row)

    pilots = read_pilots(data, replay, build, chronological=True, observe_trial=observe)
    development, _ = summarize(pilots, True, names=NAMES)
    reserved, rests = summarize(pilots, False, names=NAMES)
    comparison = {
        BASE if name == PARENT else name: row for name, row in development.items()
    }
    selected, eligible = choose(comparison, names=tuple(comparison))
    selected_static, _ = choose(
        comparison, names=tuple(comparison)[: len(STATIC_NAMES)]
    )
    width = np.concatenate([r["motion"] for r in rests])
    error = np.concatenate([r["errors"] for r in rests])
    repeat = evaluate(matched_trials, estimates, NAMES)["balanced"]
    for i, method in enumerate(NAMES):
        reserved[method]["quiet_joint_pass"] = int(
            ((width[:, i] <= PRIMARY) & (error[:, i] <= PRIMARY)).sum()
        )
        reserved[method]["pace"] = pace_in_pilot_rests(rests, i)
        reserved[method]["repeat_difference_r"] = repeat["methods"][method]["delta_r"]
    pearson_column = OUTCOMES.index("r")
    by_wearer = [
        [score[:, pearson_column] for repeat, score in paced if repeat >= 5]
        for paced, _ in pilots
    ]
    for i, method in enumerate(NAMES):
        reserved[method]["r_by_wearer"] = [
            float(np.mean(np.asarray(rows)[:, i])) for rows in by_wearer
        ]
    return {
        "development_trials": sum(
            repeat < 5 for paced, _ in pilots for repeat, _ in paced
        ),
        "reserved_trials": len(bounds),
        "selected": PARENT if selected == BASE else selected,
        "selected_instantaneous": PARENT
        if selected_static == BASE
        else selected_static,
        "eligible": [PARENT if name == BASE else name for name in eligible],
        "weights": weights,
        "reserved": reserved,
        "simulation": simulation(),
        "delayed_simulation": delayed_simulation(),
        "hindsight": {
            name: float(np.mean([row[name] for row in bounds])) for name in bounds[0]
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
