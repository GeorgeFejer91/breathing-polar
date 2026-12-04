# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare monotone level and nonlinear timing corrections with no receiver belt setup."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_polar_correlation import balanced, load_trials
from benchmark_volitional_feedback import OUTCOMES, ROOT, pilot_inputs
from benchmark_volitional_posture import lag_deltas
from benchmark_volitional_transfer import (
    GAINS,
    portable_features,
    prediction,
    score_recipes,
    select_leaders,
    train,
)
from polar_signal_processing import HZ
from threadpoolctl import threadpool_limits

ARMS = {
    "linear": (False, (0.0,)),
    "curved_level": (False, (-0.55, 0.55)),
    "nonlinear_timing": (True, (0.0,)),
    "nonlinear_level_and_timing": (True, (-0.55, 0.55)),
}
LOCALLY_SCALED_ARMS = ("linear", "nonlinear_timing")


def steady_level(base, bend):
    """Bend the scale while retaining a positive slope and an unbounded linear tail."""
    return (1 - bend) * base + bend * np.arcsinh(2 * base) / np.arcsinh(2)


def history_columns(history, scale, n_delays, nonlinear):
    """Use bounded transforms of changes. Every added column is zero at a steady input."""
    if not nonlinear:
        return history
    columns = np.tanh(history / scale)
    by_lag = columns.reshape(len(history), n_delays, -1)
    return np.column_stack(
        (
            history,
            columns,
            columns**2,
            (by_lag[:, 1:, :] * by_lag[:, :-1, :]).reshape(len(history), -1),
            (by_lag[:, :, 0, None] * by_lag[:, :, 1:]).reshape(len(history), -1),
        )
    )


def history_scale(design, trials):
    joined = np.concatenate([design[t.number][1] for t in trials])
    return np.maximum(1e-6, joined.std(axis=0))


def feature_views(design, trials, geom, bends, scale, nonlinear):
    views = {(geom, bend): {} for bend in bends}
    for trial in trials:
        base, history = design[trial.number]
        columns = history_columns(history, scale, len(geom[1]), nonlinear)
        for bend in bends:
            views[geom, bend][trial.number] = steady_level(base, bend), columns
    return views


def model_grid(donor_design, training, tuning, nonlinear, bends):
    recipes, scores = [], []
    for geom, design in donor_design.items():
        scale = history_scale(design, training)
        views = feature_views(design, training + tuning, geom, bends, scale, nonlinear)
        candidates = list(product(views, GAINS, (0.03, 0.15, 0.65), (False, True)))
        fits = [train(training, views, recipe) for recipe in candidates]
        scores.extend(score_recipes(tuning, views, candidates, fits))
        recipes.extend(candidates)
    return recipes, np.asarray(scores)


def simulated_steps(fitted, recipe, scale, nonlinear):
    (geom, bend), _, _, _ = recipe
    _, delays, radial, _ = geom
    t = np.arange(460) / HZ
    input_level = np.interp(
        t,
        [0, 3, 7, 9, 13, 16, 20, 24, 28, 33, 38],
        [0, 0.3, 0.3, -0.3, -0.3, 0.9, 0.9, 0.1, 0.1, -2.0, -2.0],
    )
    input_level[t >= 38] = np.interp(t[t >= 38], [38, 42, 46], [-2.0, 2.0, 2.0])
    signals = [input_level, np.zeros(len(t))]
    if radial:
        signals.append(np.ones(len(t)))
    raw = lag_deltas(np.column_stack(signals), delays)
    design = history_columns(raw, scale, len(delays), nonlinear)
    level = prediction(steady_level(input_level, bend), design, fitted)
    holds = [(5.1, 7), (11.1, 13), (18.1, 20), (26.1, 28), (35.1, 37.9), (44.1, 45.9)]
    return {
        "known_input_r": float(np.corrcoef(input_level, level)[0, 1]),
        "minimum_held_level": float(np.min(level[(t >= 35.1) & (t < 37.9)])),
        "maximum_held_level": float(np.max(level[(t >= 44.1) & (t < 45.9)])),
        "max_motion_after_settling": float(
            max(np.ptp(level[(t >= start) & (t <= stop)]) for start, stop in holds)
        ),
    }


def evaluate_model(
    donor_trials, donor_design, receiver_trials, receiver_design, recipes, nonlinear
):
    outcome = {}
    for name, recipe in recipes.items():
        (geom, bend), _, _, _ = recipe
        scale = history_scale(donor_design[geom], donor_trials)
        fit_views = feature_views(
            donor_design[geom], donor_trials, geom, (bend,), scale, nonlinear
        )
        test_views = feature_views(
            receiver_design[geom], receiver_trials, geom, (bend,), scale, nonlinear
        )
        fitted = train(donor_trials, fit_views, recipe)
        scores = score_recipes(receiver_trials, test_views, [recipe], [fitted])[0]
        level_errors = []
        for trial in receiver_trials:
            emitted = prediction(*test_views[geom, bend][trial.number], fitted)
            error = emitted - trial.references[trial.score_span, 1]
            level_errors.append((error.mean() ** 2, np.var(error)))
        offset, movement = balanced(
            np.asarray(level_errors), receiver_trials, range(len(receiver_trials))
        )
        outcome[name] = {
            "configuration": recipe,
            "reserved": dict(zip(OUTCOMES, scores.tolist(), strict=True)),
            "level_error_breakdown": {
                "mean_squared_trial_offset": float(offset),
                "mean_squared_error_with_trial_offsets_removed": float(movement),
                "share_from_trial_offset": float(offset / (offset + movement)) if offset + movement > 0 else None,
            },
            "simulation": simulated_steps(fitted, recipe, scale, nonlinear),
        }
    return outcome


def report(data, replay):
    people = {}
    for inputs, scored in pilot_inputs(data, load_trials(replay)):
        person = scored[0][0].pilot
        people[person] = (
            [t for t, _ in scored],
            {
                local_scale: portable_features(
                    inputs,
                    scored,
                    fixed_center=True,
                    fixed_posture=True,
                    scale_motion=local_scale,
                )
                for local_scale in (False, True)
            },
        )
    result = {}
    for donor, (donor_trials, donor_design) in people.items():
        training = [t for t in donor_trials if t.repeat <= 3]
        tuning = [t for t in donor_trials if t.repeat == 4]
        selected = {}
        for name, (nonlinear, bends) in ARMS.items():
            scale_options = (False, True) if name in LOCALLY_SCALED_ARMS else (False,)
            for local_scale in scale_options:
                recipes, scores = model_grid(
                    donor_design[local_scale], training, tuning, nonlinear, bends
                )
                leaders = {
                    label: recipes[index]
                    for label, index in select_leaders(scores).items()
                }
                label = name + "_with_local_motion_scale" if local_scale else name
                selected[label] = len(recipes), leaders, nonlinear, local_scale
        for receiver, (receiver_trials, receiver_design) in people.items():
            reserved = [t for t in receiver_trials if t.repeat >= 5]
            regime = (
                "same_wearer_diagnostic"
                if donor == receiver
                else "other_wearer_transfer"
            )
            arms = {}
            for name, (count, leaders, nonlinear, local_scale) in selected.items():
                arms[name] = {
                    "settings": count,
                    "leaders": evaluate_model(
                        training + tuning,
                        donor_design[local_scale],
                        reserved,
                        receiver_design[local_scale],
                        leaders,
                        nonlinear,
                    ),
                }
            result.setdefault(regime, {})[receiver] = {
                "donor_fit_trials": len(training),
                "donor_selection_trials": len(tuning),
                "receiver_reserved_trials": len(reserved),
                "arms": arms,
            }
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
