# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Fit increasing fixed-scale readouts and test whether they preserve breath depth."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_polar_correlation import balanced, load_trials
from benchmark_volitional_feedback import (
    HZ,
    OUTCOMES,
    ROOT,
    belt_extrema,
    belt_turn_indices,
    pilot_inputs,
    vernier_scores,
)
from benchmark_volitional_posture import lag_deltas
from benchmark_volitional_transfer import portable_features, select_leaders
from scipy.optimize import lsq_linear
from threadpoolctl import threadpool_limits

KNOTS = {"linear": (), "piecewise": (-0.5, -0.2, 0.0, 0.2, 0.5)}
TURN_WEIGHTS = (0.0, 1.0)
PENALTIES = (0.01, 0.1)
DEPTH_GAP = 0.1
ACTIVE_MOTION_SCALE = 0.15
ACTIVE_MOTION_LAG = 4


def gated_history(history, geometry):
    """Reduce the transient correction once the breathing-axis motion settles."""
    _, delays, _, _ = geometry
    columns_per_delay = history.shape[1] // len(delays)
    change = np.abs(history[:, delays.index(ACTIVE_MOTION_LAG) * columns_per_delay])
    return history * (change / (change + ACTIVE_MOTION_SCALE))[:, None]


def gain_design(design, geometry, gated):
    if not gated:
        return design
    return {
        number: (base, gated_history(history, geometry))
        for number, (base, history) in design.items()
    }


def gain_basis(base, knots):
    """Integrate each segment's slope from zero with linear tails."""
    edges = np.r_[-np.inf, knots, np.inf]
    low, high = edges[:-1], edges[1:]
    return np.clip(base[:, None], low, high) - np.clip(0, low, high)


def turns(reference):
    span = np.ptp(np.quantile(reference, [0.05, 0.95]))
    peak, trough = belt_extrema(reference, span)
    return {
        "rise": belt_turn_indices(reference, trough, peak, 0.10 * span, 1),
        "fall": belt_turn_indices(reference, peak, trough, 0.10 * span, -1),
    }


def design_rows(design, trials, knots, turn_weight):
    rows, target = [], []
    for trial in trials:
        base, history = design[trial.number]
        reference = trial.references[trial.score_span, 1]
        features = np.column_stack((gain_basis(base, knots), history))
        weight = 1 / np.sqrt(len(base))
        rows.append(weight * features)
        target.append(weight * (reference - 0.5))
        if turn_weight:
            first, last = [
                np.concatenate(endpoints)
                for endpoints in zip(*turns(reference).values(), strict=True)
            ]
            weight = np.sqrt(turn_weight / len(first))
            rows.append(weight * (features[last] - features[first]))
            target.append(weight * (reference[last] - reference[first]))
    return np.concatenate(rows), np.concatenate(target)


def fit_gain(design, trials, knots, turn_weight, penalty):
    x, observed = design_rows(design, trials, knots, turn_weight)
    num_slopes = len(knots) + 1
    scale = np.maximum(1e-6, np.linalg.norm(x[:, num_slopes:], axis=0))
    x[:, num_slopes:] /= scale
    # Keep weakly observed slopes near one, smooth adjacent slopes, and shrink the transients.
    strength = np.sqrt(np.r_[np.full(num_slopes, 0.02), np.full(len(scale), penalty)])
    smooth_slopes = np.zeros((num_slopes - 1, x.shape[1]))
    smooth_slopes[:, :num_slopes] = np.diff(np.eye(num_slopes), axis=0) * np.sqrt(0.1)
    prior = strength * np.r_[np.ones(num_slopes), np.zeros(len(scale))]
    result = lsq_linear(
        np.vstack((x, np.diag(strength), smooth_slopes)),
        np.r_[observed, prior, np.zeros(len(smooth_slopes))],
        bounds=(
            np.r_[np.full(num_slopes, 0.2), np.full(len(scale), -np.inf)],
            np.r_[np.full(num_slopes, 3.0), np.full(len(scale), np.inf)],
        ),
        method="bvls",
    )
    if not result.success:
        raise ValueError(f"Unable to fit positive gains: {result.message}")
    return knots, result.x[:num_slopes], result.x[num_slopes:] / scale


def predict(base, history, fit):
    knots, slopes, weights = fit
    return 0.5 + gain_basis(base, knots) @ slopes + history @ weights


def depth_order(changes):
    actual, predicted = np.concatenate(changes, axis=0).T
    smaller, larger = np.nonzero(actual[None, :] - actual[:, None] >= DEPTH_GAP)
    ordered = (predicted[smaller] > 0) & (predicted[larger] > predicted[smaller])
    return {
        "eligible_pairs": len(ordered),
        "ordered_pairs": int(np.count_nonzero(ordered)),
        "fraction": float(ordered.mean()) if len(ordered) else None,
    }


def score_design(design, trials, fit, *, include_depth=False):
    rows = []
    excursions = {"rise": [], "fall": []}
    for trial in trials:
        reference = trial.references[trial.score_span, 1]
        forecast = predict(*design[trial.number], fit)
        rows.append(vernier_scores(reference, forecast[:, None])[0])
        if include_depth:
            for name, (first, last) in turns(reference).items():
                sign = 1 if name == "rise" else -1
                excursions[name].append(
                    sign
                    * np.column_stack(
                        (
                            reference[last] - reference[first],
                            forecast[last] - forecast[first],
                        )
                    )
                )
    scores = balanced(np.asarray(rows), trials, range(len(trials)))
    ordering = (
        {name: depth_order(vectors) for name, vectors in excursions.items()}
        if include_depth
        else None
    )
    return scores, ordering


def hold_check(geometry, fit, *, gated=False):
    _, delays, radial, _ = geometry
    time = np.arange(460) / HZ
    level = np.interp(
        time,
        [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 45],
        [0, 0.35, 0.35, -0.35, -0.35, 0.6, 0.6, 0.15, 0.15, -1.5, -1.5, 1.5],
    )
    geometry_channels = [level, np.zeros(len(time))]
    if radial:
        geometry_channels.append(np.ones(len(time)))
    motion = lag_deltas(np.column_stack(geometry_channels), delays)
    if gated:
        motion = gated_history(motion, geometry)
    signal = predict(level, motion, fit)
    steady = predict(level, np.zeros_like(motion), fit)
    holds = [(4, 8), (12, 16), (20, 24), (28, 32), (36, 40)]
    max_drift = max(
        np.ptp(signal[(time >= start + max(delays) / HZ) & (time < stop)])
        for start, stop in holds
    )
    edges = predict(np.array([-6.0, 6.0]), np.zeros((2, motion.shape[1])), fit)
    hold_error = np.abs(signal - steady)
    return {
        "maximum_steady_drift": float(max_drift),
        "lowest_setup_relative_level": float(edges[0]),
        "highest_setup_relative_level": float(edges[1]),
        "maximum_hold_entry_error": float(
            max(
                np.max(hold_error[(time >= start) & (time < stop)])
                for start, stop in holds
            )
        ),
        "maximum_error_after_first_0p4_s_of_hold": float(
            max(
                np.max(
                    hold_error[(time >= start + ACTIVE_MOTION_LAG / HZ) & (time < stop)]
                )
                for start, stop in holds
            )
        ),
    }


def report(data, replay):
    people = {}
    for inputs, scored in pilot_inputs(data, load_trials(replay)):
        person = scored[0][0].pilot
        people[person] = (
            [trial for trial, _ in scored],
            portable_features(inputs, scored, fixed_center=True, fixed_posture=True),
        )
    result = {"other_wearer_transfer": {}, "same_wearer_diagnostic": {}}
    for donor, (donor_trials, donor_designs) in people.items():
        training = [trial for trial in donor_trials if trial.repeat <= 3]
        tuning = [trial for trial in donor_trials if trial.repeat == 4]
        baseline_arms = [
            (curve, turn_weight, False)
            for curve, turn_weight in product(KNOTS, TURN_WEIGHTS)
        ]
        for curve, turn_weight, gated in [*baseline_arms, ("piecewise", 1.0, True)]:
            knots = KNOTS[curve]
            recipes = list(product(donor_designs, PENALTIES))
            dev = []
            for geometry, penalty in recipes:
                design = gain_design(donor_designs[geometry], geometry, gated)
                fit = fit_gain(design, training, knots, turn_weight, penalty)
                metrics, _ = score_design(design, tuning, fit)
                dev.append(metrics)
            for label, winner in select_leaders(np.asarray(dev)).items():
                geometry, penalty = recipes[winner]
                fit = fit_gain(
                    gain_design(donor_designs[geometry], geometry, gated),
                    training + tuning,
                    knots,
                    turn_weight,
                    penalty,
                )
                for receiver, (receiver_trials, designs) in people.items():
                    reserved = [trial for trial in receiver_trials if trial.repeat >= 5]
                    metrics, ordering = score_design(
                        gain_design(designs[geometry], geometry, gated),
                        reserved,
                        fit,
                        include_depth=True,
                    )
                    regime = (
                        "other_wearer_transfer"
                        if receiver != donor
                        else "same_wearer_diagnostic"
                    )
                    receivers = result[regime].setdefault(
                        receiver,
                        {
                            "donor": donor,
                            "settings_per_arm": len(recipes),
                            "training_trials": len(training),
                            "selection_trials": len(tuning),
                            "reserved_trials": len(reserved),
                            "arms": {},
                        },
                    )
                    name = (
                        f"{curve}_{'turn_weighted' if turn_weight else 'sample_only'}"
                    )
                    if gated:
                        name += "_gated"
                    receivers["arms"].setdefault(name, {})[label] = {
                        "configuration": {
                            "geometry": geometry,
                            "penalty": penalty,
                            "turn_weight": turn_weight,
                        },
                        "slopes": fit[1].tolist(),
                        "reserved": dict(zip(OUTCOMES, metrics.tolist(), strict=True)),
                        "depth_ordering": ordering,
                        "simulation": hold_check(geometry, fit, gated=gated),
                    }
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
