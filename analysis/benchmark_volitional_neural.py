# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Evaluate a depth-dependent causal timing correction with exact steady gain."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_polar_correlation import balanced, correlations, load_trials
from benchmark_volitional_feedback import OUTCOMES, ROOT, pilot_inputs, vernier_scores
from benchmark_volitional_posture import lag_deltas
from benchmark_volitional_transfer import portable_features, select_leaders
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

WIDTH = 8
SEED = 384


def hidden_activations(weights, depth, history):
    motion_weight, depth_weight, bias = weights[:-3], weights[-3], weights[-2]
    steady = depth[:, None] * depth_weight + bias
    return np.tanh(steady + history @ motion_weight), np.tanh(steady)


def timing_correction(weights, depth, history):
    active, steady = hidden_activations(weights, depth, history)
    return (active - steady) @ weights[-1]


def training_loss(flat_weights, depth, history, target, penalty):
    weights = flat_weights.reshape(-1, WIDTH)
    active, steady = hidden_activations(weights, depth, history)
    difference = active - steady
    error = difference @ weights[-1] - target
    derivative = (2 * error / len(error))[:, None] * weights[-1]
    motion = derivative * (1 - active**2)
    anchor = derivative * (steady**2 - active**2)
    gradient = np.vstack(
        (
            history.T @ motion,
            depth @ anchor,
            anchor.sum(axis=0),
            error @ difference * (2 / len(error)),
        )
    )
    loss = np.mean(error**2) + penalty * np.sum(weights**2)
    return loss, gradient.ravel() + 2 * penalty * flat_weights


def fit_timing(depth, history, reference, gain, penalty):
    scale = np.maximum(1e-6, history.std(axis=0))
    target = reference - (0.5 + gain * depth)
    initial = np.random.default_rng(SEED).normal(
        0, 0.1, size=(history.shape[1] + 3, WIDTH)
    )
    result = minimize(
        training_loss,
        initial.ravel(),
        args=(depth, history / scale, target, penalty),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 1000, "gtol": 1e-6},
    )
    if not np.isfinite(result.fun):
        raise ValueError(f"Nonfinite fit: {result.message}")
    return gain, scale, result.x.reshape(-1, WIDTH), result.success


def predict(depth, history, fit):
    gain, scale, weights, _ = fit
    return 0.5 + gain * depth + timing_correction(weights, depth, history / scale)


def training_arrays(design, trials):
    depth, history = zip(*(design[trial.number] for trial in trials), strict=True)
    reference = np.concatenate(
        [trial.references[trial.score_span, 1] for trial in trials]
    )
    return np.concatenate(depth), np.concatenate(history), reference


def score_design(design, trials, fit):
    metrics = [
        vernier_scores(
            trial.references[trial.score_span, 1],
            predict(*design[trial.number], fit)[:, None],
        )[0]
        for trial in trials
    ]
    return balanced(np.asarray(metrics), trials, range(len(trials)))


def known_input_check(fit, geometry):
    _, delays, radial, _ = geometry
    time = np.arange(460) / 10
    depth = np.interp(
        time,
        [0, 4, 8, 12, 16, 18, 22, 23, 24, 25, 30, 34, 39, 43, 46],
        [
            0,
            1.2,
            1.2,
            -1.2,
            -1.2,
            0.25,
            0.25,
            -0.5,
            0.9,
            0.3,
            0.3,
            3.0,
            3.0,
            -3.0,
            -3.0,
        ],
    )
    axes = [depth, np.zeros(len(time))]
    if radial:
        axes.append(np.ones(len(time)))
    past = lag_deltas(np.column_stack(axes), delays)
    output = predict(depth, past, fit)
    hold_bins = [(4, 8), (12, 16), (18, 22), (25, 30), (34, 39), (43, 46)]
    held_error, first_two_seconds = [], []
    absolute_error = np.abs(output - (0.5 + fit[0] * depth))
    for start, end in hold_bins:
        settled = (time >= start + max(delays) / 10) & (time < end)
        transient = (time >= start) & (time < start + max(delays) / 10)
        held_error.append(float(np.max(absolute_error[settled])))
        first_two_seconds.append(float(np.max(absolute_error[transient])))
    return {
        "known_input_r": float(np.corrcoef(depth, output)[0, 1]),
        "max_stationary_error_after_history_s": max(held_error),
        "max_stationary_error_before_history_expires": max(first_two_seconds),
        "history_s": max(delays) / 10,
        "lowest_held_level": float(output[-1]),
        "highest_held_level": float(output[385]),
    }


def timing_audit(trials, replay):
    """Assess whether just shifting each existing waveform can explain its score."""
    shifts = np.arange(-15, 16)
    development = [i for i, trial in enumerate(trials) if trial.repeat <= 4]
    reserved = [i for i, trial in enumerate(trials) if trial.repeat >= 5]
    audit = {}
    for name, group in (
        ("fixed_center_tilt", "control"),
        ("harmonic_guard", "harmonic"),
    ):
        family = json.loads((replay / f"pilot-winners-{group}.json").read_bytes())
        tracks = {
            (row["condition"], row["repeat"]): row["tracks"] for row in family["trials"]
        }
        rows = []
        for trial in trials:
            track = np.asarray(
                tracks[trial.condition, trial.repeat][trial.pilot - 1], dtype=float
            )
            if not np.array_equal(track[:, 0], trial.elapsed_ms):
                raise ValueError(f"{name} clock differs from the original pilot grid")
            wave = track[trial.score_span, 1]
            belt = trial.references[trial.score_span, 1]
            use = np.arange(15, len(wave) - 15)
            shifted = wave[use[:, None] + shifts]
            if not np.isfinite(shifted).all():
                raise ValueError(f"{name} has missing values in the timing audit")
            rows.append(correlations(shifted, belt[use, None])[:, 0])
        rows = np.asarray(rows)
        dev = balanced(rows, trials, development)
        test = balanced(rows, trials, reserved)
        causal = int(np.argmax(dev[:16]))
        unrestricted = int(np.argmax(dev))
        audit[name] = {
            "r_original_clock": test[15],
            "r_best_development_causal_shift": test[causal],
            "causal_shift_s": shifts[causal] / 10,
            "r_best_development_unrestricted_shift": test[unrestricted],
            "unrestricted_shift_s": shifts[unrestricted] / 10,
            "r_best_shift_per_reserved_trial": balanced(
                rows.max(axis=1), trials, reserved
            ),
        }
    return audit


def report(data, replay):
    trials = load_trials(replay)
    people = {}
    for inputs, scored in pilot_inputs(data, trials):
        person = scored[0][0].pilot
        people[person] = (
            [trial for trial, _ in scored],
            portable_features(inputs, scored, fixed_center=True, fixed_posture=True),
        )
    result = {
        "other_wearer_transfer": {},
        "same_wearer_diagnostic": {},
        "timing_audit": timing_audit(trials, replay),
    }
    for donor, (donor_trials, donor_designs) in people.items():
        training = [trial for trial in donor_trials if trial.repeat <= 3]
        tuning = [trial for trial in donor_trials if trial.repeat == 4]
        geometries = [
            geometry
            for geometry in donor_designs
            if max(geometry[1]) == 20 and geometry[3] is None
        ]
        recipes, scores = [], []
        for geometry in geometries:
            design = donor_designs[geometry]
            arrays = training_arrays(design, training)
            for gain, penalty in product((0.8, 1.4, 2.0), (0.001, 0.02)):
                fit = fit_timing(*arrays, gain, penalty)
                recipes.append((geometry, gain, penalty))
                scores.append(score_design(design, tuning, fit))
        leaders = select_leaders(np.asarray(scores))
        for title, index in leaders.items():
            geometry, gain, penalty = recipes[index]
            fit = fit_timing(
                *training_arrays(donor_designs[geometry], training + tuning),
                gain,
                penalty,
            )
            for receiver, (receiver_trials, designs) in people.items():
                reserved = [trial for trial in receiver_trials if trial.repeat >= 5]
                metrics = score_design(designs[geometry], reserved, fit)
                regime = (
                    "same_wearer_diagnostic"
                    if receiver == donor
                    else "other_wearer_transfer"
                )
                receiver_report = result[regime].setdefault(
                    receiver,
                    {
                        "donor": donor,
                        "training_trials": len(training),
                        "selection_trials": len(tuning),
                        "reserved_trials": len(reserved),
                        "settings": len(recipes),
                        "leaders": {},
                    },
                )
                receiver_report["leaders"][title] = {
                    "configuration": recipes[index],
                    "optimizer_converged_after_refit": bool(fit[-1]),
                    "reserved": dict(zip(OUTCOMES, metrics.tolist(), strict=True)),
                    "simulation": known_input_check(fit, geometry),
                }
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
