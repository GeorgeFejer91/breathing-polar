# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Transfer a Vernier-trained, finite-history correction to another Polar-only wearer."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_polar_correlation import balanced, load_trials
from benchmark_polar_only import HZ, packet_grid, spans
from benchmark_volitional_feedback import OUTCOMES, ROOT, pilot_inputs, vernier_scores
from benchmark_volitional_posture import lag_deltas, posture_weight, tilt_coordinates
from polar_signal_processing import ema
from threadpoolctl import threadpool_limits

DELAYS = ((2, 4, 8), (2, 4, 8, 12, 16, 20))
GAINS = (0.65, 1.0, 1.4, 2.0)


def portable_features(inputs, scored):
    """Keep calibration, baseline and lateral subtraction independent of belt data."""
    packet, xyz, setup, windows, time = inputs
    grid, fresh, _ = packet_grid(packet, xyz, time)
    elapsed = time - windows[0][-2]
    cued = (elapsed >= 0) & (elapsed < 20) & fresh
    phase = np.sin(2 * np.pi * 0.1 * elapsed[cued])
    per_trial = {t.number: indices for t, indices in scored}
    out = {}
    for seconds in (0.12, 0.38):
        points, calibrated = tilt_coordinates(grid, fresh, setup[30], cued, phase, seconds)
        lo, hi = np.quantile(calibrated[:, 0], (0.05, 0.95))
        span = max(0.002, 1.4 * (hi - lo))
        center = np.median(calibrated, axis=0)
        radial = np.full(len(time), np.nan)
        for segment in spans(fresh):
            radial[segment] = ema(np.linalg.norm(grid[segment], axis=1), seconds)
        for delays, use_radial, shrink in product(DELAYS, (False, True), (None, 0.20)):
            features = points / span
            if use_radial:
                features = np.column_stack((features, radial))
            design = np.full((len(time), features.shape[1] * len(delays)), np.nan)
            for segment in spans(fresh):
                design[segment] = lag_deltas(features[segment], delays)
            resting = []
            by_trial = {}
            for number, _, _, begin, _ in windows:
                recent = (time < begin) & (time >= begin - 5) & fresh
                if recent.sum() >= HZ:
                    resting.append(np.median(points[recent], axis=0))
                if number not in per_trial:
                    continue
                weight = posture_weight(np.asarray(resting), shrink)
                base = resting[-1] if recent.sum() >= HZ else center
                indices = per_trial[number]
                by_trial[number] = ((points[indices] - base) @ weight / span, design[indices])
            out[seconds, delays, use_radial, shrink] = by_trial
    return out


def fit_transfer(base, history, vernier, gain, penalty, fit_offset):
    """Constrain stationary gain to be positive and let only differences alter timing."""
    scale = np.maximum(1e-6, history.std(axis=0))
    x = history / scale
    residual = vernier - 0.5 - gain * base
    intercept = 0.0
    if fit_offset:
        x_center = x.mean(axis=0)
        x = x - x_center
        intercept = residual.mean()
        residual = residual - intercept
    gram = x.T @ x
    w = np.linalg.solve(gram + max(1e-8, penalty * np.trace(gram)) * np.eye(len(gram)), x.T @ residual)
    if fit_offset:
        intercept -= x_center @ w
    return gain, intercept, w / scale


def prediction(base, history, fitted):
    gain, intercept, weight = fitted
    return 0.5 + intercept + gain * base + history @ weight


def train(trials, features, recipe):
    feature_key, gain, penalty, fit_offset = recipe
    design = features[feature_key]
    base = np.concatenate([design[t.number][0] for t in trials])
    history = np.concatenate([design[t.number][1] for t in trials])
    vernier = np.concatenate([t.references[t.score_span, 1] for t in trials])
    return fit_transfer(base, history, vernier, gain, penalty, fit_offset)


def score_recipes(trials, features, recipes, fits):
    rows = []
    for t in trials:
        values = np.column_stack(
            [
                prediction(*features[recipe[0]][t.number], fitted)
                for recipe, fitted in zip(recipes, fits, strict=True)
            ]
        )
        rows.append(vernier_scores(t.references[t.score_span, 1], values))
    return balanced(np.asarray(rows), trials, range(len(trials)))


def held_level_check(fitted, feature_key):
    """Feed the donor model wearer-initiated high and low plateaus at new amplitudes."""
    _, delays, radial, _ = feature_key
    time = np.arange(600) / HZ
    level = np.interp(
        time,
        [0, 4, 8, 12, 16, 19, 21, 24, 27, 34, 38, 47, 51, 60],
        [0, 0.45, 0.45, -0.4, -0.4, 0.15, 0.15, -0.15, -0.15, 0.85, 0.85, 0.85, -0.85, -0.85],
    )
    channels = [level, np.zeros(len(level))]
    if radial:
        channels.append(np.ones(len(level)))
    output = prediction(level, lag_deltas(np.column_stack(channels), delays), fitted)
    hold = ((time >= 36) & (time < 46)) | (time >= 54)
    high = output[(time >= 40) & (time < 46)]
    low = output[time >= 54]
    return {
        "r": float(np.corrcoef(level, output)[0, 1]),
        "high": float(np.median(high)),
        "low": float(np.median(low)),
        "largest_difference_after_settling": float(np.max(np.abs(np.diff(output)[hold[1:] & hold[:-1]]))),
    }


def report(data, replay):
    trials = load_trials(replay)
    people = {}
    for raw, scored in pilot_inputs(data, trials):
        people[scored[0][0].pilot] = ([t for t, _ in scored], portable_features(raw, scored))
    results = {}
    for receiver in (1, 2):
        donor_trials, donor_features = people[3 - receiver]
        receiver_trials, receiver_features = people[receiver]
        training = [t for t in donor_trials if t.repeat <= 3]
        tuning = [t for t in donor_trials if t.repeat == 4]
        assess = [t for t in receiver_trials if t.repeat >= 5]
        recipes = list(product(donor_features, GAINS, (0.03, 0.15, 0.65), (False, True)))
        fits = [train(training, donor_features, recipe) for recipe in recipes]
        dev = score_recipes(tuning, donor_features, recipes, fits)
        # Select entirely on the donor. Give correlation, phase, and control equal weight.
        criteria = np.column_stack(
            (
                -dev[:, 0],
                -dev[:, 1],
                (dev[:, 6] + dev[:, 7]) / 2,
                (abs(dev[:, 8] - 1) + abs(dev[:, 9] - 1)) / 2,
            )
        )
        ranks = (criteria[None, :, :] < criteria[:, None, :]).mean(axis=1)
        balanced_rank = (ranks[:, 0] + ranks[:, 1] + (ranks[:, 2] + ranks[:, 3]) / 2) / 3
        leaders = {
            "Vernier correlation": np.argmax(dev[:, 0]),
            "joint shape phase and control": np.argmin(balanced_rank),
        }
        details = {}
        for label, i in leaders.items():
            recipe = recipes[i]
            fit = train(training + tuning, donor_features, recipe)
            measures = score_recipes(assess, receiver_features, [recipe], [fit])[0]
            details[label] = {
                "recipe": recipe,
                "reserved": dict(zip(OUTCOMES, measures.tolist(), strict=True)),
                "known_input_check": held_level_check(fit, recipe[0]),
            }
        results[receiver] = {
            "donor_fit_trials": len(training),
            "donor_selection_trials": len(tuning),
            "receiver_reserved_trials": len(assess),
            "settings": len(recipes),
            "leaders": details,
        }
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
