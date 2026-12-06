# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "matplotlib==3.10.8", "numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5",
#     "scikit-learn==1.8.0", "scipy==1.17.1", "threadpoolctl==3.6.0",
# ]
# ///
"""Test whether a Polar height selector learned on one wearer transfers to another."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_paired_deviations import evaluate
from benchmark_polar_change_mix import blend_changes, score_trial, summarize_rows
from benchmark_polar_correlation import load_trials
from benchmark_polar_only import spans
from benchmark_polar_waveform_mix import BASE, load_bank, quiet_banks
from benchmark_quiet_levels import PRIMARY
from benchmark_rotor_axis_setup import (
    ADJUSTED_HOLDS_S,
    FULL_HOLDS_S,
    PROFILE_S,
    positions,
)
from reconstruct_pilot_feedback import ROOT
from score_wearer_control import waveform
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

RIDGE = "ridge current"
HISTORY = "ridge history"
TREE = "small tree history"
TREE_STEPS = "small tree history with movement limits"
CHANGES = "previous bounded change rule"
NAMES = (BASE, CHANGES, RIDGE, HISTORY, TREE, TREE_STEPS)
LAGS = (1, 3, 10)


def polar_features(bank, base, *, history):
    """Use readout differences and completed motion, with no absolute height or phase."""
    relative = bank - bank[:, [base]]
    if not history:
        return relative
    motion = np.full((len(bank), 4 * len(LAGS)), np.nan)
    for region in spans(np.isfinite(bank).all(axis=1)):
        levels = bank[region]
        index = np.arange(len(levels))
        for i, lag in enumerate(LAGS):
            step = levels - levels[np.maximum(index - lag, 0)]
            motion[region, 4 * i : 4 * i + 4] = np.column_stack(
                (step[:, base], np.quantile(step, (0.10, 0.50, 0.90), axis=1).T)
            )
    return np.column_stack((relative, motion))


def impose_change_limits(bank, desired):
    """Stay inside current levels and take only steps supported by the readouts."""
    result = np.full(len(bank), np.nan)
    available = np.isfinite(bank).all(axis=1) & np.isfinite(desired)
    for region in spans(available):
        levels = bank[region]
        lo, hi = levels.min(axis=1), levels.max(axis=1)
        steps = np.diff(levels, axis=0)
        previous = result[region.start] = np.clip(desired[region.start], lo[0], hi[0])
        for offset, (small, large) in enumerate(
            zip(steps.min(axis=1), steps.max(axis=1), strict=True), 1
        ):
            lower = max(lo[offset], previous + small)
            upper = min(hi[offset], previous + large)
            tick = region.start + offset
            previous = result[tick] = np.clip(desired[tick], lower, upper)
    return result


def fit_selectors(groups, base):
    """Fit the closest attainable donor height, with equal condition and trial weight."""
    features, targets, weights = [], [], []
    for group in groups.values():
        for bank, reference, window in group:
            sample = bank[window]
            closest = np.clip(reference, sample.min(axis=1), sample.max(axis=1))
            features.append(polar_features(bank, base, history=True)[window])
            targets.append(closest - sample[:, base])
            weights.append(np.full(len(sample), 1 / (len(group) * len(sample))))
    x, y = np.vstack(features), np.concatenate(targets)
    weight = np.concatenate(weights)
    weight *= len(weight) / np.sum(weight)
    models = {
        RIDGE: make_pipeline(StandardScaler(), Ridge(alpha=20)),
        HISTORY: make_pipeline(StandardScaler(), Ridge(alpha=20)),
        TREE: HistGradientBoostingRegressor(
            max_iter=80,
            max_leaf_nodes=7,
            min_samples_leaf=100,
            l2_regularization=1,
            early_stopping=False,
            random_state=27,
        ),
    }
    count = x.shape[1] - 4 * len(LAGS)
    models[RIDGE].fit(x[:, :count], y, ridge__sample_weight=weight)
    models[HISTORY].fit(x, y, ridge__sample_weight=weight)
    models[TREE].fit(x, y, sample_weight=weight)
    return models


def predict(bank, base, published, models):
    features = polar_features(bank, base, history=True)
    usable = np.isfinite(features).all(axis=1)
    outputs = np.full((len(bank), len(NAMES)), np.nan)
    outputs[:, 0] = bank[:, base]
    outputs[:, 1] = blend_changes(
        bank[:, :published], 0.15, 0, primary=base, step_trim=0.1
    )
    if not usable.any():
        return outputs
    sample = bank[usable]
    lo, hi = sample.min(axis=1), sample.max(axis=1)
    for col, (name, model) in enumerate(models.items(), 2):
        x = features[usable, : bank.shape[1]] if name == RIDGE else features[usable]
        outputs[usable, col] = np.clip(sample[:, base] + model.predict(x), lo, hi)
    outputs[:, -1] = impose_change_limits(bank, outputs[:, -2])
    return outputs


def score_quiet(windows, base, published, models):
    results = []
    for pilot, bank, reference in windows:
        levels = predict(bank, base, published, models[pilot])
        mae = np.mean(abs(levels - reference[:, None]), axis=0)
        width = np.ptp(np.quantile(levels, (0.05, 0.95), axis=0), axis=0)
        results.append((mae, width))
    mae, width = np.moveaxis(np.asarray(results), 1, 0)
    assert len(mae) == 12
    return {
        name: {
            "median_height_mae": float(np.median(mae[:, col])),
            "median_movement": float(np.median(width[:, col])),
            "steady": int((width[:, col] <= PRIMARY).sum()),
            "joint_pass": int(
                ((mae[:, col] <= PRIMARY) & (width[:, col] <= PRIMARY)).sum()
            ),
        }
        for col, name in enumerate(NAMES)
    }


def scenario(periods, phase, shared):
    ends = PROFILE_S[-1] + np.r_[0, np.cumsum(periods)]
    time = np.arange(0, ends[-1], 0.1)
    angle = 2 * np.pi * np.interp(time, ends, np.arange(len(ends)))
    envelope = np.interp(time, ends, np.linspace(0.13, 0.46, len(ends)))
    reference = 0.5 + positions(time) / 8 + envelope * (1 - np.cos(angle))
    slow = 0.14 * np.sin(2.4 * time + phase)
    fast = 0.07 * np.cos(3.2 * time - phase)
    offsets = np.array([0, -0.02, -0.07, 0.03, 0.07])
    distortion = slow[:, None] * [1, -0.3, 0.6, -0.5, 0.1] + fast[:, None] * [
        0,
        1,
        0,
        0,
        -1,
    ]
    bank = reference[:, None] + offsets + distortion + shared * slow[:, None]
    return time, bank, reference


def simulation():
    donor = [scenario([8, 6, 4, 2, 4, 2, 5, 3], phase, 0) for phase in (0, 1, 2)]
    model = fit_selectors({0: [(bank, ref, slice(None)) for _, bank, ref in donor]}, 0)
    result = {}
    for name, shared in (
        ("different disturbance timing", 0),
        ("shared unobserved error", 1),
    ):
        time, bank, ref = scenario([9.5, 7.3, 5, 3.1, 4, 2.4, 1.8, 2.1], 2.8, shared)
        late = [
            (time >= end - 1) & (time < end)
            for _, end in (*FULL_HOLDS_S, *ADJUSTED_HOLDS_S)
        ]
        heights = np.array([np.median(ref[w]) for w in late])
        moving = time >= PROFILE_S[-1]
        scores = {}
        for method, output in zip(
            NAMES, predict(bank, 0, bank.shape[1], model).T, strict=True
        ):
            held = np.array([np.median(output[w]) for w in late])
            scores[method] = {
                "worst_fourth_second_mae": max(
                    float(np.mean(abs(output[w] - ref[w]))) for w in late
                ),
                "worst_fourth_second_motion": max(
                    float(np.ptp(output[w])) for w in late
                ),
                "adjustment_gain": (
                    (held[2:] - held[:2]) / (heights[2:] - heights[:2])
                ).tolist(),
                "varying_pace_r": waveform(ref[moving], output[moving])["signed_r"],
            }
        result[name] = scores
    return result


def report(data, replay):
    trials = load_trials(replay, include_setup=True)
    columns, banks, native = load_bank(data, replay, trials, full_native=True)
    base = columns.index(BASE)
    published = len(columns)
    reserved = [t for t in trials if t.repeat in (5, 6)]
    assert len(reserved) == 24
    models, development = {}, {}
    for donor in (1, 2):
        stop = min(t.number for t in reserved if t.pilot == donor)
        groups, numbers = {}, []
        for t in trials:
            if t.pilot != donor or not 1 < t.number < stop or t.repeat >= 5:
                continue
            bank, take = banks[donor, t.number], t.score_span
            y = t.references[take, 1]
            if len(y) and np.isfinite(bank[take]).all() and np.isfinite(y).all():
                groups.setdefault(t.condition, []).append((bank, y, take))
                numbers.append(t.number)
        models[donor] = fit_selectors(groups, base)
        development[donor] = {"trial_numbers": numbers, "first_reserved": stop}
    estimates, scores, calibration = {}, [], []
    for t in reserved:
        key = t.pilot, t.number
        take = t.score_span
        reference = t.references[take, 1]
        estimates[key] = predict(banks[key], base, published, models[3 - t.pilot])
        scores.append(score_trial(t, reference, estimates[key][take]))
        same_wearer = predict(banks[key], base, published, models[t.pilot])
        calibration.append(score_trial(t, reference, same_wearer[take]))
    paired = evaluate(reserved, estimates, NAMES)
    return {
        "development_by_donor": development,
        "reserved_trials": len(reserved),
        "paced": summarize_rows(scores, reserved, NAMES, balanced_trials=True),
        "paced_by_pilot": {
            pilot: summarize_rows(
                [s for t, s in zip(reserved, scores, strict=True) if t.pilot == pilot],
                [t for t in reserved if t.pilot == pilot],
                NAMES,
                balanced_trials=True,
            )
            for pilot in (1, 2)
        },
        "paired_repeats": paired["balanced"],
        "quiet_windows_reset_at_start": score_quiet(
            quiet_banks(replay, columns, native),
            base,
            published,
            {1: models[2], 2: models[1]},
        ),
        "diagnostic_same_wearer_vernier_fit": summarize_rows(
            calibration, reserved, NAMES, balanced_trials=True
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
