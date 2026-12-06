# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pandas==3.0.1", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Test fixed-gain causal histories on the paired Stillness 2025 chest vest signals."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from benchmark_chest_array import fixed_scale
from benchmark_off_path_control import hindsight_r
from benchmark_polar_only import spans
from benchmark_stillness_transfer import (
    DEVELOPMENT,
    GROUPS,
    HZ,
    RESERVED,
    SCORE_S,
    SETUP_S,
    score_group,
    segment_grid,
    summarize,
    unit,
    wearer_data,
)
from scipy.optimize import lsq_linear
from score_wearer_control import waveform
from threadpoolctl import threadpool_limits

LAGS = (3, 8, 15, 30)
WIDTHS = (4, 4 + 3 * 4, 4 + len(LAGS) * 4)
METHODS = ("shared vest axis", "current XYZ and magnitude", "past 1.5 s", "past 3 s")
SHARED_AXIS = np.array([0.0, 1.0, 0.0])
GAIN_FLOOR = 0.35
RIDGE = 0.01


def differences(levels, offsets):
    """Form changes within uninterrupted coverage and never across a dropout."""
    features = np.full((len(levels), levels.shape[1] * len(offsets)), np.nan)
    for run in spans(np.isfinite(levels).all(axis=1)):
        x = levels[run]
        tick = np.arange(len(x))
        features[run] = np.column_stack(
            [x[np.clip(tick + step, 0, len(x) - 1)] - x for step in offsets]
        )
    return features


def prepare(acceleration, belt, setup, shared_axis):
    orientation = unit(acceleration)
    axis = int(np.argmax(abs(shared_axis)))
    auxiliary = [i for i in range(3) if i != axis]
    levels, _ = fixed_scale(
        np.column_stack(
            (
                orientation @ shared_axis,
                orientation[:, auxiliary],
                np.linalg.norm(acceleration, axis=1),
            )
        ),
        setup,
    )
    reference, _ = fixed_scale(belt, setup & np.isfinite(belt))
    past = differences(levels, tuple(-lag for lag in LAGS))
    return np.column_stack((levels, past)), reference


def complete_minutes(features, reference, intervals):
    for lo, hi in intervals:
        for start in range(lo, hi - SCORE_S * HZ + 1, SCORE_S * HZ):
            take = slice(start, start + SCORE_S * HZ)
            if np.isfinite(features[take]).all() and np.isfinite(reference[take]).all():
                yield features[take], reference[take]


def fit(records, people, width):
    """Give each development wearer equal weight and preserve direct static gain."""
    evidence = []
    for person in people:
        samples, reference = records[person]
        x = samples[:, :width]
        evidence.append((x / np.sqrt(len(x)), reference / np.sqrt(len(x))))
    x = np.concatenate([a for a, _ in evidence])
    reference = np.concatenate([b for _, b in evidence])
    weight_floor = np.r_[GAIN_FLOOR, np.full(width - 1, -np.inf)]
    penalty = np.eye(width) * np.sqrt(RIDGE)
    return lsq_linear(
        np.vstack((x, penalty)),
        np.r_[reference, np.zeros(width)],
        bounds=(weight_floor, np.inf),
    ).x


def models(records, people):
    return [fit(records, people, width) for width in WIDTHS]


def waveforms(features, weights):
    return np.column_stack(
        (features[:, 0], *(features[:, : len(coef)] @ coef for coef in weights))
    )


def evaluate(record, weights, groups):
    samples, reference = record
    estimates = waveforms(samples, weights)
    return {
        name: score_group(reference, estimates, groups[name], METHODS)
        for name in GROUPS
    }


def earlier_half_transfer(x, y):
    """Use a belt-assisted fit on the first half, then score beyond the longest lag."""
    middle = len(x) // 2
    train_x, train_y = x[:middle], y[:middle]
    center = train_x.mean(axis=0)
    coef = np.linalg.lstsq(train_x - center, train_y - train_y.mean(), rcond=1e-8)[0]
    test = slice(middle + max(LAGS), None)
    return waveform(y[test], (x[test] - center) @ coef)["signed_r"]


def time_diagnostics(records, groups):
    results = {}
    for group, intervals in groups.items():
        values, transfers = [], []
        for samples, reference in records:
            rows, transfer = [], []
            for x, y in complete_minutes(samples, reference, intervals):
                future = differences(x[:, :4], LAGS)
                rows.append(
                    (
                        hindsight_r(x[:, 0], x[:, 1:4], y),
                        hindsight_r(x[:, 0], x[:, 1:], y),
                        hindsight_r(x[:, 0], np.column_stack((x[:, 1:], future)), y),
                    )
                )
                score = earlier_half_transfer(x, y)
                if score is not None:
                    transfer.append(score)
            if rows:
                values.append(np.asarray(rows))
            if transfer:
                transfers.append(np.asarray(transfer))
        pool = np.concatenate(values)
        transfer_scores = np.concatenate(transfers)
        results[group] = {
            "windows": len(pool),
            "median_r": np.median(
                [np.median(w, axis=0) for w in values], axis=0
            ).tolist(),
            "windows_at_0_90": np.sum(pool >= 0.90, axis=0).tolist(),
            "strongest_r": pool.max(axis=0).tolist(),
            "earlier_half_fit": {
                "median_r": float(np.median([np.median(w) for w in transfers])),
                "windows": len(transfer_scores),
                "windows_at_0_90": int(np.sum(transfer_scores >= 0.90)),
            },
        }
    return results


def simulation(weights):
    # Stable motion channels, high and low levels beyond their setup span.
    states = np.array([-1.0, -0.94, 1.3, 1.36, 1.30, -1.0])
    held = np.repeat(states, 4 * HZ)
    inputs = np.column_stack((held, np.zeros((len(held), 3))))
    features = np.column_stack(
        (inputs, differences(inputs, tuple(-lag for lag in LAGS)))
    )
    estimates = waveforms(features, weights).reshape(len(states), 4 * HZ, len(METHODS))
    settled = estimates[:, max(LAGS) :]
    at_end = settled[:, -1]
    return {
        "first_second_max_height_error": np.max(
            abs(estimates[:, :HZ] - at_end[:, None, :]), axis=(0, 1)
        ).tolist(),
        "fourth_second_max_height_error": np.max(
            abs(estimates[:, -HZ:] - at_end[:, None, :]), axis=(0, 1)
        ).tolist(),
        "settled_width": np.max(np.ptp(settled, axis=1), axis=0).tolist(),
        "repeat_high_difference": abs(at_end[4] - at_end[2]).tolist(),
        "repeat_low_difference": abs(at_end[5] - at_end[0]).tolist(),
        "gain_on_small_low_change": (
            (at_end[1] - at_end[0]) / (states[1] - states[0])
        ).tolist(),
        "gain_on_small_high_change": (
            (at_end[3] - at_end[2]) / (states[3] - states[2])
        ).tolist(),
    }


def report(path):
    with ZipFile(path) as archive:
        ticks, setup, groups = segment_grid(archive)
        raw = {
            person: wearer_data(archive, person, ticks)
            for person in (*DEVELOPMENT, *RESERVED)
        }
    prepared = {}
    for person, (acceleration, belt) in raw.items():
        if (setup & np.isfinite(belt)).sum() >= 0.8 * SETUP_S * HZ and np.isfinite(
            acceleration[setup]
        ).all():
            prepared[person] = prepare(acceleration, belt, setup, SHARED_AXIS)
    training = {}
    for person in DEVELOPMENT:
        windows = list(complete_minutes(*prepared[person], groups["later standstill"]))
        training[person] = tuple(
            np.concatenate(parts) for parts in zip(*windows, strict=True)
        )
    development = summarize(
        [
            evaluate(
                prepared[p],
                models(training, [q for q in DEVELOPMENT if q != p]),
                groups,
            )
            for p in DEVELOPMENT
        ],
        METHODS,
    )
    earlier = development["later standstill"]["methods"]
    selected = max(METHODS, key=lambda method: earlier[method]["waveform"]["r"])
    weights = models(training, DEVELOPMENT)
    reserved = [prepared[p] for p in RESERVED if p in prepared]
    return {
        "version": "10.5281/zenodo.21964815",
        "development_wearers": len(DEVELOPMENT),
        "reserved_wearers": len(reserved),
        "selected": selected,
        "development": development,
        "reserved": summarize(
            [evaluate(record, weights, groups) for record in reserved], METHODS
        ),
        "diagnostic_order": ("current", "current and past", "current, past and future"),
        "hindsight": time_diagnostics(reserved, groups),
        "simulation": simulation(weights),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.archive), indent=2, allow_nan=False))
