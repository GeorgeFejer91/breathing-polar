# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib==3.10.8", "numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5", "scikit-learn==1.8.0", "scipy==1.17.1", "threadpoolctl==3.6.0"]
# ///
"""Test independent back motion and chest-only transfer against measured respiration."""

import argparse
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from benchmark_adaptive_feedback import read_pilots, replay_with_marked_rest, summarize
from benchmark_emowear_nonlinear_transfer import block_mean
from benchmark_emowear_to_polar import archive_signals, h10_signals
from benchmark_emowear_transfer import (
    GROUPS,
    MAX_TRAINING_ID,
    choose_population_axis,
    load_records,
    score_group,
    summarize_rows,
)
from benchmark_packet_coupling import pace_in_pilot_rests
from benchmark_polar_height_correction import path_residual, trailing_features
from benchmark_polar_only import spans
from benchmark_quiet_levels import PRIMARY
from benchmark_volitional_feedback import OUTCOMES as H10_OUTCOMES
from polar_repeat_setup import HZ, unit
from reconstruct_pilot_feedback import ROOT
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits

BACK_FILES = ("signals-back-acc.csv", "signals-back-gyro.csv")
BACK_AXES = ("x3_lsm6dsox", "y3_lsm6dsox", "z3_lsm6dsox")
CHEST = "chest accelerometer"
BACK = (
    "back tilt removal",
    "half back tilt removal",
    "slow back tilt removal",
    "back signal only",
)
SINGLE = (
    "chest-only correction",
    "half chest-only correction",
    "chest-only correction at rest mark",
)
EXTERNAL = (CHEST, *BACK, SINGLE[0])
# Eight paired EmoWear development wearers, with the original 0.03 penalty.
REPLAY_CHEST_WEIGHTS = (-0.29787089644194981, 0.17109558427491067)


class Person(NamedTuple):
    code: int
    clock: np.ndarray
    reference: np.ndarray
    signals: np.ndarray
    setup: slice
    seated: list[tuple[float, float]]
    walking: list[tuple[float, float]]
    posture: np.ndarray
    back_correction: np.ndarray
    retention: float


def trailing_rows(stamps, values, clock):
    """Average only rows observed in the previous 100 ms of the aligned clock."""
    before = np.searchsorted(stamps, clock - 1 / HZ + 1e-10, side="right")
    now = np.searchsorted(stamps, clock, side="right")
    count = now - before
    sum_rows = np.vstack((np.zeros((1, 3)), np.cumsum(values, axis=0)))
    return np.divide(
        sum_rows[now] - sum_rows[before],
        count[:, None],
        out=np.full((len(clock), 3), np.nan),
        where=(count >= 2)[:, None],
    )


def load_back_rows(path, columns, clock):
    names = ["timestamp", *columns]
    rows = pd.read_csv(path, usecols=names).loc[:, names].dropna().to_numpy(dtype=float)
    if not len(rows) or not np.isfinite(rows).all() or np.any(np.diff(rows[:, 0]) < 0):
        raise ValueError(
            f"Expected a finite chronological reference channel in {path.name}"
        )
    return trailing_rows(rows[:, 0], rows[:, 1:] / 1000, clock)


def back_gravity(accel, degrees_per_second):
    """Fuse the gyro rotation with gravity, reinitializing after missing packets."""
    valid = np.isfinite(accel).all(axis=1) & np.isfinite(degrees_per_second).all(axis=1)
    valid &= np.linalg.norm(accel, axis=1) > 0.5
    rotations = Rotation.from_rotvec(
        -np.deg2rad(degrees_per_second[valid]) / HZ
    ).as_matrix()
    rotations_by_row = np.full((len(accel), 3, 3), np.nan)
    rotations_by_row[valid] = rotations
    result = np.full_like(accel, np.nan, dtype=float)
    blend = 1 - np.exp(-1 / (0.50 * HZ))
    for portion in spans(valid):
        g = unit(accel[portion.start])
        result[portion.start] = g
        for i in range(portion.start + 1, portion.stop):
            prediction = rotations_by_row[i] @ g
            measured = unit(accel[i])
            g = unit((1 - blend) * prediction + blend * measured)
            result[i] = g
    return result


def back_projection(base, attitude, setup):
    """Learn common changes from the largest back movements in early setup."""
    b, g = base[setup], attitude[setup]
    lag = HZ // 2
    x, y = g[lag:] - g[:-lag], b[lag:] - b[:-lag]
    valid = np.isfinite(x).all(axis=1) & np.isfinite(y)
    if valid.sum() < 30:
        raise ValueError("Too few paired half-second setup movements")
    x, y = x[valid], y[valid]
    amount = np.linalg.norm(x, axis=1)
    use = amount >= np.quantile(amount, 0.75)
    x, y = x[use], y[use]
    scatter = x.T @ x
    weights = np.linalg.solve(
        scatter + max(0.10 * np.trace(scatter), 1e-10) * np.eye(3), x.T @ y
    )
    neutral = unit(np.nanmedian(g, axis=0))
    correction = (attitude - neutral) @ weights
    both = np.isfinite(b) & np.isfinite(correction[setup])
    centered = b[both] - b[both].mean()
    proposed = correction[setup][both]
    removed = float(
        centered @ (proposed - proposed.mean()) / max(centered @ centered, 1e-12)
    )
    fraction = 0.25 / max(0.25, removed)
    return fraction * correction, neutral, 1.0 - fraction * removed


def chest_fields(signals, setup):
    residual, slope = path_residual(setup, signals)
    return np.tanh(residual), slope


def chest_adjustment(signals, setup, weights):
    features, slope = chest_fields(signals, setup)
    scale = 0.75 / max(0.75, np.abs(weights) @ abs(slope))
    return scale * (features @ weights)


def learn_chest_only(development):
    moments = []
    for row in development:
        features, _ = chest_fields(row.signals, row.signals[row.setup])
        by_window = []
        for start, end in row.seated + row.walking:
            take = slice(*np.searchsorted(row.clock, (start, end)))
            x, y = (
                block_mean(features[take], 4 * HZ),
                block_mean(row.back_correction[take], 4 * HZ),
            )
            complete = np.isfinite(x).all(axis=1) & np.isfinite(y)
            if complete.any():
                design, target = x[complete], y[complete]
                by_window.append(
                    (design.T @ design / len(target), design.T @ target / len(target))
                )
        if by_window:
            moments.append(
                [np.mean(group, axis=0) for group in zip(*by_window, strict=True)]
            )
    if len(moments) != len(development):
        raise ValueError("Missing paired posture periods in training")
    gram, rhs = [np.mean(group, axis=0) for group in zip(*moments, strict=True)]
    return np.linalg.solve(gram + 0.03 * np.eye(len(rhs)), rhs)


def prepare(folder):
    by_code = {
        int(p.name[:2]): p
        for p in folder.iterdir()
        if p.is_dir()
        and p.name[:2].isdigit()
        and all((p / fname).is_file() for fname in BACK_FILES)
    }
    records, _ = load_records(folder, codes=by_code)
    available = [record for record in records if record[0] in by_code]
    development = [r for r in available if r[0] <= MAX_TRAINING_ID]
    reserved = [r for r in available if r[0] > MAX_TRAINING_ID][:12]
    if len(development) < 6 or len(reserved) != 12:
        raise ValueError(
            "Expected the early paired development cohort and 12 paired reserved wearers"
        )
    people = []
    orientation = choose_population_axis(development)
    for record in development + reserved:
        code, clock, setup, _reference, _fast, _packet, periods = record
        [(base, reference, signals, _, _)] = archive_signals([record], orientation)
        seated = periods[GROUPS[0]] + periods[GROUPS[1]]
        location = by_code[code]
        accel = load_back_rows(location / BACK_FILES[0], BACK_AXES, clock)
        gyro = load_back_rows(location / BACK_FILES[1], tuple("xyz"), clock)
        attitude = back_gravity(accel, gyro)
        estimate, neutral, retention = back_projection(base, attitude, setup)
        degrees = np.rad2deg(np.arccos(np.clip(attitude @ neutral, -1, 1)))
        people.append(
            Person(
                code,
                clock,
                reference,
                signals,
                setup,
                seated,
                periods[GROUPS[2]],
                degrees,
                estimate,
                retention,
            )
        )
    return people[: len(development)], people[len(development) :]


def external_results(people, weights):
    cohorts = {"seated": [], "walking": [], "seated_with_larger_back_angle": []}
    prediction = []
    for row in people:
        base = row.signals[:, 0]
        teacher = row.back_correction
        slow = trailing_features(teacher[:, None], 4 * HZ)[:, 0]
        student = chest_adjustment(row.signals, row.signals[row.setup], weights)
        bank = np.column_stack(
            (
                base,
                base - teacher,
                base - 0.5 * teacher,
                base - slow,
                0.5 + teacher,
                base - student,
            )
        )
        greater = []
        for start, end in row.seated:
            take = slice(*np.searchsorted(row.clock, (start, end)))
            degrees = row.posture[take]
            if np.isfinite(degrees).all() and np.median(degrees) >= 2.0:
                greater.append((start, end))
            x, y = block_mean(student[take], 4 * HZ), block_mean(teacher[take], 4 * HZ)
            valid = np.isfinite(x) & np.isfinite(y)
            if valid.any():
                prediction.append(
                    (
                        row.code,
                        np.mean((x[valid] - y[valid]) ** 2),
                        np.mean(y[valid] ** 2),
                    )
                )
        for name, periods in zip(
            cohorts, (row.seated, row.walking, greater), strict=True
        ):
            cohorts[name].append(
                score_group(row.clock, row.reference, bank, periods, methods=EXTERNAL)
            )
    group_errors = [
        np.mean([(m, z) for p, m, z in prediction if p == row.code], axis=0)
        for row in people
        if any(p == row.code for p, *_ in prediction)
    ]
    return {
        **{
            name: summarize_rows(rows, methods=EXTERNAL)
            if any(len(score) for score, _, _ in rows)
            else None
            for name, rows in cohorts.items()
        },
        "back_adjustment_recovery_rmse": float(
            np.sqrt(np.mean(group_errors, axis=0)[0])
        ),
        "zero_adjustment_rmse": float(np.sqrt(np.mean(group_errors, axis=0)[1])),
    }


def h10_posture_readouts(
    streams, timeline, parent, tracker, settings, weights=REPLAY_CHEST_WEIGHTS
):
    signals, setup, raw = h10_signals(streams, timeline, parent, tracker, settings)
    measured = np.column_stack((raw[0], signals[0][:, 1:]))
    candidate = chest_adjustment(measured, measured[setup], weights)
    correction = np.where(np.isfinite(candidate), candidate, 0.0)
    correction[: setup.stop] = 0
    base = signals[0][:, 0]
    recentered = replay_with_marked_rest(
        streams,
        timeline,
        parent - correction / settings["gain"],
        raw[0] - correction,
        settings,
    )
    return np.column_stack(
        (base, base - correction, base - 0.5 * correction, recentered)
    )


def h10_results(data, replay, weights):
    methods = (CHEST, *SINGLE)
    errors = []

    def build(streams, timeline, parent, tracker, settings):
        return h10_posture_readouts(
            streams, timeline, parent, tracker, settings, weights
        )

    def observe(trial, _ticks, reference, wave):
        if trial.repeat >= 5:
            errors.append(
                (
                    trial.pilot,
                    np.mean(block_mean(wave - reference[:, None], HZ) ** 2, axis=0),
                )
            )

    pilots = read_pilots(
        data,
        replay,
        build,
        chronological=True,
        observe_trial=observe,
        fixed_columns=range(len(methods)),
    )
    scores, rests = summarize(pilots, False, names=methods)
    width = np.concatenate([r["motion"] for r in rests])
    height = np.concatenate([r["errors"] for r in rests])
    mse = np.mean(
        [np.mean([m for p, m in errors if p == pilot], axis=0) for pilot in (1, 2)],
        axis=0,
    )
    for i, method in enumerate(methods):
        scores[method].update(
            quiet_joint_pass=int(
                ((width[:, i] <= PRIMARY) & (height[:, i] <= PRIMARY)).sum()
            ),
            pace=pace_in_pilot_rests(rests, i),
            one_second_level_rmse=float(np.sqrt(mse[i])),
        )
    correlations = [
        np.mean(
            [row[:, H10_OUTCOMES.index("r")] for repeat, row in paced if repeat >= 5],
            axis=0,
        )
        for paced, _ in pilots
    ]
    return {
        "reserved_trials": len(errors),
        "methods": scores,
        "pilot_correlations": [
            dict(zip(methods, row.tolist(), strict=True)) for row in correlations
        ],
    }


def report(folder, data, replay):
    development, reserved = prepare(folder)
    weights = learn_chest_only(development)
    return {
        "development_wearers": len(development),
        "reserved_emowear_wearers": len(reserved),
        "back_calibration_minimum_retention": min(
            row.retention for row in development + reserved
        ),
        "emowear_scores": external_results(reserved, weights),
        "shared_chest_weights": weights.tolist(),
        "h10_scores": h10_results(data, replay, weights),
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
