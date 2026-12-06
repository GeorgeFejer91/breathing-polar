# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pandas==3.0.1", "scipy==1.17.0", "scikit-learn==1.8.0", "matplotlib==3.10.8", "threadpoolctl==3.6.0"]
# ///
"""Audit waveform transfer from the Oslo standing shoulder accelerometers to their belt."""

import argparse
import csv
import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_off_path_control import hindsight_r
from benchmark_polar_correlation import spans
from benchmark_stillness_transfer import median_or_none, quiet_levels
from benchmark_volitional_feedback import OUTCOMES, vernier_scores
from threadpoolctl import threadpool_limits

HZ = 10
TICKS = np.arange(380 * HZ) / HZ
EARLY = slice(20 * HZ, 100 * HZ)
LATE = (slice(120 * HZ, 240 * HZ), slice(260 * HZ, 380 * HZ))
ADJUSTMENTS = np.arange(-20, 21, 2)
SHOULDERS = [f"CH{channel}_acc_{axis}" for channel in (1, 2) for axis in "xyz"]
RESULTS = (
    "r",
    "plv",
    "depth_ratio_at_vernier_turns",
    "return_ratio_at_vernier_turns",
    "level_rmse",
    "upper_mae_at_vernier_peak",
    "lower_mae_at_vernier_trough",
)


def belt_start_delta(filename, header):
    start = re.search(
        r"TIME_STAMP\s+(\d{4}-\d{2}-\d{2}, \d{2}:\d{2}:\d{2}\.\d+)", header
    )
    if start is None:
        raise ValueError("Missing Qualisys start timestamp")
    belt = datetime.strptime(Path(filename).stem[-19:], "%d_%m_%Y_%H_%M_%S")
    mocap = datetime.strptime(start[1], "%Y-%m-%d, %H:%M:%S.%f")
    return (mocap - belt).total_seconds()


def latest_means(time, values, ticks):
    end = np.searchsorted(time, ticks, side="right")
    begin = np.searchsorted(time, ticks - 0.12, side="right")
    valid = np.isfinite(values.reshape(len(values), 2, 3)).all(axis=2)
    count = np.vstack((np.zeros((1, 2)), np.cumsum(valid, axis=0)))
    samples = np.where(valid.repeat(3, axis=1), values, 0)
    sums = np.vstack((np.zeros((1, 6)), np.cumsum(samples, axis=0)))
    available = (count[end] - count[begin]).repeat(3, axis=1)
    required = int(np.ceil(0.8 * 0.12 / np.median(np.diff(time))))
    return np.divide(
        sums[end] - sums[begin],
        available,
        out=np.full((len(ticks), 6), np.nan),
        where=available >= required,
    )


def reference_view(reference, shift, ticks):
    index = np.rint(ticks * HZ).astype(int) + shift
    valid = (index >= 0) & (index < len(reference))
    result = np.full(len(ticks), np.nan)
    result[valid] = reference[index[valid]]
    return result


def fit_projection(features, reference):
    available = np.isfinite(features).all(axis=1) & np.isfinite(reference)
    if available.sum() < 60 * HZ:
        return None
    x, belt = features[available], reference[available]
    center, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 0.001)
    x = (x - center) / scale
    level = np.median(belt)
    spread = np.ptp(np.quantile(belt, (0.1, 0.9)))
    if spread < 1e-10:
        return None
    y = (belt - level) / spread
    beta = np.linalg.solve(
        x.T @ x / len(x) + 0.03 * np.eye(x.shape[1]), x.T @ y / len(x)
    )
    estimate = x @ beta + y.mean()
    if estimate.std() < 1e-10:
        return None
    return (
        float(np.corrcoef(estimate, y)[0, 1]),
        beta / scale,
        y.mean() - (beta / scale) @ center,
        level,
        spread,
    )


def fit_alignment(features, values, nominal):
    fitted = []
    for delta in ADJUSTMENTS:
        shift = nominal + delta
        belt = reference_view(values, shift, TICKS[EARLY])
        fit = fit_projection(features[EARLY], belt)
        if fit is not None:
            fitted.append((fit[0], -abs(delta), int(shift), *fit[1:]))
    if not fitted:
        return None
    train_r, _, shift, beta, bias, level, spread = max(fitted, key=lambda fit: fit[:3])
    return (
        train_r,
        shift,
        features @ beta + bias,
        (reference_view(values, shift, TICKS) - level) / spread,
    )


def score_later(features, own, other):
    masks = [
        np.isfinite(own[2]) & np.isfinite(own[3]),
        np.isfinite(other[2]) & np.isfinite(other[3]),
    ]
    scores = []
    for window in LATE:
        start, stop = max(
            spans((masks[0] & masks[1])[window]),
            key=lambda span: span[1] - span[0],
            default=(0, 0),
        )
        if stop - start < 60 * HZ:
            continue
        inside = slice(window.start + start, window.start + stop)
        methods = []
        for train_r, _, estimate, belt in (own, other):
            reference = belt[inside]
            output = estimate[inside]
            x = features[inside]
            metrics = vernier_scores(reference, output[:, None])[0]
            quiet_height, motion, error = quiet_levels(reference, output[:, None])
            away_from_center = np.abs(quiet_height) >= 0.25
            methods.append(
                {
                    "early_r": train_r,
                    "refit_r": hindsight_r(x[:, 0], x[:, 1:], reference)
                    if reference.std() > 1e-10
                    else None,
                    "quiet_windows": int(away_from_center.sum()),
                    "quiet_passes": int(
                        (
                            away_from_center
                            & (motion[:, 0] <= 0.10)
                            & (error[:, 0] <= 0.10)
                        ).sum()
                    ),
                    **{name: float(metrics[OUTCOMES.index(name)]) for name in RESULTS},
                }
            )
        scores.append((int(stop - start), methods))
    return scores


def recording_paths(root):
    with (root / "breathing_data/condition_map.tsv").open(
        encoding="utf-8", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    pairs = defaultdict(list)
    for row in rows:
        belt = root / "breathing_data" / row["subject"] / row["breathing_file"]
        if belt.is_file() and belt.stat().st_size:
            pairs[row["subject"], row["condition"]].append(
                (belt, row["matched_mocap"], row["gap_s"])
            )
    sessions = {}
    for key, choices in pairs.items():
        if len(choices) != 1 or not choices[0][2]:
            continue
        belt, filename, gap = choices[0]
        acceleration = root / "accelerometer_data" / (Path(filename).stem + "_acc.tsv")
        for header_root in ("mocap_headers", "mocap_data"):
            header = root / header_root / filename
            if header.is_file() and acceleration.is_file():
                with header.open(encoding="latin-1") as stream:
                    offset = belt_start_delta(belt.name, stream.read(1024))
                if abs(abs(offset) - float(gap)) > 1:
                    raise ValueError(
                        f"Nominal offset disagrees with the source condition map for {key}"
                    )
                sessions[key] = acceleration, belt, round(offset * HZ)
                break
    return sessions


def summarize(results):
    summary = {}
    for index, name in enumerate(("same_session", "opposite_session")):
        subjects = [
            [window[1][index] for window in windows] for windows in results.values()
        ]
        summary[name] = {
            "median_by_wearer": {
                metric: median_or_none(
                    median_or_none(row[metric] for row in subject)
                    for subject in subjects
                )
                for metric in ("early_r", "refit_r", *RESULTS)
            },
            "windows_at_r_090": sum(
                row["r"] >= 0.90 for subject in subjects for row in subject
            ),
            "quiet_windows": sum(
                row["quiet_windows"] for subject in subjects for row in subject
            ),
            "quiet_passes": sum(
                row["quiet_passes"] for subject in subjects for row in subject
            ),
        }
    return summary


def report(root):
    sessions = recording_paths(root)
    results = defaultdict(list)
    fit_sessions = []
    boundary = 0
    for (subject, condition), (acceleration, own_belt, own_shift) in sorted(
        sessions.items()
    ):
        opposite = "speakers" if condition == "headphones" else "headphones"
        if (subject, opposite) not in sessions:
            continue
        _, other_belt, other_shift = sessions[subject, opposite]
        table = pd.read_csv(acceleration, sep="\t", usecols=["Time", *SHOULDERS])
        time = table["Time"].to_numpy()
        if not (
            len(time) > 1 and np.isfinite(time).all() and np.all(np.diff(time) > 0)
        ):
            raise ValueError("Invalid shoulder accelerometer clock")
        features = latest_means(time, table[SHOULDERS].to_numpy(), TICKS)
        fits = [
            fit_alignment(features, np.loadtxt(path), shift)
            for path, shift in (
                (own_belt, own_shift),
                (other_belt, other_shift),
            )
        ]
        if any(fit is None for fit in fits):
            continue
        windows = score_later(features, *fits)
        if windows:
            fit_sessions.append((subject, condition))
            results[subject].extend(windows)
            boundary += abs(fits[0][1] - own_shift) == ADJUSTMENTS[-1]
    if not results:
        raise ValueError("No matching sessions with both an early fit and later scores")
    return {
        "wearers_with_scores": len(results),
        "sessions_with_scores": len(fit_sessions),
        "sessions_with_unambiguous_metadata": len(sessions),
        "same_session_fits_at_shift_boundary": int(boundary),
        "late_windows": sum(map(len, results.values())),
        "late_ticks": sum(
            window[0] for windows in results.values() for window in windows
        ),
        "windows_with_higher_same_session_r": sum(
            own["r"] > other["r"]
            for windows in results.values()
            for _, (own, other) in windows
        ),
        **summarize(results),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.root), indent=2, allow_nan=False))
