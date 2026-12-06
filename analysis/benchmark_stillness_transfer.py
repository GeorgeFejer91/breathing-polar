# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pandas==3.0.1", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Test frozen chest-tilt directions on the Stillness 2025 chest vest recordings."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from benchmark_blind_axes import sobi_axis, spectral_setup_axes
from benchmark_chest_array import fixed_scale
from benchmark_feedback_agreement import score_block
from benchmark_uncued_breaths import amplitude_scores, turns
from polar_repeat_setup import HZ, unit
from scipy.linalg import null_space
from threadpoolctl import threadpool_limits

ROOT = "Stillness2025"
ACCELERATION = ("Vert Accelerometer", "Lat Accelerometer", "Long Accelerometer")
QUALITY = ("BELT OFF", "LEAD OFF", "HRC(%)")
METHODS = ("shared vest axis", "setup band PCA", "setup SOBI", "setup band-to-sway")
GROUPS = ("setup standstill remainder", "later standstill", "walking transitions")
DEVELOPMENT = tuple(f"P{i:02}" for i in range(1, 5))
RESERVED = tuple(f"P{i:02}" for i in range(5, 17))
SOURCE_HZ = 256
AVERAGE_MS = 120
TICK_MS = 1000 // HZ
TRIM_S = 15
SETUP_S = 60
SCORE_S = 60


def utc_ms(values):
    return (
        pd.to_datetime(values, format="ISO8601", utc=True)
        .to_numpy(dtype="datetime64[ms]")
        .view(np.int64)
    )


def read_channels(archive, wearer, stream, columns):
    with archive.open(f"{ROOT}/physiology_data/{wearer}/{stream}.csv") as file:
        rows = pd.read_csv(file, usecols=("DateTime", *columns), skipinitialspace=True)
    stamps = utc_ms(rows["DateTime"])
    data = rows.loc[:, list(columns)].to_numpy()
    if not np.all(np.diff(stamps) > 0):
        order = np.argsort(stamps, kind="stable")
        stamps, data = stamps[order], data[order]
        keep = np.r_[True, np.diff(stamps) > 0]
        stamps, data = stamps[keep], data[keep]
    return stamps, data


def trailing_acceleration(stamps, xyz, ticks):
    """Keep 120 ms of past acceleration and mark incomplete windows missing."""
    lo = np.searchsorted(stamps, ticks - AVERAGE_MS, side="right")
    hi = np.searchsorted(stamps, ticks, side="right")
    n = hi - lo
    valid = (n >= AVERAGE_MS * SOURCE_HZ // 1000 - 1) & (
        ticks - stamps[np.maximum(hi - 1, 0)] <= 8
    )
    sums = np.vstack((np.zeros((1, 3)), np.cumsum(xyz, dtype=float, axis=0)))
    return np.divide(
        sums[hi] - sums[lo],
        n[:, None],
        out=np.full((len(ticks), 3), np.nan),
        where=valid[:, None],
    )


def align_reference(stamps, levels, ticks):
    """Score only between valid thoracic belt samples near each comparison tick."""
    value = np.interp(ticks, stamps, levels, left=np.nan, right=np.nan)
    right = np.minimum(np.searchsorted(stamps, ticks), len(stamps) - 1)
    left = np.where(ticks == stamps[right], right, np.maximum(0, right - 1))
    rails = (levels <= 0) | (levels >= 1023)
    total = np.r_[0, np.cumsum(rails)]
    start = np.searchsorted(stamps, ticks - TICK_MS, side="right")
    no_rail = total[right + 1] == total[np.minimum(start, left)]
    value[~no_rail | (stamps[right] - stamps[left] > 80)] = np.nan
    return value


def frozen_levels(acceleration, setup, shared_axis):
    """Find a direction in the completed setup, then preserve its static gain."""
    orientation = unit(acceleration)
    setup_rows = orientation[setup]
    if len(setup_rows) != SETUP_S * HZ or not np.isfinite(setup_rows).all():
        raise ValueError("Incomplete accelerometer setup")
    center = unit(setup_rows.mean(axis=0))
    basis = null_space(center[None, :])
    tangent = (setup_rows - center) @ basis
    pca, contrast = spectral_setup_axes(tangent)
    sobi, _ = sobi_axis(tangent)
    axes = unit((basis @ np.column_stack((pca, sobi, contrast))).T)
    axes *= np.where(axes @ shared_axis < 0, -1.0, 1.0)[:, None]
    levels, _ = fixed_scale(orientation @ np.vstack((shared_axis, axes)).T, setup)
    levels[: np.flatnonzero(setup)[-1] + 1] = np.nan
    return levels


def segment_grid(archive):
    with archive.open(f"{ROOT}/metadata/standstill_segments.tsv") as file:
        sections = pd.read_csv(file, sep="\t", comment="#")
    # The source notes that T11 onward does not support a clean walking/stillness split.
    sections = sections[sections["index"] <= 10]
    starts = utc_ms(sections["start_utc"])
    ends = utc_ms(sections["end_utc"])
    tick = np.arange(starts[0], ends[-1], TICK_MS)
    setup = None
    blocks = {group: [] for group in GROUPS}
    for label, start, end in zip(sections["label"], starts, ends, strict=True):
        if label == "T1":
            continue
        begin = start + 1000 * TRIM_S
        if label == "SS1":
            setup = (tick >= begin) & (tick < begin + SETUP_S * 1000)
            begin += SETUP_S * 1000
            group = GROUPS[0]
        else:
            group = GROUPS[1] if label.startswith("SS") else GROUPS[2]
        blocks[group].append(np.searchsorted(tick, (begin, end - 1000 * TRIM_S)))
    if setup is None or any(
        len(blocks[g]) != count for g, count in zip(GROUPS, (1, 9, 9))
    ):
        raise ValueError("Unexpected published segment layout")
    return tick, setup, blocks


def wearer_data(archive, wearer, ticks):
    stamps, xyz = read_channels(archive, wearer, "accelerometer", ACCELERATION)
    acc = trailing_acceleration(stamps, xyz, ticks)
    stamps, levels = read_channels(archive, wearer, "respiration", ("Breathing",))
    reference = align_reference(stamps, levels[:, 0], ticks)
    stamps, quality = read_channels(archive, wearer, "summary", QUALITY)
    latest = np.maximum(0, np.searchsorted(stamps, ticks, side="right") - 1)
    usable = (
        (ticks >= stamps[latest])
        & (ticks - stamps[latest] <= 16000)
        & (quality[latest, 0] == 0)
        & (quality[latest, 1] == 0)
        & (quality[latest, 2] >= 50)
    )
    return acc, np.where(usable, reference, np.nan)


def setup_axis(records, setup):
    """Learn a common mounting axis and sign on development wearers only."""
    identifications = []
    for wearer in DEVELOPMENT:
        acc, belt = records[wearer]
        use = setup & np.isfinite(belt) & np.isfinite(acc).all(axis=1)
        identifications.append(np.corrcoef(belt[use], unit(acc[use]).T)[0, 1:])
    pooled = np.median(identifications, axis=0)
    index = np.argmax(abs(pooled))
    return np.copysign(1.0, pooled[index]) * np.eye(3)[index], pooled


def score_window(belt, waves):
    reference = np.column_stack((belt, belt, waves))
    scores = score_block(reference, 0)
    _, _, cycles = turns(belt, (slice(0, len(belt)),), 0.10, 0.15, 1.5)
    first, peak, end = cycles.T
    rows = []
    for i, estimate in enumerate(waves.T):
        rise = amplitude_scores(
            belt[peak] - belt[first],
            estimate[peak] - estimate[first],
            end[:-1] == first[1:],
        )
        fall = amplitude_scores(
            belt[peak] - belt[end],
            estimate[peak] - estimate[end],
            end[:-1] == first[1:],
        )
        rows.append(
            {
                "r": float(scores[3][i + 1]),
                "r_if_each_window_could_flip": float(abs(scores[3][i + 1])),
                "phase_locking": float(scores[4][i + 1]),
                "rise_gain": rise["median_signed_gain"],
                "fall_gain": fall["median_signed_gain"],
                "breath_depth_rank_r": rise["spearman"],
                "peak_mae": float(np.mean(abs(estimate[peak] - belt[peak])))
                if len(cycles)
                else None,
                "trough_mae": float(np.mean(abs(estimate[first] - belt[first])))
                if len(cycles)
                else None,
            }
        )
    return rows


def quiet_levels(belt, waves):
    ticks = 4 * HZ
    n = len(belt) // ticks
    y = belt[: n * ticks].reshape(n, ticks)
    count = waves.shape[1]
    x = waves[: n * ticks].reshape(n, ticks, count)
    complete = np.isfinite(y).all(axis=1) & np.isfinite(x).all(axis=(1, 2))
    y, x = y[complete], x[complete]
    quiet = (
        np.ptp(np.quantile(y, [0.05, 0.95], axis=1), axis=0) <= 0.10
        if len(y)
        else np.zeros(0, dtype=bool)
    )
    levels = np.median(y[quiet], axis=1)
    motion = (
        np.ptp(np.quantile(x[quiet], [0.05, 0.95], axis=1), axis=0)
        if quiet.any()
        else np.empty((0, count))
    )
    error = np.mean(abs(x[quiet] - y[quiet, :, None]), axis=1)
    return levels, motion, error


def median_or_none(values):
    valid = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.median(valid)) if valid else None


def score_group(belt, waves, intervals, methods=METHODS):
    windows = []
    quiet = []
    total = 0
    for lo, hi in intervals:
        quiet.append(quiet_levels(belt[lo:hi], waves[lo:hi]))
        for start in range(lo, hi - SCORE_S * HZ + 1, SCORE_S * HZ):
            total += 1
            take = slice(start, start + SCORE_S * HZ)
            if np.isfinite(belt[take]).all() and np.isfinite(waves[take]).all():
                windows.append(score_window(belt[take], waves[take]))
    levels, motion, error = (
        np.concatenate(parts) for parts in zip(*quiet, strict=True)
    )
    results = {}
    for i, method in enumerate(methods):
        scores = [row[i] for row in windows]
        results[method] = {
            "waveform": {k: median_or_none(d[k] for d in scores) for k in scores[0]}
            if scores
            else {},
            "windows_at_r_0_90": int(sum(d["r"] >= 0.9 for d in scores)),
            "windows_at_abs_r_0_90": int(
                sum(d["r_if_each_window_could_flip"] >= 0.9 for d in scores)
            ),
            "quiet_windows": {},
        }
        for name, mask in (
            ("all", np.ones(len(levels), dtype=bool)),
            ("low", levels <= -0.25),
            ("high", levels >= 0.25),
        ):
            results[method]["quiet_windows"][name] = {
                "count": int(mask.sum()),
                "steady": int((motion[mask, i] <= 0.10).sum()),
                "steady_at_height": int(
                    ((motion[mask, i] <= 0.10) & (error[mask, i] <= 0.10)).sum()
                ),
                "median_mae": median_or_none(error[mask, i]),
            }
    return {
        "scored_windows": len(windows),
        "available_windows": total,
        "methods": results,
    }


def summarize(wearers, methods=METHODS):
    output = {}
    for group in GROUPS:
        blocks = [scores[group] for scores in wearers]
        summary = {
            key: sum(b[key] for b in blocks)
            for key in ("scored_windows", "available_windows")
        }
        summary["methods"] = {}
        for name in methods:
            rows = [b["methods"][name] for b in blocks]
            keys = {key for row in rows for key in row["waveform"]}
            summary["methods"][name] = {
                "waveform": {
                    key: median_or_none(row["waveform"].get(key) for row in rows)
                    for key in sorted(keys)
                },
                "windows_at_r_0_90": sum(row["windows_at_r_0_90"] for row in rows),
                "windows_at_abs_r_0_90": sum(
                    row["windows_at_abs_r_0_90"] for row in rows
                ),
                "quiet_windows": {
                    level: {
                        key: sum(row["quiet_windows"][level][key] for row in rows)
                        for key in ("count", "steady", "steady_at_height")
                    }
                    | {
                        "median_mae": median_or_none(
                            row["quiet_windows"][level]["median_mae"] for row in rows
                        )
                    }
                    for level in ("all", "low", "high")
                },
            }
        output[group] = summary
    return output


def report(path):
    with ZipFile(path) as archive:
        ticks, setup, blocks = segment_grid(archive)
        development = {
            wearer: wearer_data(archive, wearer, ticks) for wearer in DEVELOPMENT
        }
        axis, correlations = setup_axis(development, setup)
        results, excluded = {}, {}
        for wearer in RESERVED:
            acc, belt = wearer_data(archive, wearer, ticks)
            scale_rows = setup & np.isfinite(belt)
            if scale_rows.sum() < SETUP_S * HZ * 0.8:
                excluded[wearer] = "under 80% valid belt setup for scoring"
                continue
            if not np.isfinite(acc[setup]).all():
                excluded[wearer] = "incomplete accelerometer setup"
                continue
            reference, _ = fixed_scale(belt, scale_rows)
            waves = frozen_levels(acc, setup, axis)
            results[wearer] = {
                key: score_group(reference, waves, intervals)
                for key, intervals in blocks.items()
            }
    return {
        "version": "10.5281/zenodo.21964815",
        "shared_axis": axis.tolist(),
        "development_axis_r": correlations.tolist(),
        "development_wearers": len(DEVELOPMENT),
        "reserved_wearers": len(RESERVED),
        "scored_wearers": len(results),
        "excluded": excluded,
        "held_out": summarize(list(results.values())),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.archive), indent=2, allow_nan=False))
