# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare waveform, height and hold fidelity in the parallel breathing archive."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from benchmark_signed_plateaus import SETUP_SECONDS, fixed_scale
from benchmark_volitional_packet_trend import forecast
from numpy.lib.stride_tricks import sliding_window_view
from polar_signal_processing import HZ, ema
from score_wearer_control import cycle_score, waveform

DEVICES = ("inode_acc", "wit_motion_acc")
STOP_TASKS = ("inhale_stop", "exhale_stop")
TASKS = (
    "normal",
    "test",
    "inhale_pause",
    "exhale_pause",
    *STOP_TASKS,
    "second_subject",
    "third_subject",
)
HOLD_TICKS = 4 * HZ + 1
TOLERANCE = 0.10
SHIFT_TICKS = HZ // 2
FILTERS = (("latest", 0), ("EMA 0.20 s", 0.20), ("EMA 0.50 s", 0.50))


def load(archive, member):
    with archive.open(member) as stream:
        has_header = stream.peek(12).startswith(b"seconds,data")
        stamps, samples = np.loadtxt(
            stream, delimiter=",", skiprows=int(has_header), unpack=True
        )
    if (
        stamps[0] != 0
        or np.any(np.diff(stamps) <= 0)
        or not np.isfinite((stamps, samples)).all()
    ):
        raise ValueError(
            f"{member} needs finite readings on a strictly increasing elapsed clock"
        )
    return stamps, samples


def hold_starts(strain):
    """Choose chronologically, without overlap, from stable high and low strain windows."""
    windows = sliding_window_view(strain, HOLD_TICKS)
    width = np.ptp(np.quantile(windows, [0.05, 0.95], axis=-1), axis=0)
    level = np.median(windows, axis=-1)
    eligible = (width <= TOLERANCE) & ((level <= 0.35) | (level >= 0.65))
    next_start = 0
    for start in np.flatnonzero(eligible):
        if start >= next_start:
            yield (
                "high" if level[start] >= 0.65 else "low",
                slice(start, start + HOLD_TICKS),
            )
            next_start = start + HOLD_TICKS


def hold_accuracy(strain, output, windows):
    result = {}
    for level in ("high", "low"):
        scores = []
        for label, window in windows:
            if label == level:
                segment = output[window]
                width = np.ptp(np.quantile(segment, [0.05, 0.95]))
                error = np.mean(abs(segment - strain[window]))
                drift = np.mean(segment[-HZ:]) - np.mean(segment[:HZ])
                scores.append((width, error, drift))
        widths, errors, drifts = np.array(scores).reshape(-1, 3).T
        result[level] = {
            "windows": len(scores),
            "steady": int((widths <= TOLERANCE).sum()),
            "steady_and_close": int(
                ((widths <= TOLERANCE) & (errors <= TOLERANCE)).sum()
            ),
            "median_width": float(np.median(widths)) if scores else None,
            "median_mae": float(np.median(errors)) if scores else None,
            "median_absolute_drift": float(np.median(abs(drifts))) if scores else None,
        }
    return result


def timing_sensitivity(strain, output):
    """Offline upper envelope for small relative clock offsets on identical strain ticks."""
    shift = SHIFT_TICKS
    center = strain[shift:-shift]
    if len(center) < 3:
        return None, None
    valid = []
    for k in range(-shift, shift + 1):
        r = waveform(center, output[shift + k : len(output) - shift + k])["signed_r"]
        if r is not None:
            valid.append((r, k))
    return max(valid, key=lambda pair: (pair[0], -abs(pair[1])), default=(None, None))


def shape(time, strain, output):
    result = waveform(strain, output)
    phase = cycle_score(time, strain, output, TOLERANCE)
    r_shift, k = timing_sensitivity(strain, output)
    return {
        **result,
        "cycle_score": phase,
        "best_small_shift_r": r_shift,
        "shift_s": None if k is None else k / HZ,
    }


def score(inertial, gauge, *, mixed=False):
    at, av = inertial
    gt, gv = gauge
    grid = np.arange(np.floor(min(at[-1], gt[-1]) * HZ) + 1) / HZ
    latest = forecast(at, fixed_scale(at, av), None, grid, None)
    reference = forecast(gt, fixed_scale(gt, gv), None, grid, None)
    if not np.isfinite(np.column_stack((latest, reference))).all():
        raise ValueError(
            "Expected complete overlap on the archive's relative time grid"
        )
    after = grid >= SETUP_SECONDS
    ordinary = (grid >= SETUP_SECONDS) & (grid < 60)
    later = grid >= 60
    strain = reference[after]
    windows = tuple(hold_starts(strain))
    result = {}
    for name, seconds in FILTERS:
        estimate = ema(latest, seconds) if seconds else latest
        output = estimate[after]
        metrics = {
            "whole": shape(grid[after], strain, output),
            "holds": hold_accuracy(strain, output, windows),
        }
        if mixed:
            metrics["ordinary"] = shape(
                grid[ordinary], reference[ordinary], estimate[ordinary]
            )
            metrics["varied"] = shape(grid[later], reference[later], estimate[later])
        result[name] = metrics
    return result


def report(path):
    results = {}
    with ZipFile(path) as archive:
        members = set(archive.namelist())
        for sensor in DEVICES:
            files = {}
            for task in TASKS:
                acc = f"data/{sensor}/raw/acc_{task}.csv"
                gauge = f"data/tens/synchronous_with_{sensor}/raw/tens_{task}.csv"
                if task in ("second_subject", "third_subject") and acc not in members:
                    continue
                files[task] = score(
                    load(archive, acc), load(archive, gauge), mixed=task == "test"
                )
            results[sensor] = files
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    args = cli.parse_args()
    print(json.dumps(report(args.archive), indent=2, allow_nan=False))
