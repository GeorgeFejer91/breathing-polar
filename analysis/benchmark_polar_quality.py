# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Evaluate Polar-only setup-range warnings against frozen matched-timing level errors."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_pilot_baselines import prepare_baselines
from benchmark_polar_correlation import load_trials
from benchmark_polar_only import packet_grid, unit
from benchmark_repeat_setup import repeat_setup_readouts
from benchmark_rest_breaks import rest_breaks
from polar_repeat_setup import MATCHED_TIMING
from reconstruct_pilot_feedback import (
    PACKET_SAMPLES,
    ROOT,
    parse_markers,
    read_recording,
)
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

QUANTILES = (0.90, 0.95, 0.99)
FEATURES = ("out_of_plane", "magnitude_deviation_g", "rms_change_g_per_s")
LARGE_ERROR = 0.5


def packet_quality(packet, xyz_g, raw_mg, rate, setup_start, setup_stop):
    """Fit on complete setup packets only; every feature uses one completed packet."""
    if rate <= 0 or raw_mg.shape != (len(packet) * PACKET_SAMPLES, 3):
        raise ValueError("Expected complete native H10 packets at a positive rate")
    setup = (packet - (PACKET_SAMPLES - 1) / rate >= setup_start) & (
        packet < setup_stop
    )
    if setup.sum() < 3 or (np.diff(packet) <= 0).any():
        raise ValueError("Insufficient complete setup packets or unordered timestamps")
    orient = unit(xyz_g)
    _, singular, axes = np.linalg.svd(orient[setup], full_matrices=False)
    if singular[1] < 1e-10:
        raise ValueError("No measurable change of orientation during Polar setup")
    # The least-occupied direction is normal to the great-circle breathing plane.
    perpendicular = np.abs(orient @ axes[-1])
    native = raw_mg.reshape(-1, PACKET_SAMPLES, 3) / 1000
    norm = np.median(np.linalg.norm(native, axis=2), axis=1)
    radial = np.abs(norm - np.median(norm[setup]))
    delta = np.diff(native, axis=1)
    jerk = rate * np.sqrt(np.mean(np.sum(delta**2, axis=2), axis=1))
    features = np.column_stack((perpendicular, radial, jerk))
    floors = np.array([0.001, 0.001, rate * 0.001])
    limits = {
        q: np.maximum(np.quantile(features[setup], q, axis=0), floors)
        for q in QUANTILES
    }
    return features, limits, int(setup.sum())


def error_group(errors):
    n = len(errors)
    return {
        "ticks": n,
        "mae": float(np.mean(errors)) if n else None,
        "rmse": float(np.sqrt(np.mean(errors**2))) if n else None,
        "large_error_fraction": float(np.mean(errors >= LARGE_ERROR)) if n else None,
    }


def fraction(mask, eligible):
    return float(np.mean(mask[eligible])) if eligible.any() else None


def assess(error, relative):
    """Use absolute level error in original setup spans, without shifting or clipping."""
    known_error = np.isfinite(error)
    known_quality = np.isfinite(relative).all(axis=1)
    scored = known_error & known_quality
    index = np.max(relative, axis=1)
    flag = index > 1
    large = error >= LARGE_ERROR
    return {
        "ticks": len(error),
        "paired_ticks": int(known_error.sum()),
        "classifiable_paired_ticks": int(scored.sum()),
        "unclassified_paired_ticks": int((known_error & ~known_quality).sum()),
        "flag_fraction": fraction(flag, scored),
        "retained_fraction": fraction(~flag, scored),
        "large_error_recall": fraction(flag, scored & large),
        "small_error_flag_fraction": fraction(flag, scored & ~large),
        "all": error_group(error[known_error]),
        "flagged": error_group(error[scored & flag]),
        "unflagged": error_group(error[scored & ~flag]),
        "unclassified": error_group(error[known_error & ~known_quality]),
    }


def window_report(error, relative):
    report = assess(error, relative)
    finite = np.isfinite(error) & np.isfinite(relative).all(axis=1)
    score = np.max(relative[finite], axis=1)
    supported = len(score) >= 3 and np.ptp(score) > 0 and np.ptp(error[finite]) > 0
    report["score_vs_absolute_error_spearman"] = (
        float(spearmanr(score, error[finite]).statistic) if supported else None
    )
    return report


def pilot_report(streams, trials):
    timeline, belt = prepare_baselines(streams)
    markers, labels, _ = streams["markers"]
    _, start, stop, *_ = parse_markers(markers, labels)
    # Match the centered 30 s Polar range setup used by the frozen tracker.
    left = (start + stop - 30) / 2
    _, native, rate = streams["Accelerometer"]
    features, limits, n = packet_quality(
        timeline.packet, timeline.xyz, native, rate, left, left + 30
    )
    grid, fresh, _ = packet_grid(timeline.packet, features, timeline.clock)
    grid[~fresh] = np.nan
    waves, _ = repeat_setup_readouts(timeline, native, projection_matched=True)
    polar = waves[MATCHED_TIMING]
    track = timeline.trial_indices(trials)
    windows = {"rests": [], "reserved_trials": []}
    for after, a, b, _ in rest_breaks(
        markers, labels, timeline.windows, streams["stim"][0]
    ):
        ix = np.flatnonzero((timeline.clock >= a) & (timeline.clock < b))
        windows["rests"].append((f"after_{after}", ix, belt[ix]))
    for trial in trials:
        ix = track[trial.number][trial.score_span]
        windows["reserved_trials"].append(
            (f"trial_{trial.number}", ix, trial.references[trial.score_span, 1])
        )
    details = {}
    for family, items in windows.items():
        errors, motion, blocks = [], [], {}
        for label, ix, reference in items:
            err = np.abs(polar[ix] - reference)
            errors.append(err)
            motion.append(grid[ix])
            blocks[label] = window_report(err, grid[ix] / limits[0.95])
        error = np.concatenate(errors)
        values = np.vstack(motion)
        associations = [
            b["score_vs_absolute_error_spearman"]
            for b in blocks.values()
            if b["score_vs_absolute_error_spearman"] is not None
        ]
        summary = {str(q): assess(error, values / limit) for q, limit in limits.items()}
        feature_rows = {
            key: assess(error, values[:, j : j + 1] / limits[0.95][j])
            for j, key in enumerate(FEATURES)
        }
        details[family] = {
            "thresholds": summary,
            "primary_by_feature": feature_rows,
            "median_within_window_spearman": float(np.median(associations))
            if associations
            else None,
            "windows": blocks,
        }
    return {
        "setup_packets": n,
        "limits": {
            str(q): dict(zip(FEATURES, v.tolist(), strict=True))
            for q, v in limits.items()
        },
        **details,
    }


def equal_pilots(pilots):
    result = {}
    for family in ("rests", "reserved_trials"):
        rows = [p[family]["thresholds"]["0.95"] for p in pilots.values()]

        def average(values):
            return (
                float(np.mean(values)) if all(v is not None for v in values) else None
            )

        out = {
            k: average([r[k] for r in rows])
            for k in (
                "retained_fraction",
                "large_error_recall",
                "small_error_flag_fraction",
            )
        }
        for group in ("all", "flagged", "unflagged"):
            out[group] = {
                k: average([r[group][k] for r in rows])
                for k in ("mae", "rmse", "large_error_fraction")
            }
        result[family] = out
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    files = sorted(args.data.glob("*/metadata.json"))
    trials = [t for t in load_trials(args.replay) if t.repeat in (5, 6)]
    if len(files) != 2 or len(trials) != 24:
        raise ValueError("Expected two original pilots and 24 reserved trials")
    with threadpool_limits(1):
        pilots = {
            str(i): pilot_report(
                read_recording(f.parent), [t for t in trials if t.pilot == i]
            )
            for i, f in enumerate(files, 1)
        }
    print(
        json.dumps(
            {
                "primary_setup_quantile": 0.95,
                "large_absolute_error_spans": LARGE_ERROR,
                "equal_pilot_primary": equal_pilots(pilots),
                "pilots": pilots,
            },
            indent=2,
            allow_nan=False,
        )
    )
