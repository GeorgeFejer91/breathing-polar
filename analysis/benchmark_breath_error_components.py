# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "matplotlib==3.10.8", "numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5",
#     "scikit-learn==1.8.0", "scipy==1.17.1", "threadpoolctl==3.6.0",
# ]
# ///
"""Diagnose breathing-waveform errors with Vernier-informed fits in hindsight."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import read_pilots
from benchmark_packet_coupling import levels
from benchmark_quiet_levels import PRIMARY
from polar_repeat_setup import HZ
from polar_vibration import REPLAY_RECIPE
from reconstruct_pilot_feedback import ROOT
from score_wearer_control import REFERENCE_GAP_S, cycle_intervals, waveform
from threadpoolctl import threadpool_limits

SHIFT_SECONDS = (0.5, 1.0)
FIT_NAMES = (
    "recorded",
    "center",
    "center_and_gain",
    "earlier_only_1_s",
    "shift_0.5_s",
    "shift_1_s",
)
ERROR_NAMES = ("center", "swing_size", "shape_and_timing")
MIN_PROMINENCE = 0.10


def positive_affine(x, y):
    centered_x = x - x.mean()
    centered_sum_squares = centered_x @ centered_x
    gain = (
        max(0.0, centered_x @ (y - y.mean()) / centered_sum_squares)
        if centered_sum_squares > 0
        else 0.0
    )
    return y.mean() + gain * centered_x


def error_terms(x, y):
    """Split squared error without changing the trace or the sampling clock."""
    center = (x.mean() - y.mean()) ** 2
    x_sd, y_sd = x.std(), y.std()
    swing = (x_sd - y_sd) ** 2
    covariance = np.mean((x - x.mean()) * (y - y.mean()))
    shape = max(0.0, 2 * (x_sd * y_sd - covariance))
    return np.array([center, swing, shape])


def readout(streams, timeline, parent, _tracker, settings):
    return levels(
        timeline, streams, parent, settings, tilt_training=True, recipe=REPLAY_RECIPE
    )


def allowed_shift(time, source, first, last, shift):
    left, right = first + shift, last + shift
    if left < 0 or right >= len(source):
        return False
    # Include the following trough when checking coverage, but score it once.
    return np.isfinite(source[left : right + 1]).all() and np.allclose(
        time[left : right + 1] - time[first : last + 1], shift / HZ, atol=1e-4
    )


def score_breaths(time, reference, source):
    cycles = cycle_intervals(time, reference, MIN_PROMINENCE, REFERENCE_GAP_S)
    max_shift = round(max(SHIFT_SECONDS) * HZ)
    candidates = sorted(range(-max_shift, max_shift + 1), key=abs)
    pieces, terms, weights, shifts = [], [], [], []
    for left, _, right in cycles:
        if not allowed_shift(time, source, left, right, 0):
            continue
        y, x = reference[left:right], source[left:right]
        fits = {
            k: positive_affine(source[left + k : right + k], y)
            for k in candidates
            if allowed_shift(time, source, left, right, k)
        }
        sq_error = {k: np.sum((fit - y) ** 2) for k, fit in fits.items()}
        best_shifts = [
            min((k for k in fits if abs(k) <= round(s * HZ)), key=sq_error.__getitem__)
            for s in SHIFT_SECONDS
        ]
        earlier_shift = min((k for k in fits if k <= 0), key=sq_error.__getitem__)
        pieces.append(
            np.column_stack(
                (
                    y,
                    x,
                    y.mean() + (x - x.mean()),
                    fits[0],
                    fits[earlier_shift],
                    *(fits[k] for k in best_shifts),
                )
            )
        )
        weights.append(len(y))
        terms.append(error_terms(x, y))
        shifts.append(best_shifts)
    full = waveform(reference, source)
    result = {
        "reference_cycles": len(cycles),
        "paired_cycles": len(pieces),
        "full": full,
        "scores": {},
        "error_terms": None,
        "shifts": shifts,
    }
    if pieces:
        ref, *traces = np.concatenate(pieces).T
        result["scores"] = {
            name: waveform(ref, trace)
            for name, trace in zip(FIT_NAMES, traces, strict=True)
        }
        result["error_terms"] = np.average(terms, axis=0, weights=weights)
    return result


def mean_by_pilot(groups, metric):
    per_pilot = []
    for blocks in groups:
        values = [value for row in blocks if (value := metric(row)) is not None]
        if values:
            per_pilot.append(np.mean(values, axis=0))
    return np.mean(per_pilot, axis=0) if per_pilot else None


def summarize(groups):
    rows = [row for blocks in groups for row in blocks]
    terms = mean_by_pilot(groups, lambda row: row["error_terms"])
    shifts = np.asarray([s for row in rows for s in row["shifts"]], dtype=int).reshape(
        -1, len(SHIFT_SECONDS)
    )
    return {
        "blocks": len(rows),
        "reference_cycles": sum(row["reference_cycles"] for row in rows),
        "paired_cycles": sum(row["paired_cycles"] for row in rows),
        "paired_samples_full": sum(row["full"]["matched_samples"] for row in rows),
        "paired_samples_in_cycles": sum(
            row["scores"].get("recorded", {}).get("matched_samples", 0) for row in rows
        ),
        "mean_full_r": mean_by_pilot(groups, lambda row: row["full"]["signed_r"]),
        "scores": {
            name: {
                metric: mean_by_pilot(
                    groups,
                    lambda row, name=name, metric=metric: (
                        row["scores"].get(name, {}).get(metric)
                    ),
                )
                for metric in ("signed_r", "level_rmse")
            }
            for name in FIT_NAMES
        },
        "squared_error_fraction": dict(
            zip(ERROR_NAMES, terms / terms.sum(), strict=True)
        )
        if terms is not None and terms.sum() > 0
        else None,
        "shift_counts": {
            label: {
                "earlier_polar_samples": int((values < 0).sum()),
                "same_clock": int((values == 0).sum()),
                "later_polar_samples": int((values > 0).sum()),
                "at_search_limit": int((abs(values) == round(s * HZ)).sum()),
            }
            for label, s, values in zip(
                FIT_NAMES[-2:], SHIFT_SECONDS, shifts.T, strict=True
            )
        },
    }


def quiet_bounds(rests):
    widths, errors, corrected = [], [], []
    for blocks in rests:
        for block in blocks:
            for samples, reference in zip(
                block["quiet_samples"], block["quiet_reference"], strict=True
            ):
                x = samples[:, 1]
                residual = x - reference
                widths.append(np.ptp(np.quantile(x, [0.05, 0.95])))
                errors.append(np.mean(abs(residual)))
                corrected.append(np.mean(abs(residual - np.median(residual))))
    steady = np.asarray(widths) <= PRIMARY
    return {
        "windows": len(widths),
        "median_mae": float(np.median(errors)) if errors else None,
        "median_mae_with_best_offset": float(np.median(corrected))
        if corrected
        else None,
        "height_pass": int((np.asarray(errors) <= PRIMARY).sum()),
        "height_pass_with_best_offset": int((np.asarray(corrected) <= PRIMARY).sum()),
        "motion_pass": int(steady.sum()),
        "joint_pass": int((steady & (np.asarray(errors) <= PRIMARY)).sum()),
        "joint_pass_with_best_offset": int(
            (steady & (np.asarray(corrected) <= PRIMARY)).sum()
        ),
    }


def report(data, replay):
    paced = [[], []]

    def observe(trial, _ticks, reference, bank):
        if trial.repeat >= 5:
            time = trial.elapsed_ms[trial.score_span] / 1000
            paced[trial.pilot - 1].append(score_breaths(time, reference, bank[:, 1]))

    pilots = read_pilots(
        data, replay, readout, chronological=True, observe_trial=observe
    )
    rests = [
        [block for block in blocks if block["name"] != "9"] for _, blocks in pilots
    ]
    uncued = [
        [score_breaths(b["time"], b["belt"], b["wave"][:, 1]) for b in blocks]
        for blocks in rests
    ]
    return {
        "paced": summarize(paced),
        "uncued": summarize(uncued),
        "quiet_window_bounds": quiet_bounds(rests),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
