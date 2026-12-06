# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Bound the Polar correction needed for waveform agreement and level fidelity."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import read_pilots
from benchmark_breath_error_components import readout
from benchmark_packet_band import band_fit
from benchmark_quiet_levels import PRIMARY
from benchmark_quiet_packet_band import minimum_width_trace, quantile_width
from benchmark_volitional_feedback import (
    OUTCOMES,
    belt_extrema,
    belt_turn_indices,
    vernier_scores,
)
from polar_repeat_setup import HZ
from reconstruct_pilot_feedback import ROOT
from scipy import sparse
from scipy.optimize import brentq, linprog
from threadpoolctl import threadpool_limits

TARGET = 0.90
GAIN_BOUNDS = (0.8, 1.2)
EPS = 1e-8


def solve(cost, matrix, upper, bounds):
    fit = linprog(cost, A_ub=matrix, b_ub=upper, bounds=bounds, method="highs")
    if not fit.success or np.max(matrix @ fit.x - upper) > EPS:
        raise ValueError(f"Unverified correction fit: {fit.message}")
    return fit.x


def turn_limits(base, reference, turns):
    peak, trough = (np.asarray(turn, dtype=int) for turn in turns)
    peak_and_trough = np.r_[peak, trough]
    reference_range = np.ptp(np.percentile(reference, [5, 95]))
    rise = belt_turn_indices(reference, trough, peak, 0.10 * reference_range, 1)
    fall = belt_turn_indices(reference, peak, trough, 0.10 * reference_range, -1)
    first, last = (np.concatenate(pair) for pair in zip(rise, fall, strict=True))
    identity = sparse.eye(len(base), format="csr")
    matrix = sparse.vstack(
        [identity[peak_and_trough], identity[last] - identity[first]]
    )
    change = reference[last] - reference[first]
    swing = np.sort(np.outer(GAIN_BOUNDS, change), axis=0)
    center = reference[peak_and_trough]
    lower = np.r_[center - PRIMARY, swing[0]] - matrix @ base
    upper = np.r_[center + PRIMARY, swing[1]] - matrix @ base
    return sparse.vstack([matrix, -matrix]), np.r_[upper, -lower]


def steps(n):
    return sparse.diags([-1.0, 1.0], [0, 1], shape=(n - 1, n), format="csr")


def turn_fit(base, reference, turns, *, radius=None):
    """Minimize correction magnitude, or minimize its adjacent change at a fixed magnitude."""
    n = len(base)
    matrix, upper = turn_limits(base, reference, turns)
    limited = sparse.eye(n) if radius is None else steps(n)
    signed = sparse.vstack([limited, -limited])
    inequalities = sparse.vstack(
        [
            sparse.hstack([matrix, sparse.csr_matrix((matrix.shape[0], 1))]),
            sparse.hstack([signed, -np.ones((signed.shape[0], 1))]),
        ]
    )
    bound = (None, None) if radius is None else (-radius, radius)
    fit = solve(
        np.r_[np.zeros(n), 1.0],
        inequalities,
        np.r_[upper, np.zeros(signed.shape[0])],
        [bound] * n + [(0, None)],
    )
    return float(fit[-1]), base + fit[:n]


def turn_witness(base, reference, turns, radius, *, step=None):
    """Find one waveform close to Vernier within the correction and turn limits."""
    n = len(base)
    matrix, upper = turn_limits(base, reference, turns)
    if step is not None:
        change = steps(n)
        matrix = sparse.vstack([matrix, change, -change])
        upper = np.r_[upper, np.full(2 * (n - 1), step)]
    identity = sparse.eye(n)
    inequalities = sparse.bmat(
        [
            [matrix, sparse.csr_matrix((matrix.shape[0], n))],
            [identity, -identity],
            [-identity, -identity],
        ]
    )
    residual = reference - base
    fit = solve(
        np.r_[np.zeros(n), np.ones(n)],
        inequalities,
        np.r_[upper, residual, -residual],
        [(-radius, radius)] * n + [(0, None)] * n,
    )
    return base + fit[:n]


def first_pass(loss, upper):
    return 0.0 if loss(0.0) <= 0 else float(brentq(loss, 0.0, upper, xtol=1e-10))


def quiet_bounds(base, reference):
    """Lower bound and feasible upper bound for correcting a four-second quiet window."""
    n = len(base)
    error = abs(reference - base)
    height = first_pass(
        lambda d: np.mean(np.maximum(error - d, 0)) - PRIMARY, error.max()
    )
    motion = first_pass(
        lambda d: quantile_width(minimum_width_trace(base - d, base + d)[0]) - PRIMARY,
        np.ptp(base) / 2,
    )
    # Fit absolute heights in an interval of full width PRIMARY. This stronger
    # motion constraint gives a witness for the original percentile criterion.
    eye = sparse.eye(n)
    one = np.ones((n, 1))
    zero = sparse.csr_matrix((n, 1))
    matrix = sparse.bmat(
        [
            [eye, None, -one, zero],
            [-eye, None, -one, zero],
            [eye, -eye, zero, zero],
            [-eye, -eye, zero, zero],
            [eye, None, zero, -one],
            [-eye, None, zero, one],
            [sparse.csr_matrix((1, n)), one.T, None, None],
        ]
    )
    upper = np.r_[
        base,
        -base,
        reference,
        -reference,
        np.full(n, PRIMARY),
        np.zeros(n),
        n * PRIMARY,
    ]
    fit = solve(
        np.r_[np.zeros(2 * n), 1, 0],
        matrix,
        upper,
        [(None, None)] * n + [(0, None)] * (n + 1) + [(None, None)],
    )
    return max(height, motion), float(fit[-2])


def paired_mean(values, pilots):
    return np.mean(
        [np.mean(values[pilots == pilot], axis=0) for pilot in (1, 2)], axis=0
    )


def score(runs, traces, pilots):
    cols = (
        "r",
        "plv",
        "upper_mae_at_vernier_peak",
        "lower_mae_at_vernier_trough",
        "depth_ratio_at_vernier_turns",
        "return_ratio_at_vernier_turns",
    )
    rows = [
        vernier_scores(ref, wave[:, None])[0]
        for (_, _, ref, _), wave in zip(runs, traces, strict=True)
    ]
    values = paired_mean(np.array(rows), pilots)
    return {col: float(values[OUTCOMES.index(col)]) for col in cols}


def report(data, replay):
    runs = []

    def observe(trial, _ticks, reference, bank):
        if trial.repeat >= 5:
            span = np.ptp(np.percentile(reference, [5, 95]))
            runs.append(
                (trial.pilot, bank[:, 1], reference, belt_extrema(reference, span))
            )

    recordings = read_pilots(
        data, replay, readout, chronological=True, observe_trial=observe
    )
    pilots = np.array([p for p, *_ in runs])
    baseline = score(runs, [base for _, base, _, _ in runs], pilots)
    maximum_error = max(np.max(abs(base - ref)) for _, base, ref, _ in runs)

    def best_r_deficit(radius):
        # A nonpositive optimum cannot help the target. Replacing it by zero
        # preserves an optimistic upper bound on the balanced signed mean.
        values = np.array(
            [band_fit(base, ref, radius)[0] or 0.0 for _, base, ref, _ in runs]
        )
        return TARGET - paired_mean(values, pilots)

    corr_radius = first_pass(best_r_deficit, maximum_error)
    corr_witness = [band_fit(base, ref, corr_radius)[1] for _, base, ref, _ in runs]
    height_radii = np.array(
        [
            max(
                0.0,
                np.max(abs(base[np.r_[peak, trough]] - ref[np.r_[peak, trough]]))
                - PRIMARY,
            )
            for _, base, ref, (peak, trough) in runs
        ]
    )
    turn_radii = np.array(
        [turn_fit(base, ref, turns)[0] for _, base, ref, turns in runs]
    )
    lower = max(corr_radius, float(turn_radii.max()))
    radius = lower + EPS
    witness = [turn_witness(base, ref, turns, radius) for _, base, ref, turns in runs]
    fit_score = score(runs, witness, pilots)
    if fit_score["r"] < TARGET:
        witness = [ref for _, _, ref, _ in runs]
        radius = float(maximum_error) + EPS
        fit_score = score(runs, witness, pilots)

    required_steps = np.array(
        [turn_fit(base, ref, turns, radius=radius)[0] for _, base, ref, turns in runs]
    )
    step = float(required_steps.max()) + EPS
    rate_witness = [
        turn_witness(base, ref, turns, radius, step=step)
        for _, base, ref, turns in runs
    ]
    rate_score = score(runs, rate_witness, pilots)
    if rate_score["r"] < TARGET:
        step = float(
            max(
                np.max(abs(np.diff(y - base)))
                for (_, base, _, _), y in zip(runs, witness, strict=True)
            )
        )
        rate_score = fit_score

    quiet = [
        quiet_bounds(polar[:, 1], ref)
        for _, rests in recordings
        for rest in rests
        if rest["name"] != "9"
        for polar, ref in zip(
            rest["quiet_samples"], rest["quiet_reference"], strict=True
        )
    ]
    return {
        "reserved_trials": len(runs),
        "vernier_peaks": sum(len(turns[0]) for *_, turns in runs),
        "vernier_troughs": sum(len(turns[1]) for *_, turns in runs),
        "baseline": baseline,
        "correlation_only_radius_lower": corr_radius,
        "correlation_only_witness": score(runs, corr_witness, pilots),
        "height_only_radius_median": float(np.median(height_radii)),
        "turns_only_radius_median": float(np.median(turn_radii)),
        "turns_only_radius_max": float(turn_radii.max()),
        "trials_passing_turns_at_correlation_only_radius": int(
            np.sum(turn_radii <= corr_radius)
        ),
        "joint_radius_lower": lower,
        "joint_radius_upper": radius,
        "witness": fit_score,
        "joint_rate_at_upper_radius": {
            "lower_spans_per_second": float(required_steps.max() * HZ),
            "upper_spans_per_second": step * HZ,
            "trials_requiring_more_than_point_one_span_per_second": int(
                np.sum(required_steps * HZ > 0.10)
            ),
            "witness": rate_score,
        },
        "quiet_windows": len(quiet),
        "quiet_radius_median_lower_upper": np.median(quiet, axis=0).tolist(),
        "quiet_radius_max_lower_upper": np.max(quiet, axis=0).tolist(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
