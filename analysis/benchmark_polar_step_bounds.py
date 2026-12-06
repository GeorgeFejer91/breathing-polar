# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "clarabel==0.11.1", "matplotlib==3.10.8", "numpy==2.4.2", "pandas==3.0.1",
#     "pyxdf==1.17.5", "scikit-learn==1.8.0", "scipy==1.17.1", "threadpoolctl==3.6.0",
# ]
# ///
"""Measure retrospective waveform and level limits under observed Polar changes."""

import argparse
import json
from pathlib import Path

import clarabel
import numpy as np
from benchmark_joint_correction import GAIN_BOUNDS, steps, turn_limits
from benchmark_polar_change_mix import score_trial, summarize_rows
from benchmark_polar_correlation import balanced, load_trials
from benchmark_polar_envelope_selector import impose_change_limits, scenario
from benchmark_polar_waveform_mix import BASE, load_bank, quiet_banks
from benchmark_quiet_levels import PRIMARY
from benchmark_quiet_packet_band import quantile_width
from benchmark_rotor_axis_setup import ADJUSTED_HOLDS_S, FULL_HOLDS_S
from benchmark_volitional_feedback import belt_extrema
from reconstruct_pilot_feedback import ROOT
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from score_wearer_control import waveform
from threadpoolctl import threadpool_limits

SOLVER_TOL = 1e-9
CHECK_TOL = 1e-6
EXPANSIONS = (1.0, 1.5, 2.0)


def observed_constraints(bank, *, expansion=1):
    """Constrain levels and adjacent changes, expanding step width around its median."""
    n = len(bank)
    if expansion < 1 or n < 2 or not np.isfinite(bank).all():
        raise ValueError(
            "Expected finite shared readouts and step expansion at least one"
        )
    eye = sparse.eye(n, format="csr")
    diff = steps(n)
    change = diff @ bank
    median = np.median(change, axis=1)
    lo = median + expansion * (change.min(axis=1) - median)
    hi = median + expansion * (change.max(axis=1) - median)
    return (
        sparse.vstack([eye, -eye, diff, -diff], format="csr"),
        np.r_[bank.max(axis=1), -bank.min(axis=1), hi, -lo],
    )


def project(reference, matrix, upper, extra=0):
    """Project onto a sparse polytope or cone and retain the dual objective."""
    n = len(reference)
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = SOLVER_TOL
    fit = clarabel.DefaultSolver(
        sparse.diags(np.r_[np.ones(n), np.zeros(extra)], format="csc"),
        np.r_[-reference, np.zeros(extra)],
        matrix.tocsc(),
        upper,
        [clarabel.NonnegativeConeT(len(upper))],
        settings,
    ).solve()
    coordinates = np.asarray(fit.x)
    if (
        fit.status != clarabel.SolverStatus.Solved
        or np.max(matrix @ coordinates - upper) > CHECK_TOL
        or abs(fit.obj_val - fit.obj_val_dual) > CHECK_TOL
    ):
        raise ValueError(
            f"Unverified projection: {fit.status}, gap {fit.obj_val - fit.obj_val_dual}"
        )
    return coordinates, fit.obj_val_dual


def closest_height(reference, matrix, upper):
    return project(reference, matrix, upper)[0]


def best_correlation(reference, matrix, upper):
    """Project centered Vernier onto all positive affine images of feasible traces."""
    centered = reference - reference.mean()
    variance = centered @ centered
    if variance <= 1e-12:
        raise ValueError("Expected a changing reference for signed correlation")
    n = len(reference)
    # z = a x + b. Convert M x <= u into M z - a u - b (M 1) <= 0.
    cone = sparse.bmat(
        [
            [matrix, -upper[:, None], -(matrix @ np.ones(n))[:, None]],
            [sparse.csr_matrix((1, n)), [[-1]], [[0]]],
        ],
        format="csr",
    )
    solved, dual = project(centered, cone, np.zeros(cone.shape[0]), extra=2)
    z, a, b = solved[:n], *solved[n:]
    bound = min(1.0, np.sqrt(max(0.0, -2 * dual / variance)))
    if bound <= 1e-4 and np.linalg.norm(z) < CHECK_TOL:
        # A linear support check can certify a zero or negative covariance
        # even when the projection's objective gap is merely near zero.
        check = linprog(
            -centered, A_ub=matrix, b_ub=upper, bounds=(None, None), method="highs"
        )
        if check.success and -check.fun <= SOLVER_TOL:
            return None, 0.0
    if a <= 0:
        raise ValueError("A positive-correlation witness requires positive scale")
    trace = (z - b) / a
    observed = np.corrcoef(trace, reference)[0, 1]
    if (
        np.max(matrix @ trace - upper) > CHECK_TOL
        or not np.isfinite(observed)
        or abs(observed - bound) > CHECK_TOL
    ):
        raise ValueError(f"Unverified correlation bound: {observed:g} versus {bound:g}")
    return trace, float(bound)


def turn_compatible(reference, matrix, upper, turns, limits):
    """Require absolute peak and trough agreement plus signed rise and fall gain."""
    combined = sparse.vstack([matrix, turns], format="csr")
    right = np.r_[upper, limits]
    fit = linprog(
        np.zeros(len(reference)),
        A_ub=combined,
        b_ub=right,
        bounds=(None, None),
        method="highs",
    )
    if fit.status == 2:
        return None
    if not fit.success:
        raise ValueError(f"Unverified turn feasibility: {fit.message}")
    return best_correlation(reference, combined, right)[1]


def height_margin_needed(matrix, upper, turns, limits):
    """Find the smallest extra height range without widening any step."""
    n = matrix.shape[1]
    margin = -np.r_[np.ones(2 * n), np.zeros(matrix.shape[0] - 2 * n)]
    inequalities = sparse.bmat([[matrix, margin[:, None]], [turns, None]], format="csr")
    right = np.r_[upper, limits]
    fit = linprog(
        np.r_[np.zeros(n), 1.0],
        A_ub=inequalities,
        b_ub=right,
        bounds=[(None, None)] * n + [(0, None)],
        method="highs",
    )
    if fit.status == 2:
        return None
    if not fit.success or np.max(inequalities @ fit.x - right) > CHECK_TOL:
        raise ValueError(f"Unverified height margin: {fit.message}")
    return float(fit.x[-1])


def minimum_quiet_mae(reference, matrix, upper, *, full_width):
    """Find the smallest MAE with an optional all-sample width limit."""
    n = len(reference)
    eye = sparse.eye(n, format="csr")
    if full_width:
        matrix = sparse.bmat(
            [[matrix, None], [eye, -np.ones((n, 1))], [-eye, np.ones((n, 1))]],
            format="csr",
        )
        upper = np.r_[upper, np.full(n, PRIMARY), np.zeros(n)]
    x = sparse.hstack([eye, sparse.csr_matrix((n, int(full_width)))])
    constraints = sparse.bmat([[matrix, None], [x, -eye], [-x, -eye]], format="csr")
    fit = linprog(
        np.r_[np.zeros(x.shape[1]), np.ones(n) / n],
        A_ub=constraints,
        b_ub=np.r_[upper, reference, -reference],
        bounds=[(None, None)] * x.shape[1] + [(0, None)] * n,
        method="highs",
    )
    if fit.status == 2 and full_width:
        return None
    if (
        not fit.success
        or np.max(constraints @ fit.x - np.r_[upper, reference, -reference]) > CHECK_TOL
    ):
        raise ValueError(f"Unverified quiet fit: {fit.message}")
    return float(np.mean(abs(fit.x[:n] - reference)))


def percentile_quiet_feasible(bank, reference, matrix, upper):
    """Resolve ambiguous quiet windows using the actual linear-interpolation percentiles."""
    n = len(reference)
    eye = sparse.eye(n, format="csr")
    one = np.ones(n)
    positions = (n - 1) * np.array([0.05, 0.95])
    floor = positions.astype(int)
    fraction = positions - floor
    ceiling = np.ceil(positions).astype(int)
    exceptions = [floor[0], ceiling[0], n - 1 - floor[1], n - 1 - ceiling[1]]
    weights = np.array([fraction[0] - 1, -fraction[0], 1 - fraction[1], fraction[1]])
    lo, hi = bank.min(), bank.max()
    # Use lower bounds for the two low order statistics and upper bounds
    # for the two high ones. One binary per sample allows an exception.
    direction = np.array([-1.0, -1.0, 1.0, 1.0])
    sample_gate = sparse.vstack([sign * eye for sign in direction])
    anchor_gate = sparse.kron(-sparse.diags(direction), one[:, None])
    flag_gate = (lo - hi) * sparse.eye(4 * n)
    exception_count = sparse.kron(sparse.eye(4), one)
    inequalities = sparse.bmat(
        [
            [matrix, None, None, sparse.csr_matrix((matrix.shape[0], 4 * n))],
            [eye, None, -eye, None],
            [-eye, None, -eye, None],
            [None, None, one[None, :], None],
            [None, weights[None, :], None, None],
            [sample_gate, anchor_gate, None, flag_gate],
            [None, None, None, exception_count],
        ],
        format="csc",
    )
    target = np.r_[
        upper, reference, -reference, n * PRIMARY, PRIMARY, np.zeros(4 * n), exceptions
    ]
    allowed = Bounds(
        np.r_[bank.min(axis=1), np.full(4, lo), np.zeros(5 * n)],
        np.r_[bank.max(axis=1), np.full(4, hi), np.full(n, np.inf), np.ones(4 * n)],
    )
    fit = milp(
        np.zeros(6 * n + 4),
        integrality=np.r_[np.zeros(2 * n + 4), np.ones(4 * n)],
        bounds=allowed,
        constraints=LinearConstraint(inequalities, -np.inf, target),
        options={"time_limit": 30},
    )
    if fit.status == 2:
        return False
    if (
        not fit.success
        or np.max(matrix @ fit.x[:n] - upper) > CHECK_TOL
        or np.mean(abs(fit.x[:n] - reference)) > PRIMARY + CHECK_TOL
        or quantile_width(fit.x[:n]) > PRIMARY + CHECK_TOL
    ):
        raise ValueError(f"Unverified percentile quiet fit: {fit.message}")
    return True


def quiet_bounds(bank, reference):
    matrix, upper = observed_constraints(bank)
    lower = minimum_quiet_mae(reference, matrix, upper, full_width=False)
    upper_mae = minimum_quiet_mae(reference, matrix, upper, full_width=True)
    # Full range <= threshold suffices for percentile width <= threshold.
    # Even unlimited width cannot pass when its minimum MAE is too large.
    possible = lower <= PRIMARY + SOLVER_TOL
    sufficient = upper_mae is not None and upper_mae <= PRIMARY + SOLVER_TOL
    return {
        "min_mae_without_width_limit": lower,
        "min_mae_with_full_width_limit": upper_mae,
        "possibly_close_and_steady": possible,
        "verified_close_and_steady": sufficient,
        "passes_percentile_check": sufficient
        or (possible and percentile_quiet_feasible(bank, reference, matrix, upper)),
    }


def simulation():
    cases = {}
    for shared in (0, 1):
        periods = [9.5, 7.3, 5, 3.1, 4, 2.4, 1.8, 2.1]
        time, bank, ref = scenario(periods, 2.8, shared)
        matrix, upper = observed_constraints(bank)
        nearest = closest_height(ref, matrix, upper)
        _, r_limit = best_correlation(ref, matrix, upper)
        quiet = []
        for start, end in (*FULL_HOLDS_S, *ADJUSTED_HOLDS_S):
            use = (time >= start) & (time < end)
            quiet.append(quiet_bounds(bank[use], ref[use]))
        cases["shared disturbance" if shared else "readout-specific disturbance"] = {
            "shape_r_upper": r_limit,
            "closest_height": waveform(ref, nearest),
            "complete_held_levels": quiet,
        }
    return cases


def report(data, replay):
    trials = load_trials(replay, include_setup=True)
    columns, banks, native = load_bank(data, replay, trials)
    reserved = [t for t in trials if t.repeat in (5, 6)]
    if len(reserved) != 24:
        raise ValueError("Expected all 24 reserved comparisons")
    scores, bounds, pointwise_turns = [], [], []
    out_of_range, margins = [], []
    for t in reserved:
        take = t.score_span
        bank = banks[t.pilot, t.number][take]
        reference = t.references[take, 1]
        matrix, upper = observed_constraints(bank)
        nearest = closest_height(reference, matrix, upper)
        optimized, shape_ceiling = best_correlation(reference, matrix, upper)
        pointwise = np.clip(reference, bank.min(axis=1), bank.max(axis=1))
        greedy = impose_change_limits(bank, reference)
        outputs = np.column_stack(
            (bank[:, columns.index(BASE)], pointwise, greedy, nearest, optimized)
        )
        scores.append(score_trial(t, reference, outputs))
        level_rows = slice(2 * len(reference))
        extrema = belt_extrema(reference, np.ptp(np.percentile(reference, (5, 95))))
        turns, limits = turn_limits(np.zeros(len(reference)), reference, extrema)
        out_of_range.append(
            [abs(pointwise[index] - reference[index]) > PRIMARY for index in extrema]
        )
        margins.append(height_margin_needed(matrix, upper, turns, limits))
        pointwise_turns.append(
            turn_compatible(
                reference, matrix[level_rows], upper[level_rows], turns, limits
            )
        )
        trial_bounds = [
            (shape_ceiling, turn_compatible(reference, matrix, upper, turns, limits))
        ]
        for expansion in EXPANSIONS[1:]:
            allowed = observed_constraints(bank, expansion=expansion)
            _, r_ceiling = best_correlation(reference, *allowed)
            trial_bounds.append(
                (r_ceiling, turn_compatible(reference, *allowed, turns, limits))
            )
        bounds.append(trial_bounds)
    names = (
        BASE,
        "closest pointwise height",
        "step-limited closest to current Vernier",
        "closest height with step limits",
        "best shape with step limits",
    )
    quiet = [
        quiet_bounds(bank, y) for _, bank, y in quiet_banks(replay, columns, native)
    ]
    peak, trough = [
        np.concatenate([trial[i] for trial in out_of_range]) for i in (0, 1)
    ]
    return {
        "reserved_trials": len(reserved),
        "paced": summarize_rows(scores, reserved, names, balanced_trials=True),
        "turn_tolerances": {
            "peak_trough_spans": PRIMARY,
            "rise_fall_gain": GAIN_BOUNDS,
        },
        "pointwise_compatible_with_turn_tolerances_and_r_090": sum(
            r is not None and r >= 0.90 for r in pointwise_turns
        ),
        "turn_height_limits": {
            "peak_outside_tolerance": int(peak.sum()),
            "peaks": len(peak),
            "trough_outside_tolerance": int(trough.sum()),
            "troughs": len(trough),
            "trials": [
                {
                    "pilot": trial.pilot,
                    "trial": trial.number,
                    "extra_height_margin_spans": margin,
                    "r_ceiling_with_turn_tolerances": bounds[i][0][1],
                }
                for i, (trial, margin) in enumerate(zip(reserved, margins, strict=True))
            ],
        },
        "bounds": {
            expansion: {
                "balanced_shape_r_upper": float(
                    balanced(
                        np.array([row[col][0] for row in bounds]),
                        reserved,
                        range(len(reserved)),
                    )
                ),
                "trials_compatible_with_turn_tolerances": sum(
                    row[col][1] is not None for row in bounds
                ),
                "trials_compatible_with_turn_tolerances_and_r_090": sum(
                    row[col][1] is not None and row[col][1] >= 0.90 for row in bounds
                ),
            }
            for col, expansion in enumerate(EXPANSIONS)
        },
        "low_quiet": {
            "windows": len(quiet),
            "verified_close_and_steady": sum(
                w["verified_close_and_steady"] for w in quiet
            ),
            "possibly_close_and_steady": sum(
                w["possibly_close_and_steady"] for w in quiet
            ),
            "passes_percentile_check": sum(w["passes_percentile_check"] for w in quiet),
            "minimum_mae_by_window": [w["min_mae_without_width_limit"] for w in quiet],
        },
        "simulation": simulation(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
