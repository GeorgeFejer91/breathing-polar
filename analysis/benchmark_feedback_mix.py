# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Fit a convex combination of the 16 released Polar readouts on the other wearer only."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_motion_agreement import METRICS, paced_scores
from benchmark_paired_deviations import released_estimates
from benchmark_polar_correlation import ROOT, balanced, load_trials
from benchmark_quiet_levels import PRIMARY as QUIET_LIMIT
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

PARENT = "normal midpoint"
MIX = "other wearer mix"
SINGLE = "other wearer single"
EARLY_MIX = "chronological prefix mix"
EARLY_SINGLE = "chronological prefix single"
METHODS = (PARENT, MIX, SINGLE, EARLY_MIX, EARLY_SINGLE)


def donor_weights(trials, estimates, donor, *, chronological=False):
    """Minimize the mean trial NMSE, giving each available donor condition equal weight."""
    stop = min(t.number for t in trials if t.pilot == donor and t.repeat >= 5)
    groups, numbers = {}, []
    for t in trials:
        if t.pilot != donor or t.repeat > 4 or (chronological and t.number >= stop):
            continue
        x = estimates[donor, t.number][t.score_span]
        belt = t.references[t.score_span, 1]
        if not np.isfinite(x).all() or not np.isfinite(belt).all():
            continue
        variance = np.var(belt)
        if variance <= 0:
            raise ValueError(
                "A constant donor reference has undefined normalized error"
            )
        # No intercept or recentering. For simplex weights w, (X - y) @ w = X @ w - y.
        residual = x - belt[:, None]
        gram = (residual.T @ residual) / (len(belt) * variance)
        groups.setdefault(t.condition, []).append(gram)
        numbers.append(t.number)
    if not groups:
        raise ValueError("No complete donor trials after all constituent setups")
    gram = np.mean([np.mean(trials, axis=0) for trials in groups.values()], axis=0)
    n = len(gram)
    solution = minimize(
        lambda w: w @ gram @ w,
        np.full(n, 1 / n),
        jac=lambda w: 2 * gram @ w,
        bounds=[(0, 1)] * n,
        constraints=[
            dict(type="eq", fun=lambda w: w.sum() - 1, jac=lambda w: np.ones_like(w))
        ],
        method="SLSQP",
        options={"ftol": 1e-14, "maxiter": 3000},
    )
    if not solution.success:
        raise ValueError(f"Simplex fit failed: {solution.message}")
    weights = np.where(solution.x < 1e-9, 0, solution.x)
    weights /= weights.sum()
    # On a simplex the gradient of every supported coordinate is minimal at the optimum.
    gradient = 2 * gram @ weights
    if np.max(gradient[weights > 1e-8]) - gradient.min() > 3e-5:
        raise ValueError("Weights did not minimize the donor loss on the simplex")
    single = np.eye(n)[np.argmin(np.diag(gram))]
    info = {
        "donor": donor,
        "donor_first_reserved_trial": stop,
        "donor_trial_numbers": sorted(numbers),
        "donor_conditions": {k: len(v) for k, v in groups.items()},
        "donor_nmse_mix": float(weights @ gram @ weights),
        "donor_nmse_single": float(single @ gram @ single),
    }
    return weights, single, info


def combine(bank, weights):
    """Require coverage of each contributing readout; never renormalize across a gap."""
    active = weights > 0
    return bank[:, active] @ weights[active]


def quiet_results(replay, columns, models):
    payload = json.loads((replay / "pilot-quiet-windows.json").read_bytes())
    if payload["columns"][: len(columns)] != columns:
        raise ValueError("Quiet and paced readouts are ordered differently")
    rows = {m: [] for m in METHODS}
    for window in payload["windows"]:
        bank = np.asarray(window["polar"][: len(columns)], dtype=float).T
        belt = np.asarray(window["vernier"], dtype=float)
        for m, w in models[window["pilot"]].items():
            values = combine(bank, w)
            if np.isfinite(values).all() and np.isfinite(belt).all():
                width = np.ptp(np.quantile(values, [0.05, 0.95]))
                rows[m].append((width <= QUIET_LIMIT, np.mean(abs(values - belt))))
    return {
        m: {
            "windows": len(payload["windows"]),
            "covered": len(v),
            "also_quiet": sum(int(quiet) for quiet, _ in v),
            "median_window_mae": float(np.median([error for _, error in v]))
            if v
            else None,
        }
        for m, v in rows.items()
    }


def report(replay):
    trials = load_trials(replay, include_setup=True)
    release = json.loads((replay / "pilot-winners-control.json").read_bytes())
    # Reproduce the original 16-readout fit as new feedback modes enter the replay.
    columns = release["columns"][
        : release["columns"].index("control_stage_normal_center") + 1
    ]
    if (
        len(columns) != 16
        or len(set(columns)) != 16
        or not all(c.startswith("control_") for c in columns)
    ):
        raise ValueError("Expected the 16 distinct Polar control readouts")
    published, names = released_estimates(replay, trials, control_projection=release)
    if names[: len(columns)] != columns:
        raise ValueError("Polar column order differs from the release")
    estimates = {k: v[:, : len(columns)] for k, v in published.items()}
    models, training = {}, {}
    normal = np.eye(len(columns))[columns.index("control_stage_normal_center")]
    for receiver, donor in ((1, 2), (2, 1)):
        models[receiver] = {PARENT: normal}
        training[receiver] = {}
        for strict, mixed, single in (
            (False, MIX, SINGLE),
            (True, EARLY_MIX, EARLY_SINGLE),
        ):
            w, one, info = donor_weights(trials, estimates, donor, chronological=strict)
            models[receiver].update({mixed: w, single: one})
            training[receiver][mixed] = {
                **info,
                "weights": {
                    c: float(v) for c, v in zip(columns, w, strict=True) if v > 0
                },
                "best_single": columns[np.argmax(one)],
            }
    test = [t for t in trials if t.repeat in (5, 6)]
    attempts = {}
    mae = []
    for t in test:
        key = t.pilot, t.number
        combined = {m: combine(estimates[key], models[t.pilot][m]) for m in METHODS}
        attempts[key] = combined
        matrix = np.column_stack([combined[m][t.score_span] for m in METHODS])
        mae.append(np.abs(matrix - t.references[t.score_span, 1, None]).mean(axis=0))
    scores = paced_scores(test, attempts, METHODS, metrics=METRICS)
    for label, group in scores.items():
        indices = [
            i
            for i, t in enumerate(test)
            if label == "balanced" or str(t.pilot) == label
        ]
        for m, value in zip(
            METHODS, balanced(np.array(mae), test, indices), strict=True
        ):
            group["methods"][m]["level_mae"] = float(value)
    return {
        "protocol": "Six-decimal released Polar trials on original 10 Hz ticks. Nonnegative weights sum to one; each donor trial loss is raw squared level error divided by its belt variance. No receiver belt enters training or inference. Only complete donor trials after every method's setup enter either donor split. Quiet scores use the four-decimal plotted quiet traces.",
        "receiver_training": training,
        "reserved_paced": scores,
        "low_quiet": quiet_results(replay, columns, models),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    with threadpool_limits(1):
        print(json.dumps(report(cli.parse_args().replay), indent=2, allow_nan=False))
