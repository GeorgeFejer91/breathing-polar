# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "matplotlib==3.10.8", "numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5",
#     "scikit-learn==1.8.0", "scipy==1.17.1", "threadpoolctl==3.6.0",
# ]
# ///
"""Measure transfer and the best attainable correlation of fixed Polar waveform mixtures."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import METRICS, read_pilots
from benchmark_feedback_mix import combine, donor_weights
from benchmark_paired_deviations import released_estimates
from benchmark_pilot_turn_alignment import align_turns, eligible_cycles
from benchmark_polar_correlation import balanced, load_trials
from benchmark_polar_inverse_path import METHODS as INVERSE_METHODS
from benchmark_polar_inverse_path import build_levels
from benchmark_quiet_levels import PRIMARY
from benchmark_volitional_feedback import OUTCOMES, vernier_scores
from polar_pose_step import POSE_MIDPOINT_COLUMN
from reconstruct_pilot_feedback import ROOT
from scipy.optimize import linprog, nnls
from score_wearer_control import PACE_TURN_TOLERANCE_S
from threadpoolctl import threadpool_limits

LATEST = (
    "offset · 0.24 span direction width · one pass ×1",
    "offset · 0.24 span direction width · joint with rest anchor ×1",
)
R_INDEX = OUTCOMES.index("r")
BASE = "control_pose_step_half"
LEVEL_FIT = "other wearer level fit"
SHAPE_FIT = "other wearer shape fit"
SIGNED_PENALTIES = (0.001, 0.01)
RELATIVE_CUTOFFS = (1e-10, 1e-5, 1e-4, 1e-3)


def correlation_weights(centered, reference):
    """Normalize the projection onto the nonnegative cone to unit-sum weights."""
    weights, _ = nnls(centered, reference, maxiter=50 * centered.shape[1])
    if weights.sum() > 0:
        return weights / weights.sum()
    norms = np.linalg.norm(centered, axis=0)
    signed = np.divide(
        reference @ centered, norms, out=np.full(len(norms), -np.inf), where=norms > 0
    )
    if not np.isfinite(signed).any():
        raise ValueError("Every readout is constant on the comparison window")
    return np.eye(len(norms))[np.argmax(signed)]


def closest_height_weights(bank, reference, *, full_range=False):
    """Minimize raw MAE for one convex blend, with no offset or rescaling."""
    ticks, count = bank.shape
    error = np.eye(ticks)
    loss = np.r_[np.zeros(count), np.ones(ticks) / ticks]
    constraints = np.block([[bank, -error], [-bank, -error]])
    limits = np.r_[reference, -reference]
    sums = np.r_[np.ones(count), np.zeros(ticks)][None, :]
    bounds = [(0, None)] * (count + ticks)
    if full_range:
        # Add an unrestricted center and bound every output sample around it.
        constraints = np.block(
            [
                [constraints, np.zeros((2 * ticks, 1))],
                [bank, np.zeros_like(error), -np.ones((ticks, 1))],
                [-bank, np.zeros_like(error), np.ones((ticks, 1))],
            ]
        )
        limits = np.r_[limits, np.full(2 * ticks, PRIMARY / 2)]
        loss = np.r_[loss, 0]
        sums = np.column_stack((sums, [0.0]))
        bounds.append((None, None))
    fit = linprog(
        loss,
        A_ub=constraints,
        b_ub=limits,
        A_eq=sums,
        b_eq=[1.0],
        bounds=bounds,
        method="highs",
    )
    if full_range and fit.status == 2:
        return None
    if not fit.success:
        raise ValueError(f"Quiet height optimization failed: {fit.message}")
    return fit.x[:count]


def load_bank(data, replay, trials, *, full_native=False, observe_setup=None):
    release = json.loads((replay / "pilot-winners-control.json").read_bytes())
    # Keep the original measured-height bank when reproducing the mix studies.
    # A translated copy of an existing trace changes its attainable height envelope.
    columns = [name for name in release["columns"] if name != POSE_MIDPOINT_COLUMN]
    estimates, methods = released_estimates(replay, trials, control_projection=release)
    if methods[: len(columns)] != columns:
        raise ValueError("The published fixed-scale readouts are out of order")
    indices = [INVERSE_METHODS.index(name) for name in LATEST]
    added = {}
    native_trials = {}
    pilot_order = iter((1, 2))

    def build(streams, timeline, parent, tracker, settings):
        pilot = next(pilot_order)
        if observe_setup is not None:
            observe_setup(pilot, streams, timeline, parent, tracker, settings)
        tracks = build_levels(streams, timeline, parent, tracker, settings, [])[
            :, [0, *indices]
        ]
        if full_native:
            native_trials.update(
                ((pilot, number), tracks[ix, 1:])
                for number, ix in timeline.trial_indices(
                    t for t in trials if t.pilot == pilot and t.repeat >= 2
                ).items()
            )
        return tracks

    def observe(trial, _ticks, _vernier, traces):
        key = trial.pilot, trial.number
        published = estimates[key][trial.score_span, columns.index(BASE)]
        np.testing.assert_allclose(traces[:, 0], published, atol=5e-7, rtol=0)
        if full_native:
            added[key] = native_trials[key]
            np.testing.assert_array_equal(added[key][trial.score_span], traces[:, 1:])
        else:
            padded = np.full((len(trial.elapsed_ms), len(LATEST)), np.nan)
            padded[trial.score_span] = traces[:, 1:]
            added[key] = padded

    native = read_pilots(
        data,
        replay,
        build,
        chronological=True,
        observe_trial=observe,
        fixed_columns=range(3),
    )
    banks = {
        key: np.column_stack(
            (
                array[:, : len(columns)],
                added.get(key, np.full((len(array), len(LATEST)), np.nan)),
            )
        )
        for key, array in estimates.items()
    }
    return columns, banks, native


def centered_donor_data(trials, estimates, donor, first_reserved):
    groups = {}
    for t in trials:
        if t.pilot != donor or t.number >= first_reserved or t.repeat >= 5:
            continue
        x = estimates[donor, t.number][t.score_span]
        y = t.references[t.score_span, 1]
        if not len(y) or not np.isfinite(x).all() or not np.isfinite(y).all():
            continue
        centered = y - y.mean()
        norm = np.linalg.norm(centered)
        if norm <= 0:
            raise ValueError("Constant reference in the donor fit")
        groups.setdefault(t.condition, []).append((x - x.mean(axis=0), centered, norm))
    rows = [
        (x, y, np.sqrt(len(group)) * norm)
        for group in groups.values()
        for x, y, norm in group
    ]
    return np.vstack([x / norm for x, _, norm in rows]), np.concatenate(
        [y / norm for _, y, norm in rows]
    )


def bounded_signed_weights(centered, reference, base, penalty):
    """Keep unit common gain and allow at most 0.25 total negative weight."""
    fixed = centered @ base
    extras = base == 0
    differences = centered[:, extras] - fixed[:, None]
    ridge = np.sqrt(penalty) * np.linalg.norm(reference) * np.eye(extras.sum())
    fit = np.linalg.lstsq(
        np.vstack((differences, ridge)),
        np.r_[reference - fixed, np.zeros(extras.sum())],
        rcond=None,
    )[0]
    weights = (1 - fit.sum()) * base
    weights[extras] = fit
    negative = -np.minimum(weights, 0).sum()
    ratio = min(1, 0.25 / negative) if negative > 0 else 1
    return base + ratio * (weights - base)


def mix(bank, weights):
    # Signed diagnostics also require every active signal to be present.
    active = weights != 0
    return bank[:, active] @ weights[active]


def quiet_banks(replay, columns, native):
    asset = json.loads((replay / "pilot-quiet-windows.json").read_bytes())
    if asset["columns"][: len(columns)] != columns:
        raise ValueError("Published quiet-bank column order changed")
    rests = [{r["name"]: r for r in rest} for _, rest in native]
    for window in asset["windows"]:
        if window["after"] == 9:
            continue
        pilot = window["pilot"]
        rest = rests[pilot - 1][str(window["after"])]
        values = np.asarray(window["polar"][: len(columns)], dtype=float).T
        y = np.asarray(window["vernier"], dtype=float)
        t = window["start_s"] + np.array(window["t"])
        begin = int(np.argmin(abs(rest["time"] - t[0])))
        take = slice(begin, begin + len(y))
        np.testing.assert_allclose(rest["time"][take], t, atol=5.1e-5, rtol=0)
        np.testing.assert_allclose(rest["belt"][take], y, atol=5.1e-5, rtol=0)
        np.testing.assert_allclose(
            rest["wave"][take, 0], values[:, columns.index(BASE)], atol=5.1e-5, rtol=0
        )
        yield pilot, np.column_stack((values, rest["wave"][take, 1:])), y


def waveform_scores(reserved, estimates, models):
    results, cycles, sensitivity = [], [], []
    signed_ceiling = {limit: [] for limit in RELATIVE_CUTOFFS}
    reference_cycles = 0
    for t in reserved:
        bank = estimates[t.pilot, t.number][t.score_span]
        reference = t.references[t.score_span, 1]
        if not np.isfinite(bank).all():
            raise ValueError("Expected common reserved waveform coverage")
        x, y = bank - bank.mean(axis=0), reference - reference.mean()
        possible = correlation_weights(x, y)
        stitched = np.column_stack(
            [mix(bank, w) for w in (*models[t.pilot].values(), possible)]
        )
        results.append(vernier_scores(reference, stitched))
        time = t.elapsed_ms[t.score_span] / 1000
        ref_cycles = eligible_cycles(time, reference)
        reference_cycles += len(ref_cycles)
        pairs = []
        for output in stitched.T:
            output_cycles = eligible_cycles(time, output)
            _, matched, _ = align_turns(
                time, output, ref_cycles, output_cycles, PACE_TURN_TOLERANCE_S
            )
            pairs.append((len(output_cycles), len(matched)))
        cycles.append(pairs)
        for cutoff in RELATIVE_CUTOFFS:
            signed = np.linalg.lstsq(x, y, rcond=cutoff)[0]
            signed_ceiling[cutoff].append(
                float(np.linalg.norm(x @ signed) / np.linalg.norm(y))
            )
            if cutoff == RELATIVE_CUTOFFS[0]:
                sensitivity.append(float(np.linalg.norm(signed, ord=1)))
    scores = np.asarray(results)
    aggregate = balanced(scores, reserved, range(len(reserved)))
    labels = (
        *models[reserved[0].pilot],
        "best positive mixture per trial in hindsight",
    )
    counts = np.asarray(cycles).sum(axis=0)
    largest = signed_ceiling[RELATIVE_CUTOFFS[0]]
    return {
        name: {
            **{metric: float(row[OUTCOMES.index(metric)]) for metric in METRICS},
            "trials_at_r_0_90": int((scores[:, index, R_INDEX] >= 0.9).sum()),
            "complete_polar_cycles": int(counts[index, 0]),
            "matched_cycles_within_one_second": int(counts[index, 1]),
            "complete_vernier_cycles": reference_cycles,
        }
        for index, (name, row) in enumerate(zip(labels, aggregate, strict=True))
    }, {
        "balanced_r": float(
            balanced(np.asarray(largest), reserved, range(len(reserved)))
        ),
        "trials_at_r_0_90": int((np.asarray(largest) >= 0.9).sum()),
        "median_sum_absolute_weights": float(np.median(sensitivity)),
        "balanced_r_by_relative_singular_value_cutoff": {
            str(cutoff): float(
                balanced(np.asarray(values), reserved, range(len(reserved)))
            )
            for cutoff, values in signed_ceiling.items()
        },
    }


def quiet_scores(windows, models):
    rows = {name: [] for name in models[1]}
    fixed_height, adaptive_height, strict_height = [], [], []
    for pilot, bank, ref in windows:
        if not np.isfinite(bank).all():
            raise ValueError("Expected paired quiet-window coverage")
        for name, weights in models[pilot].items():
            trace = mix(bank, weights)
            width = float(np.ptp(np.quantile(trace, (0.05, 0.95))))
            rows[name].append((float(np.mean(abs(trace - ref))), width))
        fit = closest_height_weights(bank, ref)
        fixed_height.append(float(np.mean(abs(combine(bank, fit) - ref))))
        adaptive_height.append(
            float(np.mean(abs(ref - np.clip(ref, bank.min(axis=1), bank.max(axis=1)))))
        )
        strict = closest_height_weights(bank, ref, full_range=True)
        strict_height.append(
            float(np.mean(abs(combine(bank, strict) - ref)))
            if strict is not None
            else None
        )
    return {
        "windows": len(windows),
        "tracking": {
            name: {
                "median_height_mae": float(np.median(rows, axis=0)[0]),
                "median_movement": float(np.median(rows, axis=0)[1]),
                "joint_pass": sum(a <= PRIMARY and b <= PRIMARY for a, b in rows),
            }
            for name, rows in rows.items()
        },
        "best_fixed_height_only": fixed_height,
        "best_tickwise_height_only": adaptive_height,
        "best_fixed_height_with_full_range_limit": strict_height,
    }


def simulation():
    """A fixed donor mix transfers cancellation only if its errors remain complementary."""
    time = np.arange(600) / 10
    reference = np.interp(
        time,
        [0, 4, 8, 8.5, 12.5, 16.5, 20.5, 21, 25, 30],
        [0, 1.4, 1.4, 1.34, 1.34, -0.5, -0.5, -0.44, -0.44, 0.5],
    )
    phase = np.interp(time, [30, 39, 45, 50, 54, 57, 59, 61], np.arange(8))
    reference += 0.25 * (1 - np.cos(2 * np.pi * phase))
    motion = 0.12 * np.sin(2.2 * time)
    donor = np.column_stack((reference + motion, reference - 3 * motion))[:300]
    weights = correlation_weights(
        donor - donor.mean(axis=0), reference[:300] - reference[:300].mean()
    )
    return {
        "weights": weights.tolist(),
        **{
            name: {
                "hold_mae": float(np.mean(abs(estimate[75:80] - reference[75:80]))),
                "varying_pace_r": float(
                    np.corrcoef(estimate[300:], reference[300:])[0, 1]
                ),
            }
            for name, estimate in (
                (
                    "opposing error",
                    combine(
                        np.column_stack((reference + motion, reference - 3 * motion)),
                        weights,
                    ),
                ),
                (
                    "shared error",
                    combine(
                        np.column_stack((reference + motion, reference + motion)),
                        weights,
                    ),
                ),
            )
        },
    }


def report(data, replay):
    trials = load_trials(replay, include_setup=True)
    columns, banks, native = load_bank(data, replay, trials)
    bank_size = len(columns) + len(LATEST)
    base = np.eye(bank_size)[columns.index(BASE)]
    models, training = {}, {}
    for receiver, donor in ((1, 2), (2, 1)):
        level, _, evidence = donor_weights(trials, banks, donor, chronological=True)
        x, y = centered_donor_data(
            trials, banks, donor, evidence["donor_first_reserved_trial"]
        )
        models[receiver] = {
            BASE: base,
            LEVEL_FIT: level,
            SHAPE_FIT: correlation_weights(x, y),
            **{
                f"other wearer bounded signed fit · {penalty:g}": bounded_signed_weights(
                    x, y, base, penalty
                )
                for penalty in SIGNED_PENALTIES
            },
        }
        training[receiver] = {
            "earlier_donor_trials": len(evidence["donor_trial_numbers"]),
            "weights": {
                name: {
                    label: float(w)
                    for label, w in zip((*columns, *LATEST), weights, strict=True)
                    if w != 0
                }
                for name, weights in models[receiver].items()
            },
        }
    reserved = [t for t in trials if t.repeat in (5, 6)]
    scored, signed = waveform_scores(reserved, banks, models)
    quiet = quiet_scores(list(quiet_banks(replay, columns, native)), models)
    return {
        "published_readouts": len(columns),
        "additional_research_readouts": LATEST,
        "reserved_trials": len(reserved),
        "training": training,
        "paced": scored,
        "best_signed_linear_r_per_trial_in_hindsight": signed,
        "low_quiet": quiet,
        "simulation": simulation(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
