# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Check fixed positive height remappings against the reserved Vernier trials."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import choose, read_pilots, summarize
from benchmark_breath_error_components import readout
from benchmark_joint_correction import steps, turn_limits
from benchmark_marked_rest_offset import interval
from benchmark_packet_coupling import levels, pace_in_pilot_rests
from benchmark_paired_deviations import evaluate
from benchmark_polar_pose_steps import HALF_STEP_METHOD, pilot_readout
from benchmark_polar_pose_steps import NAMES as POSE_METHODS
from benchmark_quiet_levels import PRIMARY
from benchmark_volitional_feedback import belt_extrema
from polar_repeat_setup import HZ
from polar_vibration import REPLAY_RECIPE
from reconstruct_pilot_feedback import ROOT
from scipy import sparse
from scipy.optimize import linprog
from sklearn.isotonic import IsotonicRegression
from threadpoolctl import threadpool_limits

NAMES = (
    "vibration-corrected tilt",
    "quarter quantile remap",
    "half quantile remap",
    "full quantile remap",
)
STRENGTHS = (0.25, 0.50, 1.0)
QUANTILES = (0.10, 0.30, 0.50, 0.70, 0.90)


def polar_setup_curve(setup, values, strength):
    """Spread the inner knots over the original setup range and retain linear tails."""
    knots = np.quantile(setup, QUANTILES)
    if np.any(np.diff(knots) <= 1e-10):
        return values.copy()
    offsets = np.linspace(knots[0], knots[-1], len(knots)) - knots
    return values + strength * np.interp(values, knots, offsets, left=0, right=0)


def monotone_fit(measured, reference, minimum_slope=0):
    # Subtract the required linear part before fitting any additional increasing response.
    linear = minimum_slope * measured
    return linear + IsotonicRegression(increasing=True).fit_transform(
        measured, reference - linear
    )


def positive_r_bound(reference, projection):
    """Upper bound from the centered projection onto the positive monotone cone."""
    return float(np.std(projection) / np.std(reference))


def curve_constraints(measured, minimum_slope):
    knots, take = np.unique(measured, return_inverse=True)
    sample_levels = sparse.eye(len(knots), format="csr")[take]
    return sample_levels, -steps(len(knots)), -minimum_slope * np.diff(knots)


def curve_feasible(matrix, upper, bounds):
    fit = linprog(np.zeros(matrix.shape[1]), A_ub=matrix, b_ub=upper, bounds=bounds)
    if fit.status == 2:
        return False
    if not fit.success or np.max(matrix @ fit.x - upper) > 1e-7:
        raise ValueError(f"Unverified monotone feasibility calculation: {fit.message}")
    return True


def turn_curve_feasible(measured, reference, turns, minimum_slope):
    """Test one increasing curve against every measured peak, trough and excursion."""
    project, slope, lower_step = curve_constraints(measured, minimum_slope)
    limits, upper = turn_limits(np.zeros_like(reference), reference, turns)
    return curve_feasible(
        sparse.vstack([limits @ project, slope]),
        np.r_[upper, lower_step],
        (None, None),
    )


def quiet_curve_feasible(measured, reference, minimum_slope):
    """Test exact robust width and mean absolute height on one quiet interval."""
    project, slope, lower_step = curve_constraints(measured, minimum_slope)
    rank = project[np.argsort(measured)]
    quantiles = []
    for q in (0.05, 0.95):
        position = q * (len(measured) - 1)
        lower = int(position)
        weight = position - lower
        quantiles.append((1 - weight) * rank[lower] + weight * rank[lower + 1])
    width = quantiles[1] - quantiles[0]
    n = len(reference)
    eye = sparse.eye(n)
    matrix = sparse.bmat(
        [
            [slope, None],
            [width, None],
            [project, -eye],
            [-project, -eye],
            [sparse.csr_matrix((1, project.shape[1])), np.ones((1, n))],
        ],
        format="csr",
    )
    return curve_feasible(
        matrix,
        np.r_[lower_step, PRIMARY, reference, -reference, n * PRIMARY],
        [(None, None)] * project.shape[1] + [(0, None)] * n,
    )


def fit_bounds(measured, reference):
    static = monotone_fit(measured, reference)
    points = 4
    change = np.r_[np.zeros(points), measured[points:] - measured[:-points]]
    branch = (change > 0.03).astype(int) - (change < -0.03).astype(int)
    branching = np.empty_like(static)
    for direction in np.unique(branch):
        keep = branch == direction
        branching[keep] = monotone_fit(measured[keep], reference[keep])
    order = np.argsort(measured)
    plateau = np.r_[0, 1 + np.flatnonzero(np.diff(static[order]) > 1e-10)]
    end = np.r_[plateau[1:] - 1, len(order) - 1]
    return {
        "baseline_r": float(np.corrcoef(measured, reference)[0, 1]),
        "static_r_bound": positive_r_bound(reference, static),
        "direction_branch_r_bound": positive_r_bound(reference, branching),
        "widest_flat_input_span": float(
            np.max(measured[order[end]] - measured[order[plateau]])
        ),
    }


def quiet_diagnostic(pilots, reservations):
    """Let one retrospective height map see both paced and quiet samples per wearer."""
    summary = {}
    for min_slope in (0, 0.25, 0.50):
        counts, widths, height_errors, paced_errors = [], [], [], []
        for wearer, (_, rests) in enumerate(pilots, 1):
            trials = reservations[wearer]
            paced_input, paced_reference = (
                np.concatenate(word) for word in zip(*trials, strict=True)
            )
            measured = np.concatenate(
                [r["quiet_samples"][:, :, 0] for r in rests if r["name"] != "9"]
            )
            reference = np.concatenate(
                [r["quiet_reference"] for r in rests if r["name"] != "9"]
            )
            both_input = np.r_[paced_input, measured.ravel()]
            both_reference = np.r_[paced_reference, reference.ravel()]
            fitted = monotone_fit(both_input, both_reference, minimum_slope=min_slope)
            paced_errors.extend(fitted[: len(paced_input)] - paced_reference)
            quiet = fitted[len(paced_input) :].reshape(measured.shape)
            width = np.ptp(np.quantile(quiet, (0.05, 0.95), axis=1), axis=0)
            height = np.mean(abs(quiet - reference), axis=1)
            widths.extend(width)
            height_errors.extend(height)
            counts.append(int(((width <= PRIMARY) & (height <= PRIMARY)).sum()))
        summary[str(min_slope)] = {
            "quiet_windows": len(widths),
            "quiet_joint_pass": sum(counts),
            "median_quiet_width": float(np.median(widths)),
            "median_quiet_mae": float(np.median(height_errors)),
            "paced_level_rmse": float(np.sqrt(np.mean(np.square(paced_errors)))),
        }
    return summary


def report(data, replay):
    matched_trials, estimates, bounds = [], {}, []
    reservations = {1: [], 2: []}

    def build(streams, timeline, parent, _tracker, settings):
        _, feedback = levels(
            timeline,
            streams,
            parent,
            settings,
            tilt_training=True,
            recipe=REPLAY_RECIPE,
        ).T
        start = timeline.windows[settings["gain_setup_trial"] - 1][-2]
        setup = feedback[interval(timeline.clock, start, start + 20)]
        if len(setup) != 20 * HZ or not np.isfinite(setup).all():
            raise ValueError("Expected the two completed Polar setup breaths")
        return np.column_stack(
            (
                feedback,
                *(
                    polar_setup_curve(setup, feedback, strength)
                    for strength in STRENGTHS
                ),
            )
        )

    def observe(trial, _indices, reference, wave):
        if trial.repeat >= 5:
            original = wave[:, 0]
            reservations[trial.pilot].append((original, reference))
            bounds.append({"pilot": trial.pilot, **fit_bounds(original, reference)})
            full = np.full((len(trial.elapsed_ms), len(NAMES)), np.nan)
            full[trial.score_span] = wave
            matched_trials.append(trial)
            estimates[trial.pilot, trial.number] = full

    pilots = read_pilots(data, replay, build, chronological=True, observe_trial=observe)
    reserved, rests = summarize(pilots, development=False, names=NAMES)
    repeat = evaluate(matched_trials, estimates, NAMES)["balanced"]
    widths = np.concatenate([r["motion"] for r in rests])
    errors = np.concatenate([r["errors"] for r in rests])
    for c, (name, scores) in enumerate(reserved.items()):
        scores["quiet_joint_pass"] = int(
            ((widths[:, c] <= PRIMARY) & (errors[:, c] <= PRIMARY)).sum()
        )
        scores["pace"] = pace_in_pilot_rests(rests, c)
        scores["repeat_difference_r"] = repeat["methods"][name]["delta_r"]
    by_wearer = {
        str(wearer): {
            m: float(np.mean([row[m] for row in bounds if row["pilot"] == wearer]))
            for m in ("static_r_bound", "direction_branch_r_bound")
        }
        for wearer in (1, 2)
    }
    ceilings = {
        key: {
            "mean": float(np.mean([x[key] for x in bounds])),
            "trials_at_090": sum(x[key] >= 0.90 for x in bounds),
        }
        for key in ("static_r_bound", "direction_branch_r_bound")
    }
    clean = np.repeat([-0.5, 1.5, 0.56, 0.62], 4 * HZ)
    demo = polar_setup_curve(np.linspace(0, 1, 201) ** 2, clean, 1).reshape(4, -1)
    return {
        "reserved_trials": len(bounds),
        "original_trials_at_090": sum(x["baseline_r"] >= 0.90 for x in bounds),
        "bounds": ceilings,
        "bounds_by_pilot": by_wearer,
        "median_widest_static_plateau": float(
            np.median([r["widest_flat_input_span"] for r in bounds])
        ),
        "polar_only": reserved,
        "retrospective_quiet_and_paced_fit": quiet_diagnostic(pilots, reservations),
        "simulation": {
            "steady_levels": demo[:, 0].tolist(),
            "largest_hold_width": float(np.ptp(demo, axis=1).max()),
        },
    }


def pose_curve_report(data, replay):
    """Compare frozen Polar-only remaps and optimistic local feasibility."""
    parent_names = (
        POSE_METHODS[0],
        HALF_STEP_METHOD,
        "path-consistent pose step 0.25 half",
    )
    columns = [POSE_METHODS.index(name) for name in parent_names]
    names = (
        *parent_names,
        *(f"endpoint half + {strength:g} remap" for strength in STRENGTHS),
    )
    minimums = (0, 0.25, 0.50)
    per_pilot = (
        {name: [] for name in parent_names},
        {name: [] for name in parent_names},
    )

    def build(streams, timeline, parent, tracker, settings):
        bank = pilot_readout(streams, timeline, parent, tracker, settings, [])[
            :, columns
        ]
        start = timeline.windows[settings["gain_setup_trial"] - 1][-2]
        emitted = readout(streams, timeline, parent, tracker, settings)[:, 1]
        setup = emitted[interval(timeline.clock, start, start + 20)]
        if len(setup) != 20 * HZ or not np.isfinite(setup).all():
            raise ValueError("Expected the two completed Polar setup breaths")
        level = settings["first_rest"]
        half = bank[:, 1]
        return np.column_stack(
            (
                bank,
                *(
                    polar_setup_curve(setup, half, strength)
                    - polar_setup_curve(setup, level, strength)
                    + level
                    for strength in STRENGTHS
                ),
            )
        )

    def observe(trial, _ticks, reference, wave):
        if trial.repeat < 5:
            return
        turns = belt_extrema(reference, np.ptp(np.percentile(reference, (5, 95))))
        for i, name in enumerate(parent_names):
            measured = wave[:, i]
            row = {
                **fit_bounds(measured, reference),
                "feasible_turns": [
                    turn_curve_feasible(measured, reference, turns, slope)
                    for slope in minimums
                ],
            }
            per_pilot[trial.pilot - 1][name].append(row)

    pilots = read_pilots(
        data,
        replay,
        build,
        chronological=True,
        observe_trial=observe,
        fixed_columns=range(len(names)),
    )
    development, _ = summarize(pilots, True, names=names)
    selected, _ = choose(development, names=names)
    scores, rests = summarize(pilots, False, names=names)
    quiet = [
        (bank, ref)
        for block in rests
        for bank, ref in zip(
            block["quiet_samples"], block["quiet_reference"], strict=True
        )
    ]
    bounds = {}
    for i, name in enumerate(parent_names):
        groups = [pilot[name] for pilot in per_pilot]
        rows = [row for group in groups for row in group]
        bounds[name] = {
            key: float(
                np.mean([np.mean([row[key] for row in group]) for group in groups])
            )
            for key in ("static_r_bound", "direction_branch_r_bound")
        }
        bounds[name].update(
            turns_feasible=np.sum(
                [row["feasible_turns"] for row in rows], axis=0
            ).tolist(),
            quiet_feasible=[
                sum(quiet_curve_feasible(bank[:, i], ref, slope) for bank, ref in quiet)
                for slope in minimums
            ],
        )
    for i, score in enumerate(scores.values()):
        score["pace"] = pace_in_pilot_rests(rests, i)
        score["quiet_joint_pass"] = int(
            sum(
                np.ptp(np.percentile(bank[:, i], [5, 95])) <= PRIMARY
                and np.mean(abs(bank[:, i] - ref)) <= PRIMARY
                for bank, ref in quiet
            )
        )
    setup = np.linspace(0, 1, 200) ** 2
    clean = np.repeat([-0.40, -0.34, 1.40, 1.46, 0.48, 0.54], 4 * HZ)
    held = polar_setup_curve(setup, clean, 1).reshape(6, -1)
    return {
        "reserved_trials": sum(len(pilot[parent_names[0]]) for pilot in per_pilot),
        "quiet_windows": len(quiet),
        "minimum_slope": minimums,
        "selected_on_development": selected,
        "bounds": bounds,
        "polar_only": scores,
        "simulation": {
            "late_held_levels": held[:, -1].tolist(),
            "maximum_hold_width": float(np.ptp(held, axis=1).max()),
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    cli.add_argument("--after-pose-correction", action="store_true")
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        benchmark = pose_curve_report if args.after_pose_correction else report
        print(json.dumps(benchmark(args.data, args.replay), indent=2, allow_nan=False))
