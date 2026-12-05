# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Check fixed positive height remappings against the reserved Vernier trials."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import read_pilots, summarize
from benchmark_marked_rest_offset import interval
from benchmark_packet_coupling import levels, pace_in_pilot_rests
from benchmark_paired_deviations import evaluate
from benchmark_quiet_levels import PRIMARY
from polar_repeat_setup import HZ
from polar_vibration import REPLAY_RECIPE
from reconstruct_pilot_feedback import ROOT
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


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
