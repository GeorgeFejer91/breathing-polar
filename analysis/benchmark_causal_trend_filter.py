# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8", "pandas==3.0.1", "pyxdf==1.17.5"]
# ///
"""Compare causal difference-penalized smoothing on fixed-scale Polar feedback."""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import (
    BASE,
    choose,
    read_pilots,
    summarize,
    trailing_median,
)
from benchmark_packet_coupling import levels, pace_in_pilot_rests
from benchmark_paired_deviations import evaluate
from benchmark_polar_only import spans
from benchmark_quiet_levels import PRIMARY
from benchmark_rotor_axis_setup import (
    ADJUSTED_HOLDS_S,
    FULL_HOLDS_S,
    PROFILE_S,
    positions,
)
from benchmark_volitional_feedback import OUTCOMES
from numpy.lib.stride_tricks import sliding_window_view
from polar_repeat_setup import HZ
from polar_vibration import REPLAY_RECIPE
from reconstruct_pilot_feedback import ROOT, previous_indices
from threadpoolctl import threadpool_limits

PARENT = "vibration-corrected tilt"
HUBER_SPANS = 0.05


def trend_endpoint(values, points, order, penalty, robust=False):
    """Use the newest value of each fit over past and present output ticks."""
    result = values.copy()
    identity = np.eye(points)
    differences = np.diff(identity, n=order, axis=0)
    regularizer = penalty * (differences.T @ differences)
    weights = np.linalg.solve(identity + regularizer, identity[-1])
    for section in spans(np.isfinite(values)):
        measured = values[section]
        if len(measured) < points:
            continue
        history = sliding_window_view(measured, points)
        latest = history[:, -1]
        centered = history - latest[:, None]
        endpoint = centered @ weights
        if robust:
            trend = np.linalg.solve(identity + regularizer, centered.T).T
            for _ in range(3):
                confidence = HUBER_SPANS / np.maximum(
                    HUBER_SPANS, abs(trend - centered)
                )
                weighted_system = regularizer + identity * confidence[:, None, :]
                trend = np.linalg.solve(
                    weighted_system, (confidence * centered)[..., None]
                )[..., 0]
            endpoint = trend[:, -1]
        result[section][points - 1 :] = latest + endpoint
    return result


def packet_endpoint(values, updated, filter_observed):
    """Use each newly available packet once and apply its correction until the next."""
    result = values.copy()
    for section in spans(np.isfinite(values)):
        measured = values[section]
        starts = np.r_[0, 1 + np.flatnonzero(updated[section][1:])]
        observed = measured[starts]
        correction = filter_observed(observed) - observed
        result[section] += np.repeat(correction, np.diff(np.r_[starts, len(measured)]))
    return result


def filters_for(points_tested, unit):
    return {
        f"{name} · {points} {unit} · {penalty:g}": partial(
            trend_endpoint, points=points, order=order, penalty=penalty, robust=robust
        )
        for name, order, robust in (
            ("step penalty", 1, False),
            ("slope penalty", 2, False),
            ("robust slope penalty", 2, True),
        )
        for points in points_tested
        for penalty in (2, 16)
    }


FILTERS = {
    PARENT: np.copy,
    "trailing median 5": partial(trailing_median, points=5),
    **filters_for((5, 9), "ticks"),
}
PACKET_FILTERS = filters_for((3, 5), "packets")


def readouts(values, packets):
    updated = np.r_[True, np.diff(packets) != 0]
    return {
        **{name: process(values) for name, process in FILTERS.items()},
        **{
            name: packet_endpoint(values, updated, process)
            for name, process in PACKET_FILTERS.items()
        },
    }


def simulated_holds():
    time = np.arange(PROFILE_S[-1] * HZ) / HZ
    clean = 0.5 + positions(time) / 8
    disturbance = 0.07 * np.sin(2 * np.pi * 1.7 * time) + 0.018 * np.sin(
        2 * np.pi * 0.7 * time
    )
    disturbance[[83, 124, 201, 255]] += [0.25, -0.25, 0.25, -0.25]
    holds = (*FULL_HOLDS_S, *ADJUSTED_HOLDS_S)
    final = [(time >= end - 1) & (time < end) for _, end in holds]
    first = [(time >= start) & (time < start + 1) for start, _ in holds]
    targets = np.array([3, -2, 2.94, -1.94])
    packets = (time / 0.36).astype(int)
    direct, noisy_estimates = (
        readouts(clean, packets),
        readouts(clean + disturbance, packets),
    )
    stats = {}
    for name, exact in direct.items():
        noisy = noisy_estimates[name]
        final_levels = np.array([np.median(exact[t]) for t in final])
        stats[name] = {
            "worst_clean_first_second_mae": max(
                float(np.mean(abs(exact[t] - value)))
                for t, value in zip(first, targets, strict=True)
            ),
            "worst_clean_last_second_error": float(np.max(abs(final_levels - targets))),
            "worst_noisy_last_second_width": max(
                float(np.ptp(noisy[t])) for t in final
            ),
            "adjustment_gain": (
                (final_levels[2:] - final_levels[:2]) * [-1, 1] / 0.06
            ).tolist(),
        }
    return stats


def report(data, replay):
    matched_trials, estimates = [], {}

    def build(streams, timeline, parent, _tracker, settings):
        _, published = levels(
            timeline,
            streams,
            parent,
            settings,
            tilt_training=True,
            recipe=REPLAY_RECIPE,
        ).T
        # The existing scorer adds the fixed rest shift to each column afterward.
        packets = previous_indices(timeline.packet, timeline.clock)
        return np.column_stack(list(readouts(published, packets).values()))

    names = (*FILTERS, *PACKET_FILTERS)

    def observe(trial, _indices, _reference, wave):
        if trial.repeat >= 5:
            full = np.full((len(trial.elapsed_ms), len(names)), np.nan)
            full[trial.score_span] = wave
            matched_trials.append(trial)
            estimates[trial.pilot, trial.number] = full

    pilots = read_pilots(data, replay, build, chronological=True, observe_trial=observe)
    result = {"simulation": simulated_holds()}
    for stage, earlier in (("development", True), ("reserved", False)):
        scores, rests = summarize(pilots, earlier, names=names)
        error = np.concatenate([r["errors"] for r in rests])
        width = np.concatenate([r["motion"] for r in rests])
        for i, method in enumerate(names):
            scores[method]["uncued_pace"] = pace_in_pilot_rests(rests, i)
            scores[method]["quiet_height_and_width_pass"] = int(
                ((error[:, i] <= PRIMARY) & (width[:, i] <= PRIMARY)).sum()
            )
        result[stage] = scores
    # Apply the baseline-relative development rule to the published vibration readout.
    comparison = {
        BASE if name == PARENT else name: row
        for name, row in result["development"].items()
    }
    selected, eligible = choose(comparison, names=tuple(comparison))
    result["selected"] = PARENT if selected == BASE else selected
    result["eligible"] = [PARENT if name == BASE else name for name in eligible]
    by_pilot = [
        np.mean(
            [score[:, OUTCOMES.index("r")] for repeat, score in paced if repeat >= 5],
            axis=0,
        )
        for paced, _ in pilots
    ]
    result["reserved_r_by_pilot"] = dict(
        zip(names, np.column_stack(by_pilot).tolist(), strict=True)
    )
    repeated = evaluate(matched_trials, estimates, names)["balanced"]
    result["repeat_pairs"] = repeated["pairs"]
    for name in names:
        result["reserved"][name]["repeat_difference_r"] = repeated["methods"][name][
            "delta_r"
        ]
        result["reserved"][name]["repeat_difference_gain"] = repeated["methods"][name][
            "delta_slope"
        ]
    result["trial_counts"] = {
        stage: sum(
            (repeat < 5) == earlier for paced, _ in pilots for repeat, _ in paced
        )
        for stage, earlier in (("development", True), ("reserved", False))
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    parser.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
