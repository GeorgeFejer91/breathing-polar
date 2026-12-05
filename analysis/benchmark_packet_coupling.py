# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Test whether fast motion shared between Polar axes improves fixed-range feedback."""

import argparse
import json
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import (
    BASE,
    choose,
    marked_rest_anchors,
    read_pilots,
    recorded_rest_blocks,
    summarize,
    uncued_pace,
)
from benchmark_marked_rest_offset import anchor_level, interval
from benchmark_paired_deviations import evaluate
from benchmark_polar_only import packet_grid
from benchmark_volitional_feedback import OUTCOMES
from polar_repeat_setup import HZ, MAX_AGE
from polar_signal_processing import ridge_coefficients
from polar_vibration import REPLAY_RECIPE, describe, fit_tilt_lead, spectral_matrices
from reconstruct_pilot_feedback import PACKET_SAMPLES, ROOT
from score_wearer_control import REFERENCE_GAP_S, cycle_intervals, native_pace_changes
from threadpoolctl import threadpool_limits
from verify_rest_gain_live import incremental_parent

GROUPS = ("power", "coupling", "both", "power change", "coupling change", "both change")
WINDOWS = (1, 3, 5)
PENALTIES = (0.1, 1, 10)
NAMES = (
    BASE,
    *(
        f"{g}, {w} packets, ridge {p:g}"
        for g, w, p in product(GROUPS, WINDOWS, PENALTIES)
    ),
)


def trailing_matrices(stamps, matrices, count):
    """Average at most count packets in the current contiguous block."""
    ordinal = np.arange(len(stamps))
    start = previous_contiguous(stamps, count - 1)
    totals = np.concatenate((np.zeros((1, 3, 3)), np.cumsum(matrices, axis=0)))
    return (totals[ordinal + 1] - totals[start]) / (ordinal + 1 - start)[:, None, None]


def previous_contiguous(stamps, count):
    """Use a prior packet only within the same contiguous run."""
    ordinal = np.arange(len(stamps))
    beginning = np.maximum.accumulate(
        np.where(np.r_[True, np.diff(stamps) > MAX_AGE], ordinal, 0)
    )
    return np.maximum(beginning, ordinal - count)


def packet_descriptors(timeline, streams):
    packet, clock = timeline.packet, timeline.clock
    native_time, raw, rate = streams["Accelerometer"]
    if rate != 100 or raw.shape != (len(packet) * PACKET_SAMPLES, 3):
        raise ValueError("Expected complete 100 Hz XYZ packets")
    np.testing.assert_array_equal(
        native_time[PACKET_SAMPLES - 1 :: PACKET_SAMPLES], packet
    )
    matrices = spectral_matrices(raw.reshape(-1, PACKET_SAMPLES, 3) / 1000, rate)
    latest = [describe(trailing_matrices(packet, matrices, count)) for count in WINDOWS]
    previous = previous_contiguous(packet, 2)
    shifts = [values - values[previous] for values in latest]
    descriptors = np.column_stack((*latest, *shifts))
    return packet_grid(packet, descriptors, clock, max_age=MAX_AGE)[:2]


def levels(timeline, streams, parent, settings, *, tilt_training=False, recipe=None):
    aligned, fresh = packet_descriptors(timeline, streams)
    clock = timeline.clock
    start = timeline.windows[settings["gain_setup_trial"] - 1][-2]
    setup = interval(clock, start, start + 20)
    if (
        setup.stop - setup.start != 20 * HZ
        or not fresh[setup].all()
        or not np.isfinite(parent[setup]).all()
    ):
        raise ValueError("Expected complete normal-breath setup")
    cue = 0.5 + 0.25 * np.sin(2 * np.pi * 0.1 * (clock[setup] - start))
    gain = settings["gain"]
    results = [gain * parent]
    slices = {"power": slice(0, 3), "coupling": slice(3, 6), "both": slice(0, 6)}
    for group, count, penalty in (
        (recipe,) if recipe else product(GROUPS, WINDOWS, PENALTIES)
    ):
        kind, _, change = group.partition(" ")
        j = (WINDOWS.index(count) + len(WINDOWS) * bool(change)) * 6
        design = aligned[:, j : j + 6][:, slices[kind]]
        if tilt_training:
            neutral, coef = fit_tilt_lead(design[setup], parent[setup], penalty)
        else:
            neutral = np.mean(design[setup], axis=0)
            coef = ridge_coefficients(design[setup], cue - parent[setup], penalty)
        if change:
            neutral = 0
        adjustment = np.where(
            fresh & (clock >= start + 20), (design - neutral) @ coef, 0.0
        )
        results.append(gain * (parent + adjustment))
    return np.column_stack(results)


def replay_levels(streams, timeline, settings):
    """Use the earlier-selected tilt-trained recipe on the original feedback clock."""
    parent, _ = incremental_parent(timeline)
    _, estimate = levels(
        timeline, streams, parent, settings, tilt_training=True, recipe=REPLAY_RECIPE
    ).T
    clock = timeline.clock
    fixed, gain = settings["first_rest"], settings["gain"]
    gain_end = timeline.windows[settings["gain_setup_trial"] - 1][-1]
    anchors = marked_rest_anchors(streams, timeline, parent, gain_end)
    output = np.full_like(estimate, np.nan)
    for number, _, _, start, stop in timeline.windows:
        if number in anchors:
            take = interval(clock, start, stop)
            output[take] = estimate[take] + (fixed - gain * anchors[number])
    for _, start, stop in recorded_rest_blocks(streams, timeline):
        if start >= gain_end and stop > start + 10:
            end = start + 10
            take = interval(clock, end, stop)
            level = anchor_level(parent, clock, start, end, end)
            output[take] = estimate[take] + (fixed - gain * level)
    return output


def report(data, replay, *, tilt_training=False):
    matched_trials, estimates = [], {}

    def build(streams, timeline, parent, _tracker, settings):
        return levels(timeline, streams, parent, settings, tilt_training=tilt_training)

    def observe(trial, _indices, _reference, wave):
        if trial.repeat >= 5:
            full = np.full((len(trial.elapsed_ms), len(NAMES)), np.nan)
            full[trial.score_span] = wave
            matched_trials.append(trial)
            estimates[trial.pilot, trial.number] = full

    pilots = read_pilots(data, replay, build, chronological=True, observe_trial=observe)
    development, _ = summarize(pilots, development=True, names=NAMES)
    selected, eligible = choose(development, names=NAMES)
    reserved, rests = summarize(pilots, development=False, names=NAMES)
    for i, name in enumerate(NAMES):
        reserved[name]["uncued_pace"] = uncued_pace(rests, i)
    repeats = evaluate(matched_trials, estimates, NAMES)["balanced"]
    r_column = OUTCOMES.index("r")
    by_pilot = [
        np.mean(
            [result[:, r_column] for repeat, result in paced if repeat >= 5], axis=0
        )
        for paced, _ in pilots
    ]
    return {
        "target_during_correction_setup": "tilt 0.3 s ahead"
        if tilt_training
        else "setup cue",
        "development_trials": sum(
            repeat < 5 for paced, _ in pilots for repeat, _ in paced
        ),
        "reserved_trials": sum(
            repeat >= 5 for paced, _ in pilots for repeat, _ in paced
        ),
        "selection": selected,
        "eligible": eligible,
        "development": development,
        "reserved": reserved,
        "reserved_r_by_pilot": dict(
            zip(NAMES, np.column_stack(by_pilot).tolist(), strict=True)
        ),
        "repeat_difference_pairs": repeats["pairs"],
        "repeat_differences": {
            name: {
                key: values[key]
                for key in ("delta_r", "delta_slope", "cue_adjusted_delta_r")
            }
            for name, values in repeats["methods"].items()
        },
    }


def wearer_pace_report(data, replay):
    """Apply the prospective turn scorer to the two frozen readouts on pilot rests."""
    names = BASE, "vibration-corrected tilt"
    minimum_excursion, max_age = 0.10, 0.25

    def build(streams, timeline, parent, _tracker, settings):
        return levels(
            timeline,
            streams,
            parent,
            settings,
            tilt_training=True,
            recipe=REPLAY_RECIPE,
        )

    pilots = read_pilots(data, replay, build, chronological=True)
    reserved, rests = summarize(pilots, development=False, names=names)
    for column, name in enumerate(names):
        reserved[name]["uncued_pace"] = pace_in_pilot_rests(
            rests, column, minimum_excursion=minimum_excursion, max_age=max_age
        )
    return {
        "clock": "reconstructed 10 Hz pilot clock",
        "reserved_paced_trials": sum(
            repeat >= 5 for paced, _ in pilots for repeat, _ in paced
        ),
        "later_uncued_blocks": len(rests),
        "minimum_excursion": minimum_excursion,
        "maximum_output_age_s": max_age,
        "scores": reserved,
    }


def pace_in_pilot_rests(rests, column, *, minimum_excursion=0.10, max_age=0.25):
    counts = []
    for rest in rests:
        time = rest["time"]
        reference = cycle_intervals(
            time, rest["belt"], minimum_excursion, REFERENCE_GAP_S
        )
        raw = np.column_stack((time, rest["wave"][:, column], np.zeros_like(time)))
        counts.append(
            native_pace_changes(time, reference, raw, minimum_excursion, max_age)
        )
    totals = (
        "eligible",
        "measurable",
        "recovered",
        "unchanged_measurable",
        "false_changes",
    )
    return {
        **{field: sum(row[field] for row in counts) for field in totals},
        "outcomes": dict(
            Counter(change["outcome"] for row in counts for change in row["changes"])
        ),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    cli.add_argument(
        "--tilt-training",
        action="store_true",
        help="Use the recorded setup tilt 0.3 s ahead to fit the correction.",
    )
    cli.add_argument(
        "--wearer-pace",
        action="store_true",
        help="compare the two frozen live readouts with the wearer-control pace scorer",
    )
    args = cli.parse_args()
    with threadpool_limits(1):
        result = (
            wearer_pace_report(args.data, args.replay)
            if args.wearer_pace
            else report(args.data, args.replay, tilt_training=args.tilt_training)
        )
        print(
            json.dumps(
                result,
                indent=2,
                allow_nan=False,
            )
        )
