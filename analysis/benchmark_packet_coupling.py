# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Test whether fast motion shared between Polar axes improves fixed-range feedback."""

import argparse
import json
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
from benchmark_native_correction import ridge_coefficients
from benchmark_paired_deviations import evaluate
from benchmark_polar_only import packet_grid
from benchmark_volitional_feedback import OUTCOMES
from polar_repeat_setup import HZ, MAX_AGE
from reconstruct_pilot_feedback import PACKET_SAMPLES, ROOT
from threadpoolctl import threadpool_limits
from verify_rest_gain_live import incremental_parent

AXIS_PAIRS = np.triu_indices(3, k=1)
NOISE_G = 0.001
GROUPS = ("power", "coupling", "both", "power change", "coupling change", "both change")
WINDOWS = (1, 3, 5)
PENALTIES = (0.1, 1, 10)
LEAD_TICKS = 3  # 0.3 s on the 10 Hz feedback clock
REPLAY_RECIPE = ("both", 5, 0.1)
NAMES = (
    BASE,
    *(
        f"{g}, {w} packets, ridge {p:g}"
        for g, w, p in product(GROUPS, WINDOWS, PENALTIES)
    ),
)


def spectral_matrices(samples, hz):
    """In-band variances and cross products from each complete native packet."""
    width = samples.shape[1]
    x = np.linspace(-1, 1, width)
    basis, _ = np.linalg.qr(np.column_stack((np.ones(width), x, x**2)))
    shifted = samples - samples[:, :1]
    residual = shifted - basis @ (basis.T @ shifted)
    taper = np.hanning(width)
    spectrum = np.fft.rfft(residual * taper[None, :, None], axis=1)
    frequencies = np.fft.rfftfreq(width, 1 / hz)
    selected = spectrum[:, (frequencies >= 5) & (frequencies <= 30)]
    power_scale = 2 / (width * (taper @ taper))
    return power_scale * (selected.conj().transpose(0, 2, 1) @ selected).real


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


def describe(matrices):
    variances = np.maximum(matrices.diagonal(axis1=1, axis2=2), 0)
    power = np.log(variances + NOISE_G**2)
    left, right = AXIS_PAIRS
    coupling = matrices[:, left, right] * np.exp(
        -0.5 * (power[:, left] + power[:, right])
    )
    return np.column_stack((power, coupling))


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
    fit = setup
    if tilt_training:
        fit = slice(setup.start, setup.stop - LEAD_TICKS)
        observed_ahead = slice(fit.start + LEAD_TICKS, setup.stop)
        residual = parent[observed_ahead] - parent[fit]
    else:
        cue = 0.5 + 0.25 * np.sin(2 * np.pi * 0.1 * (clock[setup] - start))
        residual = cue - parent[setup]
    gain = settings["gain"]
    results = [gain * parent]
    slices = {"power": slice(0, 3), "coupling": slice(3, 6), "both": slice(0, 6)}
    for group, count, penalty in (
        (recipe,) if recipe else product(GROUPS, WINDOWS, PENALTIES)
    ):
        kind, _, change = group.partition(" ")
        j = (WINDOWS.index(count) + len(WINDOWS) * bool(change)) * 6
        design = aligned[:, j : j + 6][:, slices[kind]]
        neutral = 0 if change else np.mean(design[fit], axis=0)
        coef = ridge_coefficients(design[fit], residual, penalty)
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


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    cli.add_argument(
        "--tilt-training",
        action="store_true",
        help="Use the recorded setup tilt 0.3 s ahead to fit the correction.",
    )
    args = cli.parse_args()
    with threadpool_limits(1):
        print(
            json.dumps(
                report(args.data, args.replay, tilt_training=args.tilt_training),
                indent=2,
                allow_nan=False,
            )
        )
