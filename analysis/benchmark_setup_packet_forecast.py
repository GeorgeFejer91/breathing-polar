# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Forecast current H10 level using only earlier Polar samples for setup."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import (
    BASE,
    DIRECT,
    read_pilots,
    summarize,
    uncued_pace,
)
from benchmark_packet_coupling import levels as vibration_levels, previous_contiguous
from benchmark_quiet_levels import PRIMARY
from polar_repeat_setup import HZ, MAX_AGE
from polar_stage_centers import packet_static_level
from polar_vibration import REPLAY_RECIPE
from reconstruct_pilot_feedback import PACKET_SAMPLES, ROOT
from threadpoolctl import threadpool_limits

VIBRATION = "vibration-corrected tilt"
FORECAST = "forecast from earlier Polar"
HOLD = "forecast trained with stops"
BLEND = "vibration plus quarter of stop-trained forecast adjustment"
NAMES = (BASE, DIRECT, VIBRATION, FORECAST, HOLD, BLEND)
RATE = 100
NOMINAL_PERIOD = PACKET_SAMPLES / RATE
CADENCE_TOLERANCE = 0.04
SUBGROUP = 6
HORIZONS = np.array([0.0, 0.12, 0.24, 0.36])
CORRECTION_LIMIT = 0.25


def packet_features(packets, receipts):
    """Use sub-packet levels and the two earlier released packet tails."""
    small = packets.reshape(-1, PACKET_SAMPLES // SUBGROUP, SUBGROUP).mean(axis=-1)
    level = small[:, -2:].mean(axis=1)
    adjacent = [level[previous_contiguous(receipts, count)] for count in (1, 2)]
    return np.column_stack(
        (level, small - level[:, None], np.column_stack(adjacent) - level[:, None])
    )


def training_rows(receipts, start, stop):
    rows = np.arange(2, len(receipts) - 1)
    safe = (receipts[rows - 2] - (PACKET_SAMPLES - 1) / RATE >= start) & (
        receipts[rows + 1] < stop
    )
    hops = np.diff(receipts[rows[:, None] + np.arange(-2, 2)], axis=1)
    contiguous = (np.abs(hops - NOMINAL_PERIOD) <= CADENCE_TOLERANCE).all(axis=1)
    return rows[safe & contiguous]


def observed_changes(packets, features, rows):
    observed = np.column_stack((packets[rows], packets[rows + 1]))
    ends = PACKET_SAMPLES + np.rint(HORIZONS * RATE).astype(int)
    return (
        np.column_stack([observed[:, e - SUBGROUP : e].mean(axis=1) for e in ends])
        - features[rows, :1]
    )


def learn(packets, receipts, features, start, stop, *, holds):
    """Learn old-packet to future-Polar changes entirely within completed setup."""
    rows = training_rows(receipts, start, stop)
    if len(rows) < 30:
        raise ValueError(
            "The Polar setup needs at least 30 complete adjacent packet groups"
        )
    design = features[rows, 1:]
    response = observed_changes(packets, features, rows)
    gram = design.T @ design
    rhs = design.T @ response
    if holds:
        # A proposed stop has the same observed level and history, but its final
        # 12 samples are already flat. The desired future change is then zero.
        stopped = design.copy()
        end = PACKET_SAMPLES // SUBGROUP
        stopped[:, end - 2 : end] = 0
        gram += stopped.T @ stopped
    ridge = max(1e-10, 0.03 * np.trace(gram))
    return np.linalg.solve(gram + ridge * np.eye(len(gram)), rhs)


def forecast(features, receipts, ticks, weights):
    """Use the age of the latest packet to interpolate a bounded correction."""
    previous = np.searchsorted(receipts, ticks, side="right") - 1
    rows = np.maximum(0, previous)
    age = ticks - receipts[rows]
    corrections = features[:, 1:] @ weights
    right = np.clip(np.searchsorted(HORIZONS, age), 1, len(HORIZONS) - 1)
    left = right - 1
    fraction = np.clip(
        (age - HORIZONS[left]) / (HORIZONS[right] - HORIZONS[left]), 0, 1
    )
    change = (
        corrections[rows, left] * (1 - fraction) + corrections[rows, right] * fraction
    )
    proposed = features[rows, 0] + np.clip(change, -CORRECTION_LIMIT, CORRECTION_LIMIT)
    return np.where((previous >= 0) & (age <= MAX_AGE), proposed, np.nan)


def rest_diagnostics(packets, receipts, features, start, stop):
    """Fit the first two minutes and predict the final minute's own Polar levels."""
    split = start + 120
    heldout = training_rows(receipts, split, stop)
    target = observed_changes(packets, features, heldout)
    design = features[heldout, 1:]
    errors = {DIRECT: target}
    for label, holds in ((FORECAST, False), (HOLD, True)):
        fit = learn(packets, receipts, features, start, split, holds=holds)
        errors[label] = target - np.clip(
            design @ fit, -CORRECTION_LIMIT, CORRECTION_LIMIT
        )
    return {
        "eligible_training_packets": len(training_rows(receipts, start, stop)),
        "fit_first_120s_packets": len(training_rows(receipts, start, split)),
        "heldout_final_rest_packets": len(heldout),
        "polar_change_rmse_by_horizon": {
            name: np.sqrt(np.mean(error**2, axis=0)).tolist()
            for name, error in errors.items()
        },
    }


def build_levels(streams, timeline, parent, tracker, settings, diagnostics):
    stamps, raw, rate = streams["Accelerometer"]
    receipts, clock = timeline.packet, timeline.clock
    np.testing.assert_array_equal(
        stamps[PACKET_SAMPLES - 1 :: PACKET_SAMPLES], receipts
    )
    if rate != RATE or raw.shape != (len(receipts) * PACKET_SAMPLES, 3):
        raise ValueError("Expected the two original 100 Hz H10 packet recordings")
    native = raw.reshape(-1, PACKET_SAMPLES, 3) / 1000
    packets = settings["gain"] * packet_static_level(tracker, native)
    features = packet_features(packets, receipts)
    start, stop = timeline.periods["pre_baseline"]
    diagnostics.append(rest_diagnostics(packets, receipts, features, start, stop))
    regular, hold_trained = (
        forecast(
            features,
            receipts,
            clock,
            learn(packets, receipts, features, start, stop, holds=holds),
        )
        for holds in (False, True)
    )
    recent = np.searchsorted(receipts, clock, side="right") - 1
    direct = features[np.maximum(recent, 0), 0]
    baseline, vibration = vibration_levels(
        timeline, streams, parent, settings, tilt_training=True, recipe=REPLAY_RECIPE
    ).T
    bank = np.column_stack(
        (
            baseline,
            direct,
            vibration,
            regular,
            hold_trained,
            vibration + 0.25 * (hold_trained - direct),
        )
    )
    return np.where(
        (np.isfinite(regular) & np.isfinite(baseline) & (clock >= stop))[:, None],
        bank,
        np.nan,
    )


def simulate_holds():
    """Exercise stop, release, overrange and a small rise with native quantization noise."""
    sample_time = np.arange(252 * PACKET_SAMPLES) / RATE
    stop = 61.2
    elapsed = sample_time - stop
    commands = np.interp(
        elapsed,
        [0, 3, 5, 9, 9.8, 13.8, 14.4, 18.4, 20, 24, 29.52],
        [-1.4, -1.4, 2.2, 2.2, -1.4, -1.4, -1.28, -1.28, 0.6, 0.6, 0.2],
    )
    pace = 0.12 + 0.095 * np.sin(2 * np.pi * sample_time / 24)
    phase = 2 * np.pi * np.cumsum(pace) / RATE
    commands = np.where(elapsed < 0, 0.5 + 0.39 * np.sin(phase), commands)
    noise = np.random.default_rng(42).normal(0, 0.035, len(commands))
    packets = np.round((commands + noise) / 0.015).reshape(-1, PACKET_SAMPLES) * 0.015
    receipts = sample_time[PACKET_SAMPLES - 1 :: PACKET_SAMPLES]
    features = packet_features(packets, receipts)
    ticks = stop + np.arange(285) / HZ
    truth = np.interp(ticks, sample_time, commands)
    readings = {DIRECT: features[np.searchsorted(receipts, ticks, side="right") - 1, 0]}
    for label, holds in ((FORECAST, False), (HOLD, True)):
        fit = learn(packets, receipts, features, 0, stop, holds=holds)
        readings[label] = forecast(features, receipts, ticks, fit)
    result = {}
    for name, output in readings.items():
        result[name] = {"r": float(np.corrcoef(output, truth)[0, 1])}
        medians = {}
        for label, enter in (("high", 5), ("low", 9.8), ("small_rise", 14.4)):
            hold = np.arange(round(enter * HZ), round((enter + 4) * HZ))
            abs_error = np.abs(output[hold] - truth[hold])
            result[name][label] = {
                "first_second_mae": float(np.mean(abs_error[:HZ])),
                "fourth_second_mae": float(np.mean(abs_error[-HZ:])),
            }
            medians[label] = float(np.median(output[hold[-HZ:]]))
        result[name]["small_rise_gain"] = (
            medians["small_rise"] - medians["low"]
        ) / 0.12
    return result


def report(data, replay):
    diagnostics = []

    def build(streams, timeline, parent, tracker, settings):
        return build_levels(streams, timeline, parent, tracker, settings, diagnostics)

    pilots = read_pilots(data, replay, build, chronological=True)
    reserved, rests = summarize(pilots, development=False, names=NAMES)
    for col, name in enumerate(NAMES):
        reserved[name]["uncued_pace"] = uncued_pace(rests, col)
        reserved[name]["quiet_and_close"] = sum(
            int(
                (
                    (r["motion"][:, col] <= PRIMARY) & (r["errors"][:, col] <= PRIMARY)
                ).sum()
            )
            for r in rests
        )
    return {
        "reserved_trials": sum(
            repeat >= 5 for paced, _ in pilots for repeat, _ in paced
        ),
        "setup": diagnostics,
        "reserved": reserved,
        "simulation": simulate_holds(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
