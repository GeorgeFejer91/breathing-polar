# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "matplotlib==3.10.8", "numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5",
#     "scikit-learn==1.8.0", "scipy==1.17.1", "threadpoolctl==3.6.0",
# ]
# ///
"""Test a local common acceleration offset using the known gravity magnitude."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import read_pilots, summarize
from benchmark_packet_coupling import pace_in_pilot_rests
from benchmark_polar_only import packet_grid, unit
from benchmark_polar_pose_steps import HALF_STEP_METHOD, NAMES, pilot_readout
from benchmark_quiet_levels import PRIMARY
from benchmark_rotor_axis_setup import (
    ADJUSTED_HOLDS_S,
    FULL_HOLDS_S,
    PROFILE_S,
    positions,
)
from numpy.lib.stride_tricks import sliding_window_view
from polar_repeat_setup import HZ, MAX_AGE
from polar_stage_centers import packet_static_level
from reconstruct_pilot_feedback import PACKET_SAMPLES, ROOT
from score_wearer_control import waveform
from threadpoolctl import threadpool_limits

RATE = 100
TAIL = 12
MOTION_FLOOR_G = 0.002
MAX_TANGENT_G = 0.025
SETTINGS = tuple(product((1, 3, 7), (0.001, 0.004, 0.012), (0.0, 0.0002)))
STRENGTHS = (1.0, 0.5, 0.25, 0.125)
VARIANTS = {
    f"{count}-packet history, {ridge * 1000:g} mg ridge, "
    f"{guard * 1000:g} mg validation margin, ×{strength:g}": (
        (count, ridge, guard),
        strength,
    )
    for (count, ridge, guard), strength in product(SETTINGS, STRENGTHS)
}
LABELS = tuple(VARIANTS)
METHODS = (HALF_STEP_METHOD, *LABELS)


def tangent_offsets(history, radius, ridge):
    """Estimate constant tangent acceleration from squared-length differences."""
    mean = history.mean(axis=1)
    normal = unit(mean)
    radial = mean - radius * normal
    centered = history - mean[:, None, :]
    tangent = centered - (centered @ normal[..., None]) * normal[:, None, :]
    adjusted = history - radial[:, None, :]
    squared = np.sum(adjusted**2, axis=2)
    response = (squared - squared.mean(axis=1, keepdims=True)) / 2
    transpose = tangent.transpose(0, 2, 1) / history.shape[1]
    offset = np.linalg.solve(
        transpose @ tangent + ridge**2 * np.eye(3), transpose @ response[..., None]
    )[..., 0]
    return radial, offset


def packet_centers(time, packets, radius, count, ridge, margin):
    """Fit on already received rows and verify on the final 120 ms of each packet."""
    centers = np.zeros((len(packets), 3))
    cuts = np.flatnonzero(np.diff(time) > MAX_AGE) + 1
    for run in np.split(np.arange(len(packets)), cuts):
        block = packets[run]
        if len(block) < count:
            continue
        windows = sliding_window_view(block, count, axis=0).transpose(0, 3, 1, 2)
        windows = windows.reshape(len(windows), count * PACKET_SAMPLES, 3)
        check = windows[:, -TAIL:]
        radial, offset = tangent_offsets(windows[:, :-TAIL], radius, ridge)
        holdout = check - radial[:, None, :]
        cap = np.linalg.norm(offset, axis=1)
        offset *= np.divide(MAX_TANGENT_G, np.maximum(MAX_TANGENT_G, cap))[:, None]
        without = np.mean(abs(np.linalg.norm(holdout, axis=2) - radius), axis=1)
        with_fit = np.mean(
            abs(np.linalg.norm(holdout - offset[:, None, :], axis=2) - radius), axis=1
        )
        revisions = np.where((without - with_fit > margin)[:, None], offset, 0.0)
        # A stationary completed packet cannot revise the previous accepted offset.
        travel = np.linalg.norm(
            check.mean(axis=1) - block[count - 1 :, :TAIL].mean(axis=1), axis=1
        )
        latest = np.maximum.accumulate(
            np.where(travel >= MOTION_FLOOR_G, np.arange(len(check)), -1)
        )
        centers[run[count - 1 :]] = np.where(
            latest[:, None] >= 0, revisions[latest], 0.0
        )
    return centers


def build_levels(streams, timeline, parent, tracker, settings, diagnostics):
    stamp, raw, rate = streams["Accelerometer"]
    packet = timeline.packet
    if rate != RATE or raw.shape != (len(packet) * PACKET_SAMPLES, 3):
        raise ValueError("Expected complete 100 Hz native H10 packets")
    np.testing.assert_array_equal(stamp[PACKET_SAMPLES - 1 :: PACKET_SAMPLES], packet)
    base = pilot_readout(streams, timeline, parent, tracker, settings, [])[
        :, NAMES.index(HALF_STEP_METHOD)
    ]
    setup_complete = timeline.windows[settings["gain_setup_trial"] - 1][-2] + 20
    start = int(np.searchsorted(packet, setup_complete))
    packets = raw.reshape(-1, PACKET_SAMPLES, 3)[start:] / 1000
    point = timeline.xyz[start:]
    old_height = packet_static_level(tracker, point)
    results, activity = [base], {}
    estimates = {
        recipe: packet_centers(packet[start:], packets, tracker.radius, *recipe)
        for recipe in SETTINGS
    }
    for name, (recipe, strength) in VARIANTS.items():
        offsets = estimates[recipe] * strength
        delta = np.zeros(len(packet))
        delta[start:] = settings["gain"] * (
            packet_static_level(tracker, point - offsets) - old_height
        )
        aligned, fresh, _ = packet_grid(packet, delta[:, None], timeline.clock)
        results.append(base + np.where(fresh, aligned[:, 0], 0.0))
        activity[name] = {
            "covered_packets": len(offsets),
            "corrected_packets": int((np.linalg.norm(offsets, axis=1) > 1e-8).sum()),
            "max_level_adjustment": float(np.max(abs(delta))),
        }
    diagnostics.append(activity)
    return np.column_stack(results)


def simulation(selected, sensitivity, mode):
    """Keep the same box levels and flexible pace while changing the acceleration artifact."""
    periods = [4.4, 3.2, 2.2, 3.5, 1.8, 2.4]
    turns = PROFILE_S[-1] + np.r_[0, np.cumsum(periods)]

    def profile(time):
        phase = np.interp(time, turns, np.arange(len(turns)))
        return positions(time) / 8 + 0.24 * (1 - np.cos(2 * np.pi * phase))

    count = int((turns[-1] + 1) * RATE / PACKET_SAMPLES)
    time = np.arange(-PACKET_SAMPLES, (count - 1) * PACKET_SAMPLES) / RATE
    ends = time[PACKET_SAMPLES - 1 :: PACKET_SAMPLES]
    arrivals = ends + np.resize([0.03, 0.06, 0.10], len(ends))
    pitch = np.deg2rad(3.2) * profile(time)
    truth = np.column_stack((np.sin(pitch), np.zeros_like(pitch), np.cos(pitch)))
    xyz = truth.copy()
    if mode == "constant shift":
        xyz += [0.018, 0.0, 0.004]
    if mode == "varying local motion":
        nuisance = (0.01 * np.cos(1.7 * time) + 0.006 * np.sin(2 * np.pi * 11 * time))[
            :, None
        ]
        xyz += nuisance * np.array([0.7, 0.15, 0.7])
    packets = np.round(xyz * 1000).reshape(-1, PACKET_SAMPLES, 3) / 1000
    tail = packets[:, -TAIL:].mean(axis=1)
    ticks = np.arange(0.1, turns[-1], 1 / HZ)
    reference = 0.5 + profile(ticks)
    windows = (*FULL_HOLDS_S, *ADJUSTED_HOLDS_S)
    entry = [(ticks >= start) & (ticks < start + 1) for start, _ in windows]
    late = [(ticks >= end - 1) & (ticks < end) for _, end in windows]
    targets = np.array([np.median(reference[w]) for w in late])
    moving = ticks >= turns[0]
    ideal = truth.reshape(-1, PACKET_SAMPLES, 3)[:, -TAIL:].mean(axis=1)

    def level(values):
        return 0.5 + np.arctan2(values[:, 0], values[:, 2]) / np.deg2rad(3.2)

    ideal_height = level(ideal)
    raw_error = abs(level(tail) - ideal_height)
    results = {}
    for name in (HALF_STEP_METHOD, selected, sensitivity):
        center = np.zeros_like(tail)
        if name != HALF_STEP_METHOD:
            recipe, strength = VARIANTS[name]
            center = packet_centers(arrivals, packets, 1.0, *recipe) * strength
        values = tail - center
        height = level(values)
        error = abs(height - ideal_height)
        changed = np.linalg.norm(center, axis=1) > 1e-8
        observed, fresh, _ = packet_grid(arrivals, height[:, None], ticks)
        if not fresh.all():
            raise ValueError(
                "Simulated profile requires continuous completed-packet coverage"
            )
        output = observed[:, 0]
        held = np.array([np.median(output[w]) for w in late])
        results[name] = {
            "corrected_packets": int(changed.sum()),
            "corrected_packets_closer_to_true_angle": int(
                (changed & (error < raw_error - 1e-6)).sum()
            ),
            "corrected_packets_farther_from_true_angle": int(
                (changed & (error > raw_error + 1e-6)).sum()
            ),
            "packet_angular_height_rmse": float(np.sqrt(np.mean(error**2))),
            "worst_first_second_mae": max(
                float(np.mean(abs(output[w] - reference[w]))) for w in entry
            ),
            "worst_fourth_second_mae": max(
                float(np.mean(abs(output[w] - reference[w]))) for w in late
            ),
            "worst_fourth_second_movement": max(float(np.ptp(output[w])) for w in late),
            "adjustment_gain": (
                (held[2:] - held[:2]) / (targets[2:] - targets[:2])
            ).tolist(),
            "varying_pace_r": waveform(reference[moving], output[moving])["signed_r"],
        }
    return results


def report(data, replay):
    diagnostics = []

    def build(streams, timeline, parent, tracker, settings):
        return build_levels(streams, timeline, parent, tracker, settings, diagnostics)

    pilots = read_pilots(
        data, replay, build, chronological=True, fixed_columns=range(len(METHODS))
    )
    earlier, _ = summarize(pilots, True, names=METHODS)
    later, rests = summarize(pilots, False, names=METHODS)
    selected = max(
        (name for name in LABELS if VARIANTS[name][1] == 1),
        key=lambda name: earlier[name]["paced"]["r"],
    )
    sensitivity = max(
        (name for name in LABELS if VARIANTS[name][1] < 1),
        key=lambda name: earlier[name]["paced"]["r"],
    )
    for index, name in enumerate(METHODS):
        error = np.concatenate([rest["errors"][:, index] for rest in rests])
        movement = np.concatenate([rest["motion"][:, index] for rest in rests])
        later[name]["quiet_height_and_motion_pass"] = int(
            ((error <= PRIMARY) & (movement <= PRIMARY)).sum()
        )
        later[name]["uncued_pace"] = pace_in_pilot_rests(rests, index)
    return {
        "development_trials": sum(
            repeat < 5 for paced, _ in pilots for repeat, _ in paced
        ),
        "reserved_trials": sum(
            repeat >= 5 for paced, _ in pilots for repeat, _ in paced
        ),
        "selected_by_earlier_vernier_r": selected,
        "attenuated_sensitivity_selected_by_earlier_vernier_r": sensitivity,
        "earlier": earlier,
        "reserved": later,
        "packet_activity": diagnostics,
        "simulation": {
            mode: simulation(selected, sensitivity, mode)
            for mode in ("clean", "constant shift", "varying local motion")
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
