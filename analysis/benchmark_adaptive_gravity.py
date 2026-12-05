# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Test whether fast motion identifies a changing direction of interference in H10 tilt."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import read_pilots, summarize, uncued_pace
from benchmark_packet_coupling import levels, trailing_matrices
from benchmark_polar_only import packet_grid
from benchmark_quiet_levels import PRIMARY
from polar_repeat_setup import unit
from polar_vibration import (
    NOISE_G,
    REPLAY_RECIPE,
    VIBRATION_HZ,
    VIBRATION_PACKET_SAMPLES,
    spectral_matrices,
)
from reconstruct_pilot_feedback import ROOT
from threadpoolctl import threadpool_limits

BASELINES = ("marked rest and gain", "published vibration correction")
WINDOWS = {1: "latest packet", 5: "five packets", 0: "fixed setup"}
SETTINGS = tuple(product(WINDOWS, (1, 3), (0.25, 1)))
NAMES = BASELINES + tuple(
    f"{base} + {WINDOWS[count]}, {floor} mg, {gain:g} strength"
    for (count, floor, gain), base in product(SETTINGS, BASELINES)
)


def correct_direction(xyz, covariance, radius, noise):
    """Use radial error and fast-motion covariance to adjust only the tangent."""
    gravity = unit(xyz)
    coupled = (covariance @ gravity[..., None])[..., 0]
    radial_power = np.maximum(np.sum(coupled * gravity, axis=-1), 0)
    tangent = coupled - radial_power[:, None] * gravity
    radius_error = np.linalg.norm(xyz, axis=1) - radius
    error = np.sign(radius_error) * np.maximum(abs(radius_error) - NOISE_G, 0)
    return xyz - (error / (radial_power + noise**2))[:, None] * tangent


def build_levels(streams, timeline, parent, tracker, settings):
    bases = levels(
        timeline, streams, parent, settings, tilt_training=True, recipe=REPLAY_RECIPE
    )
    packets, clock, xyz = timeline.packet, timeline.clock, timeline.xyz
    stamps, raw, rate = streams["Accelerometer"]
    size = VIBRATION_PACKET_SAMPLES
    np.testing.assert_array_equal(stamps[size - 1 :: size], packets)
    covariance = spectral_matrices(raw.reshape(-1, size, 3) / 1000, rate)
    setup_start = timeline.windows[settings["gain_setup_trial"] - 1][-2]
    setup_end = setup_start + 20
    setup = (packets >= setup_start) & (packets < setup_end)
    frozen = covariance[setup].mean(axis=0)
    pools = {n: trailing_matrices(packets, covariance, n) for n in (1, 5)}
    pools[0] = frozen
    slope = (tracker.pause_gain / tracker.scale) * settings["gain"]
    axis = (tracker.tangent @ tracker.direction) * slope
    direct = unit(xyz) @ axis
    output = [bases]
    for count, noise_mg, strength in SETTINGS:
        adjusted = correct_direction(xyz, pools[count], tracker.radius, noise_mg / 1000)
        change = (unit(adjusted) @ axis - direct)[:, None]
        aligned, fresh, _ = packet_grid(packets, change, clock)
        active = np.where(fresh & (clock >= setup_end), aligned[:, 0], 0)
        output.append(bases + (strength * active)[:, None])
    return np.column_stack(output)


def simulations():
    # Twelve identical true tilt levels per plateau. The nuisance direction can vary.
    truth = np.repeat([-0.25, 1.30, 0.32, 0.44], 12)
    angle = np.radians(4) * truth
    direction = np.column_stack((np.sin(angle), np.zeros_like(angle), np.cos(angle)))
    tangent = np.column_stack((np.cos(angle), np.zeros_like(angle), -np.sin(angle)))
    clock = np.arange(VIBRATION_PACKET_SAMPLES) / VIBRATION_HZ
    vibration = 0.01 * np.sin(2 * np.pi * 11 * clock)
    vibration -= vibration[-12:].mean()
    bias = 0.009 * np.cos(np.arange(len(truth)) * np.pi / 12)
    disturbance = bias[:, None, None] + vibration[None, :, None]
    sideways = np.linspace(-0.88, 0.88, len(truth))[:, None]
    changing = sideways * tangent + np.sqrt(1 - sideways**2) * direction
    results = {}
    for motion, name in (
        (changing, "changing_direction"),
        (tangent, "tangential_interference"),
    ):
        raw = direction[:, None, :] + disturbance * motion[:, None, :]
        observed = raw[:, -12:].mean(axis=1)
        covariance = spectral_matrices(raw, VIBRATION_HZ)
        first = covariance[:12].mean(axis=0)
        estimates = {
            "uncorrected": observed,
            "fixed_direction": correct_direction(observed, first, 1.0, NOISE_G),
            "latest_packet": correct_direction(observed, covariance, 1.0, NOISE_G),
        }
        result = {}
        for label, estimate in estimates.items():
            height = np.arctan2(estimate[:, 0], estimate[:, 2]) / np.radians(4)
            result[label + "_rmse"] = float(np.sqrt(np.mean((height - truth) ** 2)))
            result[label + "_worst_hold_width"] = float(
                np.ptp(height.reshape(-1, 12), axis=1).max()
            )
        results[name] = result
    return results


def report(data, replay):
    pilots = read_pilots(data, replay, build_levels, chronological=True)
    development, _ = summarize(pilots, True, names=NAMES)
    reserved, rests = summarize(pilots, False, names=NAMES)
    selected = max(NAMES[2:], key=lambda name: development[name]["paced"]["r"])
    largest_reserved = max(NAMES[2:], key=lambda name: reserved[name]["paced"]["r"])
    for j, (name, scores) in enumerate(reserved.items()):
        error = np.concatenate([r["errors"][:, j] for r in rests])
        width = np.concatenate([r["motion"][:, j] for r in rests])
        scores["joint_quiet_pass"] = int(
            ((error <= PRIMARY) & (width <= PRIMARY)).sum()
        )
        if name in (*BASELINES, selected, largest_reserved):
            scores["uncued_pace"] = uncued_pace(rests, j)
    return {
        "reserved_trials": sum(
            repeat >= 5 for paced, _ in pilots for repeat, _ in paced
        ),
        "selected_on_development": selected,
        "largest_reserved_descriptive": largest_reserved,
        "development": development,
        "reserved": reserved,
        "simulations": simulations(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    parser.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        payload = json.dumps(report(args.data, args.replay), indent=2) + "\n"
    if args.out:
        args.out.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
