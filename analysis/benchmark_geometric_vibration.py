# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Recover gravity by projecting individual H10 samples along a vibration axis."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import read_pilots, summarize, uncued_pace
from benchmark_adaptive_gravity import BASELINES, correct_direction
from benchmark_packet_coupling import levels, trailing_matrices
from benchmark_polar_only import packet_grid
from benchmark_quiet_levels import PRIMARY
from polar_repeat_setup import MAX_AGE, unit
from polar_vibration import (
    NOISE_G,
    REPLAY_RECIPE,
    VIBRATION_HZ,
    VIBRATION_PACKET_SAMPLES,
    spectral_matrices,
)
from reconstruct_pilot_feedback import ROOT
from threadpoolctl import threadpool_limits

TAIL = 12
SETTINGS = tuple(product((1, 5), ("packet mean", "individual samples"), (0.25, 1.0)))
NAMES = (
    *BASELINES,
    *(
        f"{count}-packet covariance, {location}, {strength:g} correction"
        for count, location, strength in SETTINGS
    ),
)


def principal_axis(covariance):
    values, axes = np.linalg.eigh(covariance)
    power = values[:, -1]
    pair = values[:, -2]
    # Badly separated principal directions can jump even when the signal is unchanged.
    trust = np.clip((power - pair) / np.maximum(power, NOISE_G**2), 0, 1)
    trust *= np.clip((power - NOISE_G**2) / (3 * NOISE_G**2), 0, 1)
    return axes[:, :, -1], trust


def recover_samples(xyz, direction, confidence, radius, *, radial_floor=NOISE_G):
    """Find the nearer intersection with the gravity sphere; reject unstable tangencies."""
    along = np.sum(xyz * direction[:, None, :], axis=2)
    plane = xyz - along[:, :, None] * direction[:, None, :]
    length = np.sqrt(np.maximum(radius**2 - np.sum(plane**2, axis=2), 0))
    reliable_angle = np.minimum(length, abs(along)) / radius
    angular_weight = np.clip((reliable_angle - 0.20) / 0.30, 0, 1)
    radial_error = abs(np.linalg.norm(xyz, axis=2) - radius)
    radial_weight = np.divide(
        np.maximum(radial_error - radial_floor, 0), np.maximum(radial_error, 1e-12)
    )
    delta = (np.copysign(length, along) - along) * radial_weight * angular_weight
    return xyz + (delta * confidence[:, None])[:, :, None] * direction[:, None, :]


def estimate_tail(packets, covariance, radius, location):
    samples = packets[:, -TAIL:]
    if location == "packet mean":
        samples = samples.mean(axis=1, keepdims=True)
    direction, confidence = principal_axis(covariance)
    return recover_samples(samples, direction, confidence, radius).mean(axis=1)


def build_levels(streams, timeline, parent, tracker, settings):
    bases = levels(
        timeline, streams, parent, settings, tilt_training=True, recipe=REPLAY_RECIPE
    )
    stamps, raw, rate = streams["Accelerometer"]
    size = VIBRATION_PACKET_SAMPLES
    packet, clock = timeline.packet, timeline.clock
    np.testing.assert_array_equal(stamps[size - 1 :: size], packet)
    xyz = raw.reshape(-1, size, 3) / 1000
    covariance = spectral_matrices(xyz, rate)
    banks = {1: covariance, 5: trailing_matrices(packet, covariance, 5)}
    setup_end = timeline.windows[settings["gain_setup_trial"] - 1][-2] + 20
    axis = (
        (tracker.tangent @ tracker.direction)
        * (tracker.pause_gain / tracker.scale)
        * settings["gain"]
    )
    base = unit(timeline.xyz) @ axis
    deltas = {}
    for count, location in product(banks, ("packet mean", "individual samples")):
        corrected = estimate_tail(xyz, banks[count], tracker.radius, location)
        change = (unit(corrected) @ axis - base)[:, None]
        aligned, fresh, _ = packet_grid(packet, change, clock, max_age=MAX_AGE)
        deltas[count, location] = np.where(
            fresh & (clock >= setup_end), aligned[:, 0], 0
        )
    return np.column_stack(
        (
            bases,
            *(
                bases[:, 1] + strength * deltas[count, location]
                for count, location, strength in SETTINGS
            ),
        )
    )


def simulation_scene(tangent_ratio):
    """Repeat real height changes alongside several held heights and nuisance conditions."""
    time = np.arange(2_000) / VIBRATION_HZ
    height = np.interp(
        time, [0, 2, 6, 8, 12, 14, 18, 20], [0, 1.4, 1.4, -0.5, -0.5, -0.38, -0.38, 0]
    )
    radians = np.radians(4) * height
    gravity = np.column_stack(
        (np.sin(radians), np.zeros_like(radians), np.cos(radians))
    )
    tangent = np.column_stack(
        (np.cos(radians), np.zeros_like(radians), -np.sin(radians))
    )
    if tangent_ratio is None:
        measured = gravity
    else:
        side = tangent_ratio * np.cos(0.33 * time)
        if tangent_ratio == 1:
            side = np.ones_like(time)
        motion = np.sqrt(1 - side**2)[:, None] * gravity + side[:, None] * tangent
        acceleration = 0.016 * np.sin(2 * np.pi * 11 * time) + 0.016 * np.cos(
            1.7 * time
        )
        measured = gravity + acceleration[:, None] * motion
    return time, gravity, np.rint(1000 * measured) / 1000


def simulate(tangent_ratio):
    time, true_gravity, raw = simulation_scene(tangent_ratio)
    size = VIBRATION_PACKET_SAMPLES
    count = len(raw) // size
    packets = raw[: count * size].reshape(count, size, 3)
    times = time[size - 1 : count * size : size]
    ideal = true_gravity[: count * size].reshape(count, size, 3)[:, -TAIL:].mean(axis=1)
    observed = packets[:, -TAIL:].mean(axis=1)
    covariance = spectral_matrices(packets, VIBRATION_HZ)
    estimates = {
        "uncorrected": observed,
        "linear correction": correct_direction(observed, covariance, 1.0, NOISE_G),
        "packet mean": estimate_tail(packets, covariance, 1.0, "packet mean"),
        "individual samples": estimate_tail(
            packets, covariance, 1.0, "individual samples"
        ),
    }

    def height(xyz):
        return np.arctan2(xyz[:, 0], xyz[:, 2]) / np.radians(4)

    expected = height(ideal)
    holds = tuple((times >= start + 0.36) & (times < start + 4) for start in (2, 8, 14))
    return {
        name: {
            "rmse": float(np.sqrt(np.mean((height(result) - expected) ** 2))),
            "worst_hold_width": float(
                max(np.ptp(height(result)[mask]) for mask in holds)
            ),
            "settled_high": float(np.median(height(result)[holds[0]])),
            "settled_low": float(np.median(height(result)[holds[1]])),
            "small_rise": float(
                np.median(height(result)[holds[2]])
                - np.median(height(result)[holds[1]])
            ),
        }
        for name, result in estimates.items()
    }


def ambiguity_example():
    """Two constant gravity angles plus sideways motion yield identical full XYZ."""
    t = np.arange(VIBRATION_PACKET_SAMPLES) / VIBRATION_HZ
    shared = 0.006 * np.sin(2 * np.pi * 11 * t)
    angle = np.radians(4) * 0.40
    gravity = np.array(
        [[-np.sin(angle), 0, np.cos(angle)], [np.sin(angle), 0, np.cos(angle)]]
    )
    measured = np.broadcast_to(gravity[:, None, :], (2, len(t), 3)).copy()
    measured[:, :, 0] += shared[None, :] - gravity[:, None, 0]
    quantized = np.rint(measured * 1000)
    return {
        "true_level_difference": 0.8,
        "max_native_difference_mg": float(np.max(np.abs(quantized[0] - quantized[1]))),
    }


def report(data, replay):
    pilots = read_pilots(data, replay, build_levels, chronological=True)
    development, _ = summarize(pilots, True, names=NAMES)
    reserved, rests = summarize(pilots, False, names=NAMES)
    selected = max(NAMES[2:], key=lambda name: development[name]["paced"]["r"])
    for index, scores in enumerate(reserved.values()):
        error = np.concatenate([rest["errors"][:, index] for rest in rests])
        width = np.concatenate([rest["motion"][:, index] for rest in rests])
        scores["joint_quiet_pass"] = int(
            ((error <= PRIMARY) & (width <= PRIMARY)).sum()
        )
        scores["uncued_pace"] = uncued_pace(rests, index)
    return {
        "development_trials": sum(
            repeat < 5 for paced, _ in pilots for repeat, _ in paced
        ),
        "reserved_trials": sum(
            repeat >= 5 for paced, _ in pilots for repeat, _ in paced
        ),
        "selected_on_development": selected,
        "development": development,
        "reserved": reserved,
        "simulations": {
            "no interference": simulate(None),
            "changing direction": simulate(0.88),
            "tangential interference": simulate(1),
            "indistinguishable_native_packets": ambiguity_example(),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    parser.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = parser.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
