# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5", "scipy==1.17.0"]
# ///
"""Measure how acceleration from an off-center H10 affects a virtual rotor."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_circumference_linkage import ROTOR_RADIUS_MM, score_breaths
from benchmark_linkage_packets import (
    NS,
    SOURCE_HZ,
    depth_trials,
    gravity,
    replay_packets,
)
from benchmark_straight_back_packets import delivery_clock
from check_polar_linkage import level_to_mm
from polar_voluntary_tracker import ThreeLevelCalibration
from scipy.signal import savgol_filter
from threadpoolctl import threadpool_limits

G = 9.80665
RATE = 200
ROWS = 36
UPDATE_HZ = 10
PHASES = (0, 12, 24)
READOUTS = ("last 30 ms", "short lead")
OFFSETS = {
    "on axle": (0.0, 0.0),
    "20 mm above": (20.0, 0.0),
    "20 mm below": (-20.0, 0.0),
    "20 mm sideways": (0.0, 20.0),
}
TAPE_WINDOW = 11


def rotation_acceleration(velocity, acceleration, offset_mm):
    """Specific-force change in mg, with positive measured angle opposite body rotation."""
    x, y = offset_mm
    inward = -(velocity[..., None] ** 2) * np.array([x, y, 0.0])
    tangent = -acceleration[..., None] * np.array([-y, x, 0.0])
    return (inward + tangent) / G


def modeled_acceleration(angle, velocity, acceleration, offset_mm):
    up = np.stack((np.cos(angle), np.sin(angle), np.zeros_like(angle)), axis=-1)
    return 1000 * up + rotation_acceleration(velocity, acceleration, offset_mm)


def correct_packets(packets, offset_mm, rate, *, fit_motion=False):
    """Subtract the motion estimated from each completed packet's angle history."""
    angle = np.unwrap(np.arctan2(packets[..., 1], packets[..., 0]), axis=-1)
    tick = (np.arange(packets.shape[1]) - (packets.shape[1] - 1) / 2) / rate
    basis = np.column_stack((np.ones(len(tick)), tick, tick**2 / 2))
    fit = np.linalg.pinv(basis)
    parameters = (angle - angle[:, :1]) @ fit.T
    parameters[:, 0] += angle[:, 0]
    if fit_motion:
        velocity_basis = np.column_stack(
            (np.zeros(len(tick)), np.ones(len(tick)), tick)
        )
        radius = np.asarray(offset_mm)
        tangent = np.array([-radius[1], radius[0]])
        for _ in range(3):
            angle = parameters @ basis.T
            velocity = parameters @ velocity_basis.T
            acceleration = parameters[:, 2, None]
            model = modeled_acceleration(angle, velocity, acceleration, offset_mm)[
                ..., :2
            ]
            phase_derivative = np.stack((-np.sin(angle), np.cos(angle)), axis=-1)
            jacobian = 1000 * phase_derivative[..., None] * basis[:, None, :]
            jacobian -= (
                2
                * velocity[..., None, None]
                / G
                * radius[:, None]
                * velocity_basis[:, None, :]
            )
            jacobian -= tangent[:, None] / G * np.array([0, 0, 1])
            matrix = jacobian.reshape(-1, 2 * len(tick), 3)
            residual = (packets[..., :2] - model).reshape(-1, 2 * len(tick), 1)
            transpose = matrix.transpose(0, 2, 1)
            parameters += np.linalg.solve(transpose @ matrix, transpose @ residual)[
                ..., 0
            ]
    _, speed, acceleration = parameters.T
    instant_speed = speed[:, None] + acceleration[:, None] * tick
    predicted = rotation_acceleration(instant_speed, acceleration[:, None], offset_mm)
    return packets - predicted


def rotor_packets(source, kinematics, anchors, phase):
    """Produce paired raw packets and common delivery times for each rotor position."""
    native_t = np.arange(round(len(source) * RATE / SOURCE_HZ)) / RATE
    native = np.stack([np.interp(native_t, source, field) for field in kinematics])
    noise = np.random.default_rng(42 + phase).normal(0, 2, (len(native_t), 3))
    calibrated = ThreeLevelCalibration.fit(
        *(np.repeat(row[None, :], 12, axis=0) for row in np.rint(gravity(anchors)))
    )
    ends = np.arange(phase + ROWS - 1, len(native_t), ROWS)
    stamps = ends * NS // RATE
    _, receipts = delivery_clock(stamps, "jitter", None)
    packet_rows = ends[:, None] + np.arange(1 - ROWS, 1)
    packets = {
        location: np.rint(modeled_acceleration(*native, offset) + noise)[packet_rows]
        for location, offset in OFFSETS.items()
    }
    return calibrated, stamps + NS, receipts, packets


def replay_motion(source, kinematics, anchors, phase, *, offset_error=(0.0, 0.0)):
    calibrated, stamps, receipts, raw = rotor_packets(
        source, kinematics, anchors, phase
    )
    ticks = np.arange(0, len(source) * NS // SOURCE_HZ, NS // UPDATE_HZ) / NS
    estimates = {}
    for location, packets in raw.items():
        variants = {location: packets}
        assumed_offset = np.asarray(OFFSETS[location]) + offset_error
        if assumed_offset.any():
            variants[f"{location}, corrected"] = correct_packets(
                packets, assumed_offset, RATE
            )
            variants[f"{location}, motion fit"] = correct_packets(
                packets, assumed_offset, RATE, fit_motion=True
            )
        for name, rows in variants.items():
            estimated = replay_packets(
                calibrated, RATE, stamps, receipts, rows, ticks, modes=READOUTS
            )
            estimates[name] = level_to_mm(estimated, anchors)
    return ticks, estimates


def measured_kinematics(travel):
    angle = travel / ROTOR_RADIUS_MM
    return [
        savgol_filter(angle, TAPE_WINDOW, 3, deriv=degree, delta=1 / SOURCE_HZ)
        for degree in range(3)
    ]


def compare_tapes(time, travel, drive, anchors, references):
    motion = measured_kinematics(travel)
    span = float(np.ptp(drive.distance(anchors)))
    scores = {}
    for phase in PHASES:
        _, feedback = replay_motion(time - time[0], motion, anchors, phase)
        for location, levels in feedback.items():
            for name, emitted in zip(READOUTS, levels.T, strict=True):
                trace = drive.distance(
                    np.repeat(emitted, SOURCE_HZ // UPDATE_HZ)[: len(time)]
                )
                for reference, (breaths, reference_span) in references.items():
                    by_ref = scores.setdefault((location, name), {}).setdefault(
                        reference, []
                    )
                    by_ref.append(
                        score_breaths(time, trace, breaths, span, reference_span)
                    )
    return scores


def bench_motion(reversal_s, *, reversal_mm=0.48):
    """Move smoothly between known plateaus with analytic angular derivatives."""
    time = np.arange(22 * SOURCE_HZ) / SOURCE_HZ
    path = np.zeros((3, len(time)))
    for start, duration, strap_step in (
        (1, 1, 12.0),
        (6, reversal_s, -reversal_mm),
        (11, 1, -24 + reversal_mm),
        (16, reversal_s, reversal_mm),
    ):
        magnitude = strap_step / (1.5 * ROTOR_RADIUS_MM)
        fraction = np.clip((time - start) / duration, 0, 1)
        path[0] += magnitude * fraction**3 * (10 + fraction * (-15 + 6 * fraction))
        path[1] += magnitude / duration * 30 * fraction**2 * (1 - fraction) ** 2
        path[2] += (
            magnitude
            / duration**2
            * 60
            * fraction
            * (1 - fraction)
            * (1 - 2 * fraction)
        )
    return time, path


def score_holds(clock, value, centered, reversal_s):
    difference = abs(value - centered)
    reversals = []
    for start, direction in ((6.0, -1), (16.0, 1)):
        before = (clock >= start - 1) & (clock < start)
        after = (clock >= start + 3) & (clock < start + 4)
        reversals.append(
            direction * (np.median(value[after]) - np.median(value[before]))
        )
    entry = (clock >= 2) & (clock < 3) | (clock >= 12) & (clock < 13)
    adjust = (clock >= 6) & (clock < 7 + reversal_s) | (clock >= 16) & (
        clock < 17 + reversal_s
    )
    settled = (clock >= 9) & (clock < 10) | (clock >= 19) & (clock < 20)
    return {
        "large_hold_entry_max_extra_error_mm": float(np.max(difference[entry])),
        "small_adjustment_max_extra_error_mm": float(np.max(difference[adjust])),
        "settled_max_extra_error_mm": float(np.max(difference[settled])),
        "smaller_retained_step_mm": float(min(reversals)),
    }


def bench():
    results = {}
    for reversal_s in (0.15, 0.50):
        source, motion = bench_motion(reversal_s)
        rows = {}
        for phase in PHASES:
            clock, feedback = replay_motion(source, motion, np.array([-4, 0, 4]), phase)
            for name, trace in feedback.items():
                for column, mode in enumerate(READOUTS):
                    position = 1.5 * trace[:, column]
                    on_axle = 1.5 * feedback["on axle"][:, column]
                    rows.setdefault(f"{name} · {mode}", []).append(
                        score_holds(clock, position, on_axle, reversal_s)
                    )
        results[str(reversal_s)] = {
            name: {
                key: (min if key == "smaller_retained_step_mm" else max)(
                    row[key] for row in scores
                )
                for key in scores[0]
            }
            for name, scores in rows.items()
        }
    return results


def report(directory):
    return {
        "tapes_against_airflow": depth_trials(directory, compare_method=compare_tapes),
        "bench": bench(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        print(json.dumps(report(args.data), indent=2, allow_nan=False))
