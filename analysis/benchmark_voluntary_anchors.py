# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Replay the live anchor tracker using paced setup proxies in the two pilots."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_polar_correlation import balanced, load_trials
from benchmark_volitional_feedback import OUTCOMES, ROOT, pilot_inputs, vernier_scores
from polar_depth_posture import fit_balanced_posture, fit_depth_dependent_posture
from polar_voluntary_tracker import (
    CausalReadout,
    ThreeLevelCalibration,
    fit_posture_calibration,
)
from threadpoolctl import threadpool_limits

SETTINGS = tuple(product((0.25, 0.75, 1.25), (0.12, 0.35)))


def proxy_anchors(packet, xyz_packets, setup_start, delay):
    """Use only the first 20 s of existing paced instructions as a proxy for the anchor capture."""
    relative = packet - setup_start
    setup = (relative >= 0) & (relative < 20)
    cue = np.sin(2 * np.pi * 0.1 * (relative[setup] - delay))
    samples = xyz_packets[setup]
    return ThreeLevelCalibration.fit(
        samples[cue < -0.75].reshape(-1, 3),
        samples[np.abs(cue) < 0.3].reshape(-1, 3),
        samples[cue > 0.75].reshape(-1, 3),
    )


def stream_replay(reader, packet, stamps, axes, clock, calibration_end):
    wave = np.full(len(clock), np.nan)
    first = np.searchsorted(clock, calibration_end)
    packet_index = np.searchsorted(packet, calibration_end - 0.75)
    for i in range(first, len(clock)):
        now = clock[i]
        while packet_index < len(packet) and packet[packet_index] <= now:
            reader.observe(
                packet[packet_index], stamps[packet_index], axes[packet_index]
            )
            packet_index += 1
        emitted = reader.step(now)
        if emitted is not None:
            wave[i] = emitted
    return wave


def synthetic_posture_report(*, depth_check=False, balanced_setup=False):
    """Exercise the actual live tracker on paced, freely timed, and held movements."""

    def orientation(breath, side):
        x, y = np.broadcast_arrays(breath, side)
        vector = np.column_stack((x, y, np.ones_like(x)))
        return 1000 * vector / np.linalg.norm(vector, axis=1, keepdims=True)

    levels = [orientation(np.full(30, depth), 0) for depth in (-0.025, 0, 0.025)]
    direct = ThreeLevelCalibration.fit(*levels)
    sample_rate = 100
    packet = np.arange(0, 55, 0.30)
    stamps = packet[:, None] + np.arange(-29, 1) / sample_rate
    clock = np.arange(0, 54.5, 0.10)
    times = (0, 4, 8, 12, 16, 18, 19, 21, 22, 27, 38, 42, 54)
    chosen = (
        -0.02,
        0.05,
        0.05,
        -0.035,
        -0.035,
        0.015,
        0.015,
        -0.015,
        -0.015,
        0.068,
        0.068,
        -0.06,
        -0.06,
    )
    raw_breath = np.interp(stamps, times, chosen)
    actual = np.asarray(
        [direct.level(row) for row in orientation(np.interp(clock, times, chosen), 0)]
    )
    poses = {
        "distinct_direction": np.array(
            [[0.016, 0.030], [-0.016, -0.030], [0.008, 0.015], [-0.008, -0.015]]
        ),
        "different_lean_directions": np.array(
            [[0.027, 0.012], [-0.027, -0.012], [0.004, 0.032], [-0.004, -0.032]]
        ),
        "same_as_breath": np.array([[0.025, 0], [-0.025, 0], [0.012, 0], [-0.012, 0]]),
    }
    if depth_check or balanced_setup:
        poses["depth_dependent_lean"] = poses["distinct_direction"]
        poses["incompatible_depths"] = poses["distinct_direction"]

    def at_depth(pose, depth, interaction):
        return pose * (1 + interaction * np.tanh(np.asarray(depth)[..., None] / 0.025))

    depths = (-0.025, 0, 0.025)
    directions = ("lean_forward", "lean_backward", "lean_left", "lean_right")
    results = {}
    for label, marks in poses.items():
        interaction = {
            "depth_dependent_lean": np.array([0.75, -0.3]),
            "incompatible_depths": np.array([1.7, 0]),
        }.get(label, np.zeros(2))

        capture = {
            str(index): orientation(np.full(30, forward), side)
            for index, (forward, side) in enumerate(marks)
        }
        selected, details = fit_posture_calibration(levels, capture)
        fits = {"direct": direct, "selected": selected}
        depth_details = None
        balanced_details = None
        if depth_check:
            outer = {}
            for target, depth in ((0, -0.025), (1, 0.025)):
                outer[target] = {}
                for index in (0, 2):
                    forward, side = at_depth(marks[index], depth, interaction)
                    outer[target][f"{target}_{index}"] = orientation(
                        np.full(30, depth + forward), side
                    )
            fits["depth_checked"], depth_details = fit_posture_calibration(
                levels, capture, outer_postures=outer
            )
            posture_dependent = None
            posture_fit_error = None
            try:
                posture_dependent = fit_depth_dependent_posture(levels, capture, outer)
            except ValueError as error:
                posture_fit_error = str(error)
            fits["posture_dependent_anchors"] = posture_dependent or direct
        if balanced_setup:
            def sweep(fraction, interaction=interaction, marks=marks):
                return [
                    {
                        direction: orientation(np.full(30, depth + forward), side)
                        for direction, (forward, side) in zip(
                            directions, at_depth(marks * fraction, depth, interaction), strict=True,
                        )
                    }
                    for depth in depths
                ]

            variants, balanced_details = fit_balanced_posture(
                levels, sweep(1), levels, sweep(0.8)
            )
            fits.update({f"balanced_{name}": fit for name, fit in variants.items() if fit is not None})
            fits["balanced_selected"] = variants[balanced_details["selected"]]
        fraction = np.interp(
            stamps, [0, 31, 33, 36, 41, 47, 49, 55], [0, 0, 1.2, 1.2, 0, 0, -0.8, -0.8]
        )
        lean = np.maximum(0, fraction)[..., None] * at_depth(
            marks[0], raw_breath, interaction
        ) + np.minimum(0, fraction)[..., None] * at_depth(
            marks[2], raw_breath, interaction
        )
        xyz = orientation(
            (raw_breath + lean[..., 0]).ravel(), lean[..., 1].ravel()
        ).reshape(*stamps.shape, 3)
        scores = {}
        for name, calibration in fits.items():
            feedback = stream_replay(
                CausalReadout(calibration, sample_rate), packet, stamps, xyz, clock, 0
            )
            early = (clock >= 29) & (clock < 31)
            high_lean = (clock >= 34) & (clock < 36)
            late_low = (clock >= 50) & (clock < 54)
            scores[name] = {
                "r": float(np.corrcoef(actual, feedback)[0, 1]),
                "high_hold_false_change": float(
                    np.median(feedback[high_lean]) - np.median(feedback[early])
                ),
                "upper_hold_level_error": float(
                    np.mean(feedback[high_lean] - actual[high_lean])
                ),
                "lower_hold_level_error": float(
                    np.mean(feedback[late_low] - actual[late_low])
                ),
                "highest_level": float(np.max(feedback)),
                "lowest_level": float(np.min(feedback)),
            }
        results[label] = {
            "correction_selected": details["correction_selected"],
            **scores,
        }
        if depth_details is not None:
            results[label]["depth_correction_selected"] = depth_details[
                "correction_selected"
            ]
            results[label]["posture_dependent_anchors_fit"] = (
                posture_dependent is not None
            )
            if posture_fit_error is not None:
                results[label]["posture_dependent_anchors_error"] = posture_fit_error
        if balanced_details is not None:
            results[label]["balanced_default"] = balanced_details["selected"]
            results[label]["balanced_repeat_validation"] = balanced_details["validation"]
    return results


def report(data, replay):
    trials = load_trials(replay)
    outcomes = {setting: [] for setting in SETTINGS}
    failures = {setting: {} for setting in SETTINGS}
    for inputs, scored in pilot_inputs(data, trials, with_raw=True):
        packet, _, _, windows, clock, _, (stamps, xyz, rate) = inputs
        stamps = stamps.reshape(len(packet), -1)
        axes = xyz.reshape(len(packet), -1, 3)
        setup_start = windows[0][-2]
        pilot = scored[0][0].pilot
        for delay, smoothing in SETTINGS:
            setting = delay, smoothing
            try:
                calibration = proxy_anchors(packet, axes, setup_start, delay)
            except ValueError as error:
                failures[setting][pilot] = str(error)
                continue
            reader = CausalReadout(calibration, rate, smoothing_s=smoothing)
            emitted = stream_replay(
                reader, packet, stamps, axes, clock, setup_start + 20
            )
            for trial, indices in scored:
                estimates = emitted[indices, None]
                if not np.isfinite(estimates).all():
                    raise ValueError(
                        "No complete output on the shared pilot scoring interval"
                    )
                measure = vernier_scores(
                    trial.references[trial.score_span, 1], estimates
                )[0]
                outcomes[setting].append((trial, measure))
    result = {}
    for setting, data_rows in outcomes.items():
        result[str(setting)] = {"setup_failures": failures[setting]}
        if failures[setting]:
            continue
        observed, measures = zip(*data_rows, strict=True)
        matrix = np.asarray(measures)
        for name, indices in (
            ("development", [i for i, t in enumerate(observed) if t.repeat <= 4]),
            ("reserved", [i for i, t in enumerate(observed) if t.repeat >= 5]),
        ):
            result[str(setting)][name] = {
                "trials": len(indices),
                "scores": dict(
                    zip(
                        OUTCOMES,
                        balanced(matrix, observed, indices).tolist(),
                        strict=True,
                    )
                ),
            }
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    cli.add_argument("--simulate-posture-setup", action="store_true")
    args = cli.parse_args()
    with threadpool_limits(1):
        results = report(args.data, args.replay)
        if args.simulate_posture_setup:
            results["simulated_posture_setup"] = synthetic_posture_report()
            results["simulated_depth_posture_setup"] = synthetic_posture_report(
                depth_check=True
            )
            results["simulated_balanced_posture_setup"] = synthetic_posture_report(
                balanced_setup=True
            )
        print(json.dumps(results, indent=2, allow_nan=False))
