# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Replay direct Polar level tracking with posture rejection and finite-history phase correction."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_polar_only import HZ, packet_grid, spans, unit
from benchmark_volitional_feedback import ROOT, level, pilot_screen
from polar_signal_processing import ema
from threadpoolctl import threadpool_limits

DELAYS = (4, 8, 12, 16, 20)
SCALE_PADDING = 1.4


def posture_weight(positions, shrink):
    """Keep unit response along the setup breathing axis while minimizing pose motion."""
    if len(positions) < 3 or shrink is None:
        return np.array([1.0, 0.0])
    centered = positions - np.median(positions, axis=0)
    cov = centered.T @ centered / len(positions)
    # In a two-axis tangent plane the constrained covariance solution has this closed form.
    cross = -cov[0, 1] / max(1e-10, cov[1, 1] + shrink * np.trace(cov))
    return np.array([1.0, cross])


def lag_deltas(samples):
    """Stable input has exactly zero contribution after the last lag."""
    idx = np.arange(len(samples))
    return np.column_stack([samples[np.maximum(0, idx - lag)] - samples for lag in DELAYS])


def corrections(design, expected, raw, penalty):
    centered = design - design.mean(axis=0)
    covariance = centered.T @ centered
    residual = expected - raw
    residual -= residual.mean()
    return np.linalg.solve(
        covariance + max(1e-10, penalty * np.trace(covariance)) * np.eye(len(covariance)), centered.T @ residual
    )


def posture_bank(packet, xyz, setup, windows, time):
    grid, fresh, _ = packet_grid(packet, xyz, time)
    relative = time - windows[0][-2]
    cued = (relative >= 0) & (relative < 20) & fresh
    setup_phase = np.sin(2 * np.pi * 0.1 * relative[cued])
    output = {}
    for seconds in (0.12, 0.35, 0.65):
        orientations = np.full((len(grid), 3), np.nan)
        for segment in spans(fresh):
            orientations[segment] = unit(ema(grid[segment], seconds))
        setup_samples = unit(ema(setup[30], seconds))
        gravity = unit(setup_samples.mean(axis=0))
        cued_axes = orientations[cued]
        respiratory = (cued_axes - cued_axes.mean(axis=0)).T @ setup_phase
        axis = unit(respiratory - gravity * (respiratory @ gravity))
        tangent = np.column_stack((axis, np.cross(gravity, axis)))
        points = orientations @ tangent
        calibration = setup_samples @ tangent
        # Fixed across every trial. No normalization on the test data.
        lows, highs = np.quantile(calibration[:, 0], (0.05, 0.95))
        scale = max(0.002, SCALE_PADDING * (highs - lows))
        features = np.full((len(time), 2 * len(DELAYS)), np.nan)
        for segment in spans(fresh):
            features[segment] = lag_deltas(points[segment]) / scale
        setup_level = level(points[cued, 0], lows, highs)
        phase_models = {
            penalty: features @ corrections(features[cued], 0.5 + 0.25 * setup_phase, setup_level, penalty)
            for penalty in (0.03, 0.15)
        }
        phase_models[None] = np.zeros(len(time))
        for shrink, penalty, center, gain in product(
            (None, 0.03, 0.20), (None, 0.03, 0.15), ("fixed", "pretrial center"), (0.8, 1.0, 1.4)
        ):
            wave = np.full(len(time), np.nan)
            sampled_positions = []
            for number, _, _, start, stop in windows:
                resting = (time < start) & (time >= start - 5) & fresh
                if resting.sum() >= HZ:
                    sampled_positions.append(np.median(points[resting], axis=0))
                if number == 1:
                    continue
                test = (time >= start) & (time < stop)
                w = posture_weight(np.asarray(sampled_positions), shrink)
                zero = np.median(calibration, axis=0)
                if center == "pretrial center" and resting.sum() >= HZ:
                    zero = sampled_positions[-1]
                wave[test] = 0.5 + gain * ((points[test] - zero) @ w / scale + phase_models[penalty][test])
            output[seconds, shrink, penalty, gain, center] = wave
    return output


def posture_challenge():
    """Two-axis posture changes and the ambiguous same-axis case during box breathing."""
    time = np.arange(1950) / HZ
    windows = [
        (1, "setup", 1.0, 10.0, 30.0),
        (2, "calibration", 1.0, 40.0, 72.0),
        (3, "calibration", 1.0, 82.0, 114.0),
        (4, "hold and pace", 1.0, 124.0, 194.0),
    ]
    theta = np.zeros(len(time))
    for _, _, _, start, stop in windows[:3]:
        turn = (time >= start) & (time < stop)
        theta[turn] = 0.02 * np.sin(2 * np.pi * 0.1 * (time[turn] - start))
    last = (time >= 124) & (time < 194)
    elapsed = time[last] - 124
    breakpoints = [0, 4, 8, 12, 16, 19, 22, 25, 28, 32, 36, 49, 53, 70]
    excursion = [-1, 1, 1, -1, -1, 1.5, 1.5, -1.5, -1.5, 0.4, 1.8, 1.8, -1.7, -1.7]
    motion = np.interp(elapsed, breakpoints, excursion)
    theta[last] = 0.02 * motion
    target = 0.5 + motion / 2.8
    # Pretrial positions shift before each trial. A late lean occurs during the high hold.
    pose = np.interp(
        time, [0, 4, 35, 77, 119, 166, 170, 194], [0.02, 0.02, -0.025, 0.032, -0.012, -0.012, 0.025, 0.025]
    )
    prep = np.arange(300) / HZ
    tilt = 0.02 * np.sin(2 * np.pi * 0.1 * prep)
    setup = {30: np.column_stack((tilt, np.zeros_like(tilt), np.ones_like(tilt)))}
    result = {}
    central = (elapsed >= 40) & (elapsed < 48)
    before = (elapsed >= 39) & (elapsed < 41)
    after = (elapsed >= 46) & (elapsed < 48)
    empty = elapsed >= 56
    for scenario, nuisance in (("oblique", np.array([0.65, 1.0])), ("same_axis", np.array([1.0, 0.0]))):
        axes = np.column_stack((theta, np.zeros_like(theta))) + pose[:, None] * nuisance
        raw = unit(np.column_stack((axes, np.ones(len(time)))))
        raw += np.random.default_rng(42).normal(0, 0.002, raw.shape)
        bank = posture_bank(time, raw, setup, windows, time)
        variants = {}
        for label, shrink in (("direct", None), ("posture correction", 0.03)):
            wave = bank[0.12, shrink, 0.03, 1.0, "pretrial center"][last]
            variants[label] = {
                "r": float(np.corrcoef(wave, target)[0, 1]),
                "high_level": float(np.median(wave[central])),
                "high_hold_shift": float(np.median(wave[after]) - np.median(wave[before])),
                "low_level": float(np.median(wave[empty])),
                "level_rmse": float(np.sqrt(np.mean((wave - target) ** 2))),
            }
        result[scenario] = variants
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    comparisons = {
        "level-error winner without lateral posture subtraction": (0.12, None, 0.03, 0.8, "pretrial center"),
        "level-error winner without short-history correction": (0.12, 0.20, None, 0.8, "pretrial center"),
        "level-error winner with higher fixed gain": (0.12, 0.20, 0.03, 1.4, "pretrial center"),
    }
    with threadpool_limits(1):
        result = pilot_screen(args.data, args.replay, posture_bank, comparisons)
    print(json.dumps({"pilot": result, "engineering": posture_challenge()}, indent=2, allow_nan=False))
