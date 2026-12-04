# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Replay direct Polar level tracking with posture rejection and finite-history phase correction."""

import argparse
import json
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_polar_only import HZ, packet_grid, spans, unit
from benchmark_volitional_feedback import ROOT, level, pilot_screen
from polar_lean_projection import minimax_weights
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


def lag_deltas(samples, delays=DELAYS):
    """Stable input has exactly zero contribution after the last lag."""
    idx = np.arange(len(samples))
    return np.column_stack([samples[np.maximum(0, idx - lag)] - samples for lag in delays])


def corrections(design, expected, raw, penalty):
    centered = design - design.mean(axis=0)
    covariance = centered.T @ centered
    residual = expected - raw
    residual -= residual.mean()
    return np.linalg.solve(
        covariance + max(1e-10, penalty * np.trace(covariance)) * np.eye(len(covariance)), centered.T @ residual
    )


def setup_tangent(setup_samples, cued_axes, setup_phase):
    gravity = unit(setup_samples.mean(axis=0))
    respiratory = (cued_axes - cued_axes.mean(axis=0)).T @ setup_phase
    axis = unit(respiratory - gravity * (respiratory @ gravity))
    return np.column_stack((axis, np.cross(gravity, axis)))


def tilt_coordinates(grid, fresh, setup_xyz, cued, setup_phase, seconds):
    orientations = np.full((len(grid), 3), np.nan)
    for segment in spans(fresh):
        orientations[segment] = unit(ema(grid[segment], seconds))
    setup_samples = unit(ema(setup_xyz, seconds))
    tangent = setup_tangent(setup_samples, orientations[cued], setup_phase)
    return orientations @ tangent, setup_samples @ tangent


def posture_bank(packet, xyz, setup, windows, time, *, minimax=False, fixed_only=False):
    grid, fresh, _ = packet_grid(packet, xyz, time)
    relative = time - windows[0][-2]
    cued = (relative >= 0) & (relative < 20) & fresh
    setup_phase = np.sin(2 * np.pi * 0.1 * relative[cued])
    output = {}
    for seconds in (0.12, 0.35, 0.65):
        points, calibration = tilt_coordinates(grid, fresh, setup[30], cued, setup_phase, seconds)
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
        postures = (1.5, 3.0) if minimax else (None, 0.03, 0.20)
        centers = ("fixed",) if minimax or fixed_only else ("fixed", "pretrial center")
        zero = np.median(calibration, axis=0)
        if minimax:
            setup_positions = np.median(calibration.reshape(-1, 5 * HZ, 2), axis=1)
            moves = (setup_positions - zero) / scale
            frozen_weights = {
                bound: minimax_weights(np.array([1.0, 0.0]), moves, bound)
                for bound in postures
            }
        for shrink, penalty, center, gain in product(
            postures, (None, 0.03, 0.15), centers, (0.8, 1.0, 1.4)
        ):
            if minimax:
                weights = frozen_weights[shrink]
                combined = (points - zero) @ weights / scale + phase_models[penalty]
                output[seconds, shrink, penalty, gain, center] = 0.5 + gain * combined
                continue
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
                baseline = zero
                if center == "pretrial center" and resting.sum() >= HZ:
                    baseline = sampled_positions[-1]
                wave[test] = 0.5 + gain * ((points[test] - baseline) @ w / scale + phase_models[penalty][test])
            output[seconds, shrink, penalty, gain, center] = wave
    return output


def integrate_motion(points, weights, initial):
    """Accumulate measured changes. Rotation of the readout axis alone has zero effect."""
    increment = np.diff(points, axis=0, prepend=points[:1])
    return initial + np.cumsum(np.sum(increment * weights, axis=1))


def adaptive_axis_bank(packet, xyz, setup, windows, time):
    """Estimate the motion direction recursively without filtering away held displacement."""
    grid, fresh, _ = packet_grid(packet, xyz, time)
    elapsed = time - windows[0][-2]
    cued = (elapsed >= 0) & (elapsed < 20) & fresh
    phase = np.sin(2 * np.pi * 0.1 * elapsed[cued])
    out = {}
    for seconds in (0.15, 0.45):
        points, calibrated = tilt_coordinates(grid, fresh, setup[30], cued, phase, seconds)
        lo, hi = np.quantile(calibrated[:, 0], (0.05, 0.95))
        span = max(0.002, 1.4 * (hi - lo))
        setup_zero = np.median(calibrated, axis=0)
        history = np.full((len(time), 2 * len(DELAYS)), np.nan)
        for segment in spans(fresh):
            history[segment] = lag_deltas(points[segment], DELAYS) / span
        setup_level = level(points[cued, 0], lo, hi)
        correction = history @ corrections(history[cued], 0.5 + 0.25 * phase, setup_level, 0.10)
        for memory, adaptive, with_history, gain, center in product(
            (3.0, 9.0, 20.0),
            (0.35, 0.7, 1.0),
            (False, True),
            (0.8, 1.25, 1.8),
            ("fixed", "pretrial center"),
        ):
            wave = np.full(len(time), np.nan)
            for number, _, _, start, stop in windows:
                if number == 1:
                    continue
                context = (time < start) & (time >= start - 5) & fresh
                zero = (
                    np.median(points[context], axis=0)
                    if center == "pretrial center" and context.sum() >= HZ
                    else setup_zero
                )
                for segment in spans((time >= start) & (time < stop) & fresh):
                    angles = (points[segment] - zero) / span
                    delta = lag_deltas(angles, (6,))
                    energy = delta[:, :, None] * delta[:, None, :]
                    cov = ema(energy, memory)
                    power, vectors = np.linalg.eigh(cov)
                    axis = vectors[:, :, -1]
                    axis = np.where(axis[:, :1] < 0, -axis, axis)
                    usable = (power[:, 1] - power[:, 0]) / np.maximum(1e-8, power[:, 1])
                    frac = (adaptive * usable)[:, None]
                    weights = (1 - frac) * np.array([1.0, 0.0]) + frac * axis
                    initial = angles[0, 0]
                    direct = integrate_motion(angles, weights, initial)
                    if with_history:
                        direct += correction[segment]
                    wave[segment] = 0.5 + gain * direct
            out[seconds, memory, adaptive, with_history, gain, center] = wave
    return out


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
    variants = cli.add_mutually_exclusive_group()
    variants.add_argument(
        "--adaptive-axis", action="store_true", help="Screen change-integrated adaptive projection"
    )
    variants.add_argument(
        "--minimax", action="store_true", help="Minimize the largest projection of setup position changes"
    )
    args = cli.parse_args()
    comparisons = {
        "level-error winner without lateral posture subtraction": (0.12, None, 0.03, 0.8, "pretrial center"),
        "level-error winner without short-history correction": (0.12, 0.20, None, 0.8, "pretrial center"),
        "level-error winner with higher fixed gain": (0.12, 0.20, 0.03, 1.4, "pretrial center"),
    }
    with threadpool_limits(1):
        if args.adaptive_axis:
            result = pilot_screen(args.data, args.replay, adaptive_axis_bank)
        elif args.minimax:
            result = pilot_screen(args.data, args.replay, partial(posture_bank, minimax=True))
        else:
            result = pilot_screen(args.data, args.replay, posture_bank, comparisons)
    report = {"pilot": result}
    if not args.adaptive_axis and not args.minimax:
        report["engineering"] = posture_challenge()
    print(json.dumps(report, indent=2, allow_nan=False))
