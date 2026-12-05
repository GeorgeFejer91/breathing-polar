# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Separate timing-like error from level error, and restrict vibration to timing."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import BASE, read_pilots, summarize, uncued_pace
from benchmark_marked_rest_offset import interval
from benchmark_packet_coupling import (
    WINDOWS,
    levels as vibration_levels,
    packet_descriptors,
)
from benchmark_polar_only import packet_grid
from benchmark_quiet_levels import PRIMARY
from polar_repeat_setup import HZ, MAX_AGE
from polar_stage_centers import packet_static_level
from polar_vibration import LEAD_TICKS, REPLAY_RECIPE
from reconstruct_pilot_feedback import ROOT
from scipy.signal import savgol_filter
from threadpoolctl import threadpool_limits

VIBRATION = "vibration-corrected tilt"
CONSTANT = "fixed lead on observed velocity"
ADAPTIVE = "vibration controls lead on observed velocity"
NAMES = (BASE, VIBRATION, CONSTANT, ADAPTIVE)
MAX_LEAD_S = 0.45
MAX_CORRECTION = 0.25
DERIVATIVE_WINDOW = 9


def packet_velocity(receipts, level):
    gap = np.diff(receipts)
    return np.r_[
        0.0,
        np.divide(
            np.diff(level),
            gap,
            out=np.zeros_like(gap),
            where=(gap > 0) & (gap <= MAX_AGE),
        ),
    ]


def fit_lead(parent, speed, vibrations):
    """Use only completed setup. Fit a tilt advance by scaling an already measured velocity."""
    current = slice(None, -LEAD_TICKS)
    v = speed[current]
    change = parent[LEAD_TICKS:] - parent[current]
    power = v @ v
    if power <= 1e-12:
        return 0.0, np.zeros(1 + vibrations.shape[1])
    constant = float(np.clip(v @ change / power, 0, MAX_LEAD_S))
    design = v[:, None] * np.column_stack((np.ones(len(v)), vibrations[current]))
    gram = design.T @ design
    # Permit the constant lead while damping variance from the extra vibration terms.
    penalty = np.diag(np.r_[0.0, np.ones(vibrations.shape[1])])
    weights = np.linalg.solve(
        gram + max(1e-10, 0.1 * np.trace(gram)) * penalty, design.T @ change
    )
    return constant, weights


def lead_adjustment(speed, seconds):
    """No velocity means no correction, irrespective of the recorded vibration."""
    return np.clip(
        speed * np.clip(seconds, 0, MAX_LEAD_S), -MAX_CORRECTION, MAX_CORRECTION
    )


def build_levels(streams, timeline, parent, tracker, settings, diagnostics):
    base, corrected = vibration_levels(
        timeline, streams, parent, settings, tilt_training=True, recipe=REPLAY_RECIPE
    ).T
    level = packet_static_level(tracker, timeline.xyz)
    speed, fresh, _ = packet_grid(
        timeline.packet,
        packet_velocity(timeline.packet, level)[:, None],
        timeline.clock,
        max_age=MAX_AGE,
    )
    speed = speed[:, 0]
    descriptors, _ = packet_descriptors(timeline, streams)
    _, count, _ = REPLAY_RECIPE
    column = 6 * WINDOWS.index(count)
    design = descriptors[:, column : column + 6]
    start = timeline.windows[settings["gain_setup_trial"] - 1][-2]
    setup = interval(timeline.clock, start, start + 20)
    center = np.mean(design[setup][:-LEAD_TICKS], axis=0)
    design = design - center
    constant, weights = fit_lead(parent[setup], speed[setup], design[setup])
    adaptive = weights[0] + design @ weights[1:]
    diagnostics.append(
        {
            "constant_lead_s": constant,
            "adaptive_lead_s_setup_p10_p50_p90": np.quantile(
                np.clip(adaptive[setup], 0, MAX_LEAD_S), (0.1, 0.5, 0.9)
            ).tolist(),
        }
    )
    use = fresh & np.isfinite(base) & (timeline.clock >= start + 20)
    added = [
        np.where(use, lead_adjustment(settings["gain"] * speed, lead), 0.0)
        for lead in (constant, adaptive)
    ]
    return np.column_stack((base, corrected, *(base + v for v in added)))


def decompose(reference, estimates):
    """Partition squared error along orthogonal offset, reference level and reference slope."""
    derivative = savgol_filter(reference, DERIVATIVE_WINDOW, 2, deriv=1, delta=1 / HZ)
    edge = DERIVATIVE_WINDOW // 2
    end = slice(edge, -edge)
    ref = reference[end]
    error = estimates[end] - ref[:, None]
    bias = error.mean(axis=0)
    residual = error - bias
    level = ref - ref.mean()
    level_power = level @ level
    slope = derivative[end] - derivative[end].mean()
    if level_power <= 1e-12:
        raise ValueError("The paced reference needs a varying level")
    level_error = level[:, None] * ((level @ residual) / level_power)
    # Match the slope only after removing its component parallel to level.
    slope -= level * ((level @ slope) / level_power)
    slope_power = slope @ slope
    if slope_power <= 1e-12:
        raise ValueError("The paced reference needs a varying derivative")
    delay_error_s = -(slope @ residual) / slope_power
    delay_like = -slope[:, None] * delay_error_s
    remaining = residual - level_error - delay_like
    return {
        "offset": bias**2,
        "level_gain": np.mean(level_error**2, axis=0),
        "delay_like": np.mean(delay_like**2, axis=0),
        "remaining": np.mean(remaining**2, axis=0),
        "mse": np.mean(error**2, axis=0),
        "bias_spans": bias,
        "delay_like_s": delay_error_s,
    }


def synthetic_held_tilt():
    """Check variable vibration during four-second high and low levels beyond setup."""
    clock = np.arange(221) / HZ
    level = np.interp(
        clock,
        [0, 3, 5, 9, 12, 16, 17, 21, 22],
        [-1.4, -1.4, 2.2, 2.2, -1.4, -1.4, -1.28, -1.28, -0.7],
    )
    speed = np.r_[0.0, np.diff(level) * HZ]
    changing_lead = 0.2 + 0.18 * np.sin(clock * 2.9)
    output = level + lead_adjustment(speed, changing_lead)
    plateaus = [output[(clock > t) & (clock <= t + 3.9)] for t in (5, 12, 17)]
    edges = [2.2, -1.4, -1.28]
    return {
        "largest_steady_level_error": max(
            float(np.max(abs(a - b))) for a, b in zip(plateaus, edges, strict=True)
        ),
        "steady_small_rise": float(np.median(plateaus[2]) - np.median(plateaus[1])),
    }


def report(data, replay):
    diagnostics, partitions = [], []

    def build(streams, timeline, parent, tracker, settings):
        return build_levels(streams, timeline, parent, tracker, settings, diagnostics)

    def observe(trial, _indices, reference, output):
        if trial.repeat >= 5:
            parts = decompose(reference, output)
            np.testing.assert_allclose(
                sum(
                    parts[k]
                    for k in ("offset", "level_gain", "delay_like", "remaining")
                ),
                parts["mse"],
                rtol=0,
                atol=1e-12,
            )
            partitions.append(parts)

    pilots = read_pilots(data, replay, build, chronological=True, observe_trial=observe)
    reserved, rests = summarize(pilots, development=False, names=NAMES)
    means = {k: np.mean([p[k] for p in partitions], axis=0) for k in partitions[0]}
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
        reserved[name]["paced_error_components"] = {
            key: float(values[col]) for key, values in means.items()
        }
    return {
        "reserved_trials": len(partitions),
        "setup": diagnostics,
        "reserved": reserved,
        "simulation": synthetic_held_tilt(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
