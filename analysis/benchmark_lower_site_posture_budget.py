# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Measure how modeled torso rotation affects the lower-site packet calculation."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from benchmark_chest_array import (
    BOUNDED_LEAD,
    DEVELOPMENT,
    NOMINAL_AXIS,
    RESERVED,
    SOURCE_EXCLUSIONS,
    WINDOW,
    fixed_scale,
    load_recording,
    polar_rate_grid,
    timing_adjustments,
)
from benchmark_volitional_feedback import vernier_scores
from polar_signal_processing import HZ, ema
from polar_voluntary_tracker import fit_lower_site_scale
from reconstruct_pilot_feedback import PACKET_SAMPLES, previous_indices
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits

AMOUNTS_DEG = (0.0, 0.10, 0.25, 0.50)
DIRECTIONS_DEG = (0, 45, 90)
TOLERANCE = 0.10


def rotation_axis(model, direction_deg):
    """Zero degrees rotates in the breathing plane. Ninety rotates across it."""
    angle = np.deg2rad(direction_deg)
    breath_axis = np.cross(model.center, model.tangent)
    return np.cos(angle) * breath_axis + np.sin(angle) * np.asarray(model.tangent)


def shifted(xyz, axis, degrees):
    rotation = np.deg2rad(degrees)[..., None] * axis
    return Rotation.from_rotvec(rotation).apply(xyz)


def motion_profile(seconds):
    phase = np.maximum(0, seconds) % 24
    return np.interp(
        phase, [0, 1, 6, 7, 10, 11, 16, 17, 24], [0, 1, 1, 0, 0, -1, -1, 0, 0]
    )


def waveform(model, time, stamps, packets):
    held = packets[previous_indices(stamps, time)]
    base = model.levels(ema(held, 0.12))
    levels = model.levels(packets)
    lead = dict(timing_adjustments(time, stamps, levels[:, None]))[BOUNDED_LEAD][:, 0]
    return base + lead


def fit_array_site_scale(xyz, *, fit_range=fit_lower_site_scale):
    # Use the ends of the earlier sensor range only to orient the axis toward +Y.
    # The sign toward inhalation is determined once on the development wearers.
    projection = xyz @ NOMINAL_AXIS / np.linalg.norm(xyz, axis=1)
    low, high = np.quantile(projection, (0.1, 0.9))
    return fit_range(xyz, NOMINAL_AXIS, xyz[projection <= low], xyz[projection >= high])


def prepare(folder, subject):
    time, held, reference, (stamps, packets) = load_recording(
        folder / f"sub{subject}.mat", terminal_only=True
    )[120]
    setup = (time >= WINDOW[0]) & (time < WINDOW[1])
    model = fit_array_site_scale(ema(held[:, 0], 0.12)[setup])
    reference, _ = fixed_scale(reference, setup)
    return model, time, reference + 0.5, stamps, packets[:, 0]


def hold_check(
    model, direction, degrees, level, adjustment, *, axis=None, readout=waveform
):
    """Keep the intended level fixed through a lean, then make one small adjustment."""
    native = np.arange(15 * 200) / 200
    time = np.arange(15 * HZ) / HZ
    desired = level + adjustment * np.clip((native - 8.5) / 0.3, 0, 1)
    span = model.high_angle - model.low_angle
    angle = (desired - 0.5) * span
    xyz = 1000 * (
        np.cos(angle)[:, None] * np.asarray(model.center)
        + np.sin(angle)[:, None] * np.asarray(model.tangent)
    )
    lean = degrees * np.clip(native - 1.5, 0, 1)
    xyz = shifted(xyz, rotation_axis(model, direction) if axis is None else axis, lean)
    ticks, _, (stamps, packets) = polar_rate_grid(
        xyz, 200, time, packet_samples=PACKET_SAMPLES, quantized=True, native_hz=200
    )
    estimate = readout(model, ticks, stamps, packets)
    holds = [estimate[(ticks >= start) & (ticks < start + 4)] for start in (4, 10)]
    target = (level, level + adjustment)
    errors = [
        float(np.mean(np.abs(wave - expected)))
        for wave, expected in zip(holds, target, strict=True)
    ]
    widths = [float(np.ptp(np.quantile(wave, (0.05, 0.95)))) for wave in holds]
    before, after = (float(np.median(wave)) for wave in holds)
    gain = (after - before) / adjustment
    return {
        "worst_height_mae": max(errors),
        "worst_width": max(widths),
        "joint_hold_pass": max(*errors, *widths) <= TOLERANCE,
        "adjustment_gain": gain,
        "adjustment_in_range": 0.80 <= gain <= 1.20,
    }


def apply_case(rows, direction, degrees, *, axis=None, readout=waveform):
    waves, holds = [], []
    for model, time, reference, stamps, packets in rows:
        evaluated = (time >= WINDOW[1]) & (time < time[-1] - 1)
        original = readout(model, time, stamps, packets)[evaluated]
        signs = []
        for signed in (degrees, -degrees) if degrees else (0.0,):
            angles = signed * motion_profile(stamps - WINDOW[1])
            observed = shifted(
                packets,
                rotation_axis(model, direction) if axis is None else axis,
                angles,
            )
            estimate = readout(model, time, stamps, observed)[evaluated]
            r, plv, _, _, _, error, *_ = vernier_scores(
                reference[evaluated], estimate[:, None]
            )[0]
            change = np.quantile(abs(estimate - original), 0.95)
            signs.append((r, plv, error, change))
            holds.extend(
                hold_check(
                    model, direction, signed, level, step, axis=axis, readout=readout
                )
                for level, step in ((1.35, 0.12), (-0.35, -0.12))
            )
        r, plv, error, change = np.asarray(signs).T
        waves.append((min(r), min(plv), max(error), max(change)))
    r, plv, error, change = np.median(waves, axis=0)
    return {
        "signed_r": r,
        "phase_locking": plv,
        "level_rmse": error,
        "p95_height_change_from_motion": change,
        "wearers_with_r_at_least_0p90": int(np.sum(np.asarray(waves)[:, 0] >= 0.90)),
        "hold_cases": len(holds),
        "hold_passes": sum(item["joint_hold_pass"] for item in holds),
        "adjustment_passes": sum(item["adjustment_in_range"] for item in holds),
        "joint_passes": sum(
            item["joint_hold_pass"] and item["adjustment_in_range"] for item in holds
        ),
        "median_worst_hold_mae": float(
            np.median([item["worst_height_mae"] for item in holds])
        ),
    }


def report(folder):
    people = {
        i: prepare(folder, i) for i in (*DEVELOPMENT, *RESERVED, *SOURCE_EXCLUSIONS)
    }
    development = []
    for i in DEVELOPMENT:
        model, time, reference, stamps, packets = people[i]
        use = (time >= WINDOW[1]) & (time < time[-1] - 1)
        development.append(
            np.corrcoef(reference[use], waveform(model, time, stamps, packets)[use])[
                0, 1
            ]
        )
    sign = np.copysign(1, np.median(development))
    output = {
        "development_polarity": sign,
        "development_r_before_polarity": development,
    }
    for name, subjects in (
        ("reserved", RESERVED),
        ("including_source_quality_exclusions", (*RESERVED, *SOURCE_EXCLUSIONS)),
    ):
        rows = [
            (replace(model, tangent=tuple(sign * np.asarray(model.tangent))), *data)
            for model, *data in (people[i] for i in subjects)
        ]
        budget = [
            np.rad2deg(model.high_angle - model.low_angle) * TOLERANCE
            for model, *_ in rows
        ]
        cases = {
            f"{direction} deg direction, {amount:.2f} deg tilt": apply_case(
                rows, direction, amount
            )
            for amount in AMOUNTS_DEG
            for direction in ((0,) if amount == 0 else DIRECTIONS_DEG)
        }
        output[name] = {
            "wearers": len(rows),
            "ideal_in_plane_motion_budget_deg": budget,
            "cases": cases,
        }
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "directory", type=Path, help="directory with the original Munck v2 MAT files"
    )
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.directory), indent=2, allow_nan=False))
