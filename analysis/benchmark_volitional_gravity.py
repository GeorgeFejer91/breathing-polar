# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Test whether a Polar-only gravity constraint can reject directional acceleration."""

import argparse
import json
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_polar_only import PACKET_SAMPLES, unit
from benchmark_volitional_asymmetric import FIXED_CENTER_RECIPES
from benchmark_volitional_feedback import ROOT, pilot_screen
from benchmark_volitional_posture import posture_bank
from threadpoolctl import threadpool_limits

STRENGTHS = (0.25, 0.60, 1.0)
GAINS = (0.8, 1.0, 1.3, 1.4)
FITS = ("within packet", "between packets")


def nuisance_direction(residual, gravity):
    """Estimate the direction of the movement associated with signed radial changes."""
    centered = residual - np.mean(residual, axis=0)
    radial = centered @ gravity
    axis = unit(centered.T @ radial)
    if axis @ gravity < 0:
        return -axis
    return axis


def remove_direction(xyz, axis, radius, strength):
    """Recover the gravity branch consistent with setup, with less correction near ambiguity."""
    plane = xyz - (xyz @ axis)[:, None] * axis
    remaining = np.sqrt(np.maximum(0.0, radius**2 - (plane * plane).sum(axis=1)))
    reconstructed = plane + remaining[:, None] * axis
    # Near tangent contact, tiny transverse errors make the recovered angle unstable.
    reliability = np.clip((remaining / radius - 0.25) / 0.25, 0, 1)
    return xyz + (strength * reliability)[:, None] * (reconstructed - xyz)


def calibrate(packet, xyz, raw_mg, start):
    setup = (packet >= start) & (packet < start + 20)
    if setup.sum() < 12:
        raise ValueError("Insufficient completed packets in the 20 s Polar setup")
    gravity = unit(np.median(xyz[setup], axis=0))
    radius = float(np.median(np.linalg.norm(xyz[setup], axis=1)))
    native = raw_mg.reshape(-1, PACKET_SAMPLES, 3)[setup] / 1000
    # Difference the means of consecutive 60 ms blocks within each completed packet.
    averages = native.reshape(-1, PACKET_SAMPLES // 6, 6, 3).mean(axis=2)
    inside = np.diff(averages, axis=1).reshape(-1, 3)
    between = np.diff(xyz[setup], axis=0)
    return (
        radius,
        gravity,
        {
            "within packet": nuisance_direction(inside, gravity),
            "between packets": nuisance_direction(between, gravity),
        },
    )


def corrected_inputs(xyz, setup, axis, radius, strength):
    return remove_direction(xyz, axis, radius, strength), {
        duration: remove_direction(samples, axis, radius, strength)
        for duration, samples in setup.items()
    }


def incumbent_readouts(packet, xyz, setup, windows, time):
    incumbent = posture_bank(packet, xyz, setup, windows, time, fixed_only=True)
    return [incumbent[key] for key in FIXED_CENTER_RECIPES]


def bank(
    packet, xyz, setup, windows, time, _folder, acceleration, *, fits, information
):
    _, raw_mg, _ = acceleration
    radius, gravity, axes = calibrate(packet, xyz, raw_mg, windows[0][-2])
    if fits:
        information.append(
            {
                "radius_g": radius,
                "alignments_with_gravity": {
                    key: float(axis @ gravity) for key, axis in axes.items()
                },
                "angle_between_nuisance_fits_deg": float(
                    np.rad2deg(np.arccos(np.clip(axes[FITS[0]] @ axes[FITS[1]], -1, 1)))
                ),
            }
        )
    result = {}
    settings = list(product(fits, STRENGTHS)) if fits else [("original", 0)]
    for fit, strength in settings:
        if strength:
            axis = axes[fit]
            corrected, calibration = corrected_inputs(
                xyz, setup, axis, radius, strength
            )
        else:
            corrected, calibration = xyz, setup
        readouts = incumbent_readouts(packet, corrected, calibration, windows, time)
        for i, original in enumerate(readouts):
            for gain in GAINS:
                # The two fixed-center recipes' original gain is 0.8.
                wave = 0.5 + (gain / FIXED_CENTER_RECIPES[i][3]) * (original - 0.5)
                result[fit, strength, FIXED_CENTER_RECIPES[i][:3], gain, "fixed"] = wave
    return result


def engineering_check():
    time = np.arange(600) / 10
    reference = np.interp(
        time,
        [0, 4, 8, 12, 16, 20, 24, 27, 38, 42, 59],
        [0.0, 1.45, 1.45, -0.5, -0.5, 0.55, 0.55, 1.6, 1.6, -0.6, -0.6],
    )
    tilt = (reference - 0.5) * 0.08
    gravity = np.column_stack((np.sin(tilt), np.zeros_like(tilt), np.cos(tilt)))
    disturbance = 0.07 * np.sin(2 * np.pi * 0.23 * time) + 0.03 * np.cos(0.7 * time)
    actual = unit(np.array([0.75, 0.25, 1.0]))
    wrong = unit(np.array([0.4, -0.8, 1.0]))
    observed = gravity + disturbance[:, None] * actual
    tangent = gravity + disturbance[:, None] * np.array([1.0, 0.0, 0.0])
    result = {}
    for label, inputs, axis, strength in (
        ("clean", gravity, actual, 1.0),
        ("unchanged", observed, actual, 0.0),
        ("known direction", observed, actual, 1.0),
        ("incorrect direction", observed, wrong, 1.0),
        ("pure tangential motion unchanged", tangent, actual, 0.0),
        ("pure tangential motion corrected", tangent, actual, 1.0),
    ):
        cleaned = remove_direction(inputs, axis, 1.0, strength)
        applied = 0.5 + np.arctan2(cleaned[:, 0], cleaned[:, 2]) / 0.08
        error = np.abs(applied - reference)
        result[label] = {
            "mae": float(np.mean(error)),
            "high_hold_mae": float(np.mean(error[(time >= 5) & (time < 8)])),
            "low_hold_mae": float(np.mean(error[(time >= 13) & (time < 16)])),
            "late_high_level": float(np.median(applied[(time >= 33) & (time < 38)])),
            "late_low_level": float(np.median(applied[(time >= 52) & (time < 57)])),
        }
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    diagnostics = []
    with threadpool_limits(1):
        controls = {
            f"Original {key[:3]}, gain {gain}": ("original", 0, key[:3], gain, "fixed")
            for key, gain in product(FIXED_CENTER_RECIPES, GAINS)
        }
        existing = pilot_screen(
            args.data,
            args.replay,
            partial(bank, fits=(), information=diagnostics),
            controls,
            with_raw=True,
        )
        variants = pilot_screen(
            args.data,
            args.replay,
            partial(bank, fits=FITS, information=diagnostics),
            {
                f"Between packets {key[:3]}, gain {gain}": (
                    "between packets",
                    1.0,
                    key[:3],
                    gain,
                    "fixed",
                )
                for key, gain in product(FIXED_CENTER_RECIPES, GAINS)
            },
            with_raw=True,
        )
    report = {
        "setup_diagnostics": diagnostics,
        "controls": existing,
        "corrections": variants,
        "engineering": engineering_check(),
    }
    print(json.dumps(report, indent=2, allow_nan=False))
