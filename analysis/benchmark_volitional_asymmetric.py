# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare separate timing offsets for rising and falling measured tilt."""

import argparse
import json
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_polar_only import HZ, MAX_AGE, spans
from benchmark_volitional_feedback import ROOT, pilot_screen
from benchmark_volitional_packet_trend import packet_geometry, packet_history
from benchmark_volitional_posture import posture_bank, posture_weight
from reconstruct_pilot_feedback import previous_indices
from threadpoolctl import threadpool_limits

HORIZONS = (-0.35, 0.0, 0.35, 0.70)
FIXED_CENTER_RECIPES = (
    (0.12, 0.03, 0.15, 0.8, "fixed"),
    (0.65, 0.03, 0.03, 0.8, "fixed"),
)


def endpoint_curve(stamps, signal, count, degree):
    """A past-only, weighted local fit through the newest observed level."""
    history, usable = packet_history(stamps, count)
    elapsed = stamps[history] - stamps[:, None]
    weight = np.where(usable, np.exp(elapsed / 0.7), 0.0)
    delta = signal[history] - signal[:, None]
    first = (weight * elapsed**2).sum(axis=1)
    first_term = (weight * elapsed * delta).sum(axis=1)
    velocity = first_term / np.maximum(first, 1e-12)
    quadratic = np.zeros_like(velocity)
    if degree == 2:
        cross = (weight * elapsed**3).sum(axis=1)
        second = (weight * elapsed**4).sum(axis=1)
        second_term = (weight * elapsed**2 * delta).sum(axis=1)
        determinant = first * second - cross**2
        supported = determinant > 1e-10
        quadratic[supported] = (first * second_term - cross * first_term)[
            supported
        ] / determinant[supported]
        velocity[supported] = (second * first_term - cross * second_term)[
            supported
        ] / determinant[supported]
    previous = history[:, 1]
    newest = (signal - signal[previous]) / np.maximum(stamps - stamps[previous], 1e-12)
    return velocity, quadratic, newest


def direction_shift(stamps, measured, curve, time, horizons, *, include_age):
    """Apply a timing-only adjustment with support from the last observed change."""
    indexes = previous_indices(stamps, time)
    latest = np.maximum(0, indexes)
    age = time - stamps[latest]
    valid = (indexes >= 0) & (age <= MAX_AGE)
    velocity, quadratic, newest = (values[latest] for values in curve)
    horizon = np.where(newest >= 0, horizons[0], horizons[1])
    if include_age:
        horizon += age
    proposed = horizon * (velocity + quadratic * horizon)
    signed_motion = np.sign(newest)
    wanted = signed_motion * np.sign(horizon)
    supported = np.sign(velocity) == signed_motion
    correction = wanted * np.clip(
        wanted * proposed, 0, np.where(supported, np.abs(newest * horizon), 0)
    )
    return np.where(valid, measured[latest] + correction, np.nan)


def readout_bank(packet, xyz, setup, windows, time, *, asymmetric):
    geometries = []
    tilt, rest = packet_geometry(packet, xyz, setup, windows, time)
    for shrink in (None, 0.20):
        track = 0.5 + tilt @ posture_weight(rest, shrink)
        geometries.append(
            (f"native tilt {shrink}", [(packet, track, slice(None))], True)
        )
    fixed_center = posture_bank(packet, xyz, setup, windows, time, fixed_only=True)
    for key in FIXED_CENTER_RECIPES:
        track = fixed_center[key]
        segments = [
            (time[block], track[block], block) for block in spans(np.isfinite(track))
        ]
        geometries.append((f"fixed-center {key[:3]}", segments, False))
    leads = (
        list(product(HORIZONS, repeat=2)) if asymmetric else [(h, h) for h in HORIZONS]
    )
    if asymmetric:
        leads = [pair for pair in leads if pair[0] != pair[1]]
    result = {}
    for geometry, segments, native in geometries:
        # Two time spans and both local polynomial degrees share the same held level.
        for duration, degree in product((1.1, 1.8), (1, 2)):
            count = 1 + round(duration / 0.36 if native else duration * HZ)
            curves = [
                endpoint_curve(stamp, level, count, degree)
                for stamp, level, _ in segments
            ]
            for pair in leads:
                wave = np.full(len(time), np.nan)
                for (stamp, level, block), curve in zip(segments, curves, strict=True):
                    wave[block] = direction_shift(
                        stamp, level, curve, time[block], pair, include_age=native
                    )
                for gain in (0.8, 1.3):
                    result[geometry, duration, degree, pair, gain, "fixed"] = (
                        0.5 + gain * (wave - 0.5)
                    )
        if not asymmetric:
            baseline = np.full(len(time), np.nan)
            for stamps, level, block in segments:
                zero = (np.zeros(len(stamps)),) * 3
                baseline[block] = direction_shift(
                    stamps, level, zero, time[block], (0, 0), include_age=False
                )
            for gain in (0.8, 1.0, 1.3):
                result[geometry, "no timing change", gain, "fixed"] = 0.5 + gain * (
                    baseline - 0.5
                )
    return result


def engineered_latency(noise):
    time = np.arange(600) / HZ
    breaks = np.array([0, 4, 8, 12, 16, 18, 19, 21, 22, 27, 38, 42, 59])
    levels = np.array(
        [0.3, 1.4, 1.4, -0.3, -0.3, 0.65, 0.65, 0.2, 0.2, 1.6, 1.6, -0.5, -0.5]
    )
    reference = np.interp(time, breaks, levels)
    stamps = np.arange(0, 60, 0.36)
    delayed_time, delayed_levels = [], []
    for i, change in enumerate(np.diff(levels)):
        if change:
            delay = 0.70 if change > 0 else 0.35
            delayed_time.extend(breaks[i : i + 2] + delay)
            delayed_levels.extend(levels[i : i + 2])
    measured = np.interp(stamps, delayed_time, delayed_levels)
    measured += np.random.default_rng(42).normal(0, noise, len(stamps))
    report = {}
    for label, horizon in (
        ("current_packet", (0, 0)),
        ("shared", (0.35, 0.35)),
        ("separate", (0.70, 0.35)),
    ):
        curve = endpoint_curve(stamps, measured, 5, 2)
        actual = direction_shift(
            stamps,
            measured,
            curve,
            time,
            horizon,
            include_age=label != "current_packet",
        )
        transition = np.abs(np.diff(reference, prepend=reference[0])) > 1e-6
        report[label] = {
            "movement_mae": float(
                np.mean(np.abs(actual[transition] - reference[transition]))
            ),
            "high_hold_mae_after_one_second": float(
                np.mean(np.abs(actual[(time >= 5) & (time < 8)] - 1.4))
            ),
            "low_hold_mae_after_one_second": float(
                np.mean(np.abs(actual[(time >= 13) & (time < 16)] + 0.3))
            ),
            "last_high": float(np.median(actual[(time >= 31) & (time < 36)])),
            "last_low": float(np.median(actual[(time >= 46) & (time < 52)])),
        }
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        report = {
            "simulated": {
                "clean": engineered_latency(0),
                "noise_0p01": engineered_latency(0.01),
            }
        }
        for description, asymmetric in (
            ("shared_horizon", False),
            ("separate_horizons", True),
        ):
            comparisons = (
                None
                if asymmetric
                else {
                    f"Unmodified fixed-center {key[:3]}, gain {gain}": (
                        f"fixed-center {key[:3]}",
                        "no timing change",
                        gain,
                        "fixed",
                    )
                    for key, gain in product(FIXED_CENTER_RECIPES, (0.8, 1.0, 1.3))
                }
            )
            report[description] = pilot_screen(
                args.data,
                args.replay,
                partial(readout_bank, asymmetric=asymmetric),
                comparisons,
            )
        print(json.dumps(report, indent=2, allow_nan=False))
