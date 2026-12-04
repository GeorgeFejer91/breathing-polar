# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Score low-lag, steady-level tracking on native timestamps and quiet hold windows."""

import argparse
import json
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from benchmark_polar_only import HZ, MAX_AGE, packet_grid, unit
from benchmark_volitional_feedback import ROOT, pilot_screen
from benchmark_volitional_posture import SCALE_PADDING, posture_weight, setup_tangent
from numpy.lib.stride_tricks import sliding_window_view
from polar_signal_processing import ema
from reconstruct_pilot_feedback import previous_indices
from threadpoolctl import threadpool_limits

HISTORIES = (0.9, 1.6, 2.4)
ADVANCES = (0.0, 0.35, 0.70, 1.05)
GAINS = (0.8, 1.2, 1.6)


def packet_history(stamps, count):
    i = np.arange(len(stamps))
    first = np.maximum.accumulate(
        np.where(np.r_[True, np.diff(stamps) > MAX_AGE], i, 0)
    )
    recent_indices = i[:, None] - np.arange(count)
    observed = recent_indices >= first[:, None]
    return np.maximum(first[:, None], recent_indices), observed


def slopes(stamps, values, count, bound):
    """Fit recent distinct samples, restarting after missing observations."""
    ix, observed = packet_history(stamps, count)
    ages = stamps[ix] - stamps[:, None]
    average_age = (ages * observed).sum(axis=1) / observed.sum(axis=1)
    ages = np.where(observed, ages - average_age[:, None], 0)
    differences = values[ix] - values[:, None]
    variance = (ages**2).sum(axis=1)
    slope = (ages * differences).sum(axis=1) / np.maximum(variance, 1e-12)
    if bound:
        previous = ix[:, 1]
        recent = (values - values[previous]) / np.maximum(
            stamps - stamps[previous], 1e-12
        )
        # Reduce the timing correction when the most recent movement slows or reverses.
        slope = np.sign(slope) * np.clip(recent * np.sign(slope), 0.0, np.abs(slope))
    return slope


def adaptive_level(stamps, values, count, motion_scale):
    """Blend the recent median with the newest sample as movement quickens."""
    ix, observed = packet_history(stamps, count)
    center = np.nanmedian(np.where(observed, values[ix], np.nan), axis=1)
    if motion_scale is None:
        return center
    speed = np.abs(slopes(stamps, values, count, True))
    weight = speed / (speed + motion_scale)
    return center + weight * (values - center)


def forecast(stamps, values, velocity, time, advance):
    """Apply a timing correction only. The level remains the measured input plus a slope term."""
    emitted = previous_indices(stamps, time)
    previous = np.maximum(emitted, 0)
    age = time - stamps[previous]
    fresh = (emitted >= 0) & (age <= MAX_AGE)
    wave = values[previous].copy()
    if advance is not None:
        wave += (age + advance) * velocity[previous]
    return np.where(fresh, wave, np.nan)


def packet_geometry(packet, xyz, setup, windows, time):
    grid, fresh, _ = packet_grid(packet, xyz, time)
    elapsed = time - windows[0][-2]
    cued = (elapsed >= 0) & (elapsed < 20) & fresh
    phase = np.sin(2 * np.pi * 0.1 * elapsed[cued])
    setup_axes = unit(ema(setup[30], 0.12))
    tangent = setup_tangent(setup_axes, unit(grid[cued]), phase)
    anchors = setup_axes @ tangent
    center = np.median(anchors, axis=0)
    span = max(0.002, SCALE_PADDING * np.ptp(np.quantile(anchors[:, 0], [0.05, 0.95])))
    rest = np.median(anchors.reshape(-1, 5 * HZ, 2), axis=1)
    points = (unit(xyz) @ tangent - center) / span
    return points, rest


def trend_bank(packet, xyz, setup, windows, time):
    points, rest = packet_geometry(packet, xyz, setup, windows, time)
    output = {}
    for shrink in (None, 0.20):
        position = points @ posture_weight(rest, shrink)
        for gain in GAINS:
            output[None, None, None, shrink, gain, "fixed"] = 0.5 + gain * forecast(
                packet, position, None, time, None
            )
        for duration, bound in product(HISTORIES, (False, True)):
            count = 1 + round(duration / 0.36)
            velocity = slopes(packet, position, count, bound)
            for lead, gain in product(ADVANCES, GAINS):
                output[duration, lead, bound, shrink, gain, "fixed"] = (
                    0.5 + gain * forecast(packet, position, velocity, time, lead)
                )
        for duration, motion_scale in product(HISTORIES, (None, 0.10, 0.30)):
            count = 1 + round(duration / 0.36)
            level = adaptive_level(packet, position, count, motion_scale)
            held = forecast(packet, level, None, time, None)
            for gain in GAINS:
                output[
                    duration, "adaptive median", motion_scale, shrink, gain, "fixed"
                ] = 0.5 + gain * held
    return output


def synthetic_hold_check():
    time = np.arange(600) / HZ
    nominal = np.arange(0, time[-1], 0.36)
    packet = nominal + 0.04 * np.sin(np.arange(len(nominal)))
    signal = np.interp(
        packet,
        [0, 4, 8, 12, 16, 20, 24, 26, 30, 32, 36, 45, 50, 60],
        [
            0,
            1.32,
            1.32,
            -0.32,
            -0.32,
            0.83,
            0.83,
            0.28,
            0.28,
            0.55,
            0.55,
            0.55,
            -0.45,
            -0.45,
        ],
    )
    results = {}
    for label, bound in (("plain", False), ("bounded_slope", True)):
        velocity = slopes(packet, signal, 8, bound)
        wave = forecast(packet, signal, velocity, time, 0.70)
        result = {}
        for name, begin, end, chosen in (
            ("four_second_high", 4, 8, 1.32),
            ("four_second_low", 12, 16, -0.32),
            ("four_second_mid", 32, 36, 0.55),
            ("long_low", 50, 59, -0.45),
        ):
            hold = wave[(time >= begin + 0.8) & (time < end)]
            result[name] = {
                "median_level": float(np.median(hold)),
                "maximum_absolute_error_after_0.8s": float(
                    np.max(np.abs(hold - chosen))
                ),
            }
        results[label] = result
    return results


def calibration_span(time, values):
    stop = time[0] + 20
    return np.ptp(np.quantile(values[time < stop], [0.05, 0.95]))


def external_holds(path):
    """Score quiet chest-level windows from the raw strain gauge on two other sensors."""
    detail = {}
    with ZipFile(path) as archive:
        for sensor, rate in (("inode_acc", 25), ("wit_motion_acc", 10)):
            spans_by_model = {
                "reference": [],
                "held_sample": [],
                "plain": [],
                "bounded_slope": [],
                "adaptive_median": [],
                "median": [],
            }
            by_task = {}
            for condition in (
                "exhale_pause",
                "exhale_stop",
                "inhale_pause",
                "inhale_stop",
            ):
                path_prefix = f"data/tens/synchronous_with_{sensor}"
                with archive.open(f"data/{sensor}/raw/acc_{condition}.csv") as member:
                    stamp, input_scalar = np.loadtxt(
                        member, delimiter=",", skiprows=1, unpack=True
                    )
                with archive.open(f"{path_prefix}/raw/tens_{condition}.csv") as member:
                    reference_stamp, gauge = np.loadtxt(
                        member, delimiter=",", skiprows=1, unpack=True
                    )
                value = input_scalar / calibration_span(stamp, input_scalar)
                time = np.arange(20, min(stamp[-1], reference_stamp[-1]), 1 / HZ)
                reference = np.interp(time, reference_stamp, gauge) / calibration_span(
                    reference_stamp, gauge
                )
                waves = {"held_sample": forecast(stamp, value, None, time, None)}
                adaptive = adaptive_level(stamp, value, 1 + round(0.90 * rate), 0.30)
                waves["adaptive_median"] = forecast(stamp, adaptive, None, time, None)
                median = adaptive_level(stamp, value, 1 + round(0.90 * rate), None)
                waves["median"] = forecast(stamp, median, None, time, None)
                for label, bound in (("plain", False), ("bounded_slope", True)):
                    velocity = slopes(stamp, value, 1 + round(2.4 * rate), bound)
                    waves[label] = forecast(stamp, value, velocity, time, 0.70)
                width = 4 * HZ + 1
                windows = sliding_window_view(reference, width)
                reference_range = np.ptp(
                    np.quantile(windows, [0.05, 0.95], axis=1), axis=0
                )
                end = 0
                count = 0
                for start in np.flatnonzero(reference_range <= 0.10):
                    window = slice(start, start + width)
                    if (
                        start < end
                        or not np.isfinite(waves["held_sample"][window]).all()
                    ):
                        continue
                    count += 1
                    end = window.stop
                    spans_by_model["reference"].append(reference_range[start])
                    for label, wave in waves.items():
                        spans_by_model[label].append(
                            np.ptp(np.quantile(wave[window], [0.05, 0.95]))
                        )
                by_task[condition] = count
            detail[sensor] = {
                "quiet_4s_windows_by_task": by_task,
                "median_motion_range": {
                    label: float(np.median(values))
                    for label, values in spans_by_model.items()
                },
                "90th_percentile_motion_range": {
                    label: float(np.quantile(values, 0.90))
                    for label, values in spans_by_model.items()
                },
            }
    return detail


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    cli.add_argument("--external-holds", type=Path)
    args = cli.parse_args()
    with threadpool_limits(1):
        result = {
            "polar": pilot_screen(
                args.data,
                args.replay,
                candidate_bank=trend_bank,
                comparisons={
                    "native packet sample hold": (None, None, None, None, 1.2, "fixed"),
                    "plain projection for matched hold test": (
                        2.4,
                        0.70,
                        False,
                        None,
                        1.2,
                        "fixed",
                    ),
                    "bounded slope for matched hold test": (
                        2.4,
                        0.70,
                        True,
                        None,
                        1.2,
                        "fixed",
                    ),
                    "adaptive median for matched hold test": (
                        0.9,
                        "adaptive median",
                        0.30,
                        None,
                        1.2,
                        "fixed",
                    ),
                    "trailing median for matched hold test": (0.9, "adaptive median", None, None, 1.2, "fixed"),
                },
            ),
            "simulation": synthetic_hold_check(),
        }
        if args.external_holds:
            result["external_holds"] = external_holds(args.external_holds)
        print(json.dumps(result, indent=2, allow_nan=False))
