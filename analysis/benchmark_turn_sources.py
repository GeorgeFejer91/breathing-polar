# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Diagnose extra Polar peaks on the original pilots' marked final rest intervals."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
from benchmark_pilot_baselines import prepare_baselines
from benchmark_polar_only import packet_grid
from benchmark_uncued_breaths import (
    cycle_scores,
    event_scores,
    ordered_pairs,
    robust_span,
    turns,
)
from polar_repeat_setup import HZ, MAX_AGE, RepeatSetupTracker, output_level
from polar_signal_processing import ema, trailing_mean
from reconstruct_pilot_feedback import PACKET_SAMPLES, ROOT, read_recording
from scipy.ndimage import gaussian_filter1d
from threadpoolctl import threadpool_limits


def ideal_rows(packet, rows, rate):
    """Assume rows were available individually between consecutive observed packet ends."""
    starts = np.r_[packet[0] - PACKET_SAMPLES / rate, packet[:-1]]
    widths = packet - starts
    if np.any((widths <= 0) | (widths > MAX_AGE)):
        raise ValueError(
            "The idealized row clock needs continuous, ordered native packets"
        )
    fractions = np.arange(1, PACKET_SAMPLES + 1) / PACKET_SAMPLES
    times = (starts[:, None] + widths[:, None] * fractions).ravel()
    return times, trailing_mean(rows, round(0.12 * rate))


def after_setup(timeline, rows_g, rate):
    cue = timeline.windows[0][-2]
    track = timeline.clock[timeline.clock >= cue + 20]
    time, means = timeline.packet, timeline.xyz
    fitted = RepeatSetupTracker.fit(
        time, means, timeline.range_setup, timeline.clock, cue, projection_matched=True
    )
    params = fitted.projection_matched_parameters()
    if params["gain"] is None:
        raise ValueError("The setup did not resolve a Polar gain")
    native_time, native_means = ideal_rows(time, rows_g, rate)
    whole = rows_g.reshape(len(time), PACKET_SAMPLES, 3).mean(axis=1)
    waves = {}
    for label, stamps, rows in (
        ("matched", time, means),
        ("whole_packet", time, whole),
        ("ideal_individual_rows", native_time, native_means),
    ):
        tracker = deepcopy(fitted)
        grid, valid, _ = packet_grid(stamps, rows, track)
        primary = np.empty(len(track))
        points = np.empty((len(track), 2))
        for i, current in enumerate(grid):
            points[i], _ = tracker.step_components(current if valid[i] else None)
            primary[i] = tracker.projection_matched_level()
        waves[label] = primary
        if label == "matched":
            gain, center = params["gain"], params["center"]
            static = output_level(points, 0.0, params["sideways_weight"], gain, center)
            front = output_level(points, 0.0, 0.0, gain, center)
            waves.update(
                static=static,
                history_only=primary - static,
                front_only=front,
                side_only=static - front,
            )
    return track, waves, native_time


def detected(wave, smooth):
    span = robust_span(wave, np.isfinite(wave))
    return turns(wave, [slice(0, len(wave))], 0.1 * span, smooth, 1.5)


def compare(time, belt, waves):
    """Keep the original belt turns and the same continuous finite window across all rows."""
    if (
        len(time) < 3
        or not np.allclose(np.diff(time), 1 / HZ)
        or not np.isfinite(belt).all()
        or not all(np.isfinite(w).all() for w in waves.values())
    ):
        raise ValueError("Expected complete shared 10 Hz final-rest coverage")
    hi, _, cycles = detected(belt, 0.15)
    windows = [slice(0, len(time))]
    primary = waves["matched"]
    base_peaks, _, _ = detected(primary, 0.15)
    matched = ordered_pairs(hi, base_peaks, time, 1.0)
    good = np.asarray(sorted(matched.values()), int)
    extra = np.setdiff1d(base_peaks, good)
    cases = [(key, w, 0.15) for key, w in waves.items()]
    for sigma in (0.75, 1.0):
        cases.append((f"offline_marks_{sigma:g}s", primary, sigma))
        filtered = gaussian_filter1d(primary, sigma * HZ)
        cases.append((f"offline_wave_{sigma:g}s", filtered, 0.15))
    methods = {}
    for key, wave, sigma in cases:
        peaks, _, _ = detected(wave, sigma)
        _, events = event_scores(hi, peaks, time, windows, 1.0)
        depth = cycle_scores(belt, wave, cycles, cycles)
        methods[key] = {
            "r": float(np.corrcoef(belt, wave)[0, 1])
            if min(np.ptp(wave), np.ptp(belt)) > 0
            else None,
            "rise_gain": depth["rise"]["median_signed_gain"],
            "fall_gain": depth["fall"]["median_signed_gain"],
            "peaks": events,
            "primary_extra_within_0.5s": len(ordered_pairs(extra, peaks, time, 0.5)),
        }
    return (
        {"ticks": len(time), "belt_cycles": len(cycles), "methods": methods},
        good,
        extra,
    )


def analyze(streams):
    timeline, belt = prepare_baselines(streams)
    _, raw_mg, rate = streams["Accelerometer"]
    rows = raw_mg / 1000
    track, waves, native_time = after_setup(timeline, rows, rate)
    start, stop = timeline.periods["post_baseline"]
    rest = (track >= start) & (track < stop)
    # Carry live filter state across the start marker on these continuous pilot recordings.
    primary = waves["matched"]
    if not np.isfinite(primary).all():
        raise ValueError(
            "Expected continuous post-setup input for the causal EMA control"
        )
    waves["causal_wave_0.6s"] = ema(primary, 0.6)
    ticks = track[rest]
    reference = belt[(timeline.clock >= start) & (timeline.clock < stop)]
    result, good, extra = compare(
        ticks - start, reference, {k: w[rest] for k, w in waves.items()}
    )
    packets = timeline.packet[(timeline.packet >= start) & (timeline.packet < stop)]
    result["packet_count"] = len(packets)
    result["packet_interval_05_50_95_s"] = np.quantile(
        np.diff(packets), [0.05, 0.5, 0.95]
    ).tolist()
    # These windows describe measured acceleration magnitude, not the cause of movement.
    radial = np.linalg.norm(rows, axis=1)
    for label, idx in (("matched", good), ("extra", extra)):
        ranges = []
        for tick in ticks[idx]:
            a, b = np.searchsorted(native_time, [tick - 0.5, tick + 0.5])
            if b > a:
                ranges.append(np.ptp(np.quantile(radial[a:b], [0.05, 0.95])))
        result[f"{label}_median_radial_span_g"] = (
            float(np.median(ranges)) if ranges else None
        )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    args = cli.parse_args()
    files = sorted(args.data.glob("*/metadata.json"))
    if len(files) != 2:
        raise ValueError("Expected both original Polar pilot exports")
    with threadpool_limits(1):
        pilots = {
            str(i): analyze(read_recording(f.parent)) for i, f in enumerate(files, 1)
        }
    settings = {
        "matched": "Live tracker with frozen Polar-only setup and the trailing 120 ms of each completed packet",
        "whole_packet": "Same packet availability and fitted tracker, mean of all 36 rows",
        "ideal_individual_rows": "Unattainable archived-stream sensitivity: uniformly spread each packet's rows between consecutive packet ends, use the trailing 120 ms before the tick. A future packet end is required.",
        "components": "Static is the frozen two-axis projection including center and gain. Front is its first coordinate with the same center and gain. Side and history are incremental contributions. History alone has zero steady response.",
        "markers": "Fixed Vernier peaks and troughs: 150 ms Gaussian sigma, prominence 10% of own 5th–95th percentile span, separation 1.5 s. Polar peaks use the same rule unless marked. One-to-one matches within 1 s. Positive timing error means Polar was later.",
        "gain": "Median signed Polar/belt rise or fall at the same Vernier turns in complete trough-to-trough cycles.",
        "smoothing": "Offline marks change only Polar marker sigma. Offline wave smooths the level symmetrically before the ordinary marker rule. Causal wave applies a 0.6 s EMA to the actual live output.",
        "radial_span": "Median 5th–95th percentile span of native acceleration magnitude over a 1 s window at originally matched or extra Polar peaks, on the idealized row clock.",
    }
    print(
        json.dumps({"settings": settings, "pilots": pilots}, indent=2, allow_nan=False)
    )
