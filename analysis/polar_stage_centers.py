"""Freeze a Polar tilt axis using range, relaxed and paced setup positions."""

import csv
import json

import numpy as np
from benchmark_depth_axis import components
from polar_gravity_correction import remove_direction
from polar_repeat_setup import (
    DELAYS,
    HZ,
    RepeatSetupTracker,
    corrections,
    lag_deltas,
    smooth_rows,
    two_cycle_scale,
    unit,
)
from reconstruct_pilot_feedback import correct_clock, read_clock_offsets


def pre_baseline_period(folder):
    """Put the two relaxation marker times on the common corrected recording clock."""
    meta = json.loads((folder / "metadata.json").read_bytes())
    streams = [s for s in meta["streams"] if s["header"]["type"] == ["markers"]]
    if len(streams) != 1:
        raise ValueError("Expected one markers stream")
    stream = streams[0]
    labels = ("pre_baseline_start", "pre_baseline_end")
    with (folder / stream["csv"]).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["lsl_timestamp_s", "channel_1"]:
            raise ValueError("Unexpected markers CSV header")
        found = [
            (r["channel_1"], float(r["lsl_timestamp_s"]))
            for r in reader
            if r["channel_1"] in labels
        ]
    if [name for name, _ in found] != list(labels):
        raise ValueError("Expected one ordered pair of pre-baseline markers")
    stamps = np.array([stamp for _, stamp in found])
    start, end = correct_clock(
        stamps, read_clock_offsets(folder)[stream["header"]["stream_id"]]
    )
    if not np.isfinite([start, end]).all() or end <= start:
        raise ValueError("Invalid pre-baseline marker times")
    return float(start), float(end)


def stage_center(points, seconds):
    """Median of the coordinate medians of complete ten-second setup blocks."""
    if len(points) < seconds * HZ or not np.isfinite(points[: seconds * HZ]).all():
        raise ValueError(f"Expected {seconds} continuous seconds of Polar setup")
    blocks = points[: seconds * HZ].reshape(seconds // 10, 10 * HZ, 2)
    return np.median(np.median(blocks, axis=1), axis=0)


def covariance(points):
    offsets = points - np.median(points, axis=0)
    return offsets.T @ offsets / len(points)


def stage_center_readouts(packet, xyz, range_setup, clock, rest_period, cue_start):
    """Return range- and cue-centered levels. Tracking consumes only fresh Polar samples.

    The three position centers come from the earlier 30 s Polar range capture,
    180 s of marked relaxation and two paced setup breaths. Positive gain and
    finite-history timing coefficients are shared by both outputs.
    """
    start, end = rest_period
    if not np.isfinite([start, end, cue_start]).all() or not start < end <= cue_start:
        raise ValueError("The marked relaxation must precede the paced setup")
    if np.shape(range_setup) != (30 * HZ, 3):
        raise ValueError("Expected thirty seconds of 10 Hz Polar range samples")
    tracker = RepeatSetupTracker.fit(packet, xyz, range_setup, clock, cue_start)
    points, history = components(tracker, packet, xyz, clock)
    body = smooth_rows(remove_direction(range_setup, tracker.axis, tracker.radius, 1))
    range_points = (unit(body) @ tracker.tangent - tracker.center) / tracker.scale

    rest = (clock >= start) & (clock < end)
    cued = (clock >= cue_start) & (clock < cue_start + 20)
    setup = points[cued]
    centers = np.stack(
        (
            stage_center(range_points, 30),
            stage_center(points[rest], 180),
            stage_center(setup, 20),
        )
    )
    first, second = np.split(setup, 2)
    # Equal weight for between-stage positions and between-cycle matched phases.
    scatter = (covariance(second - first) + covariance(centers)) / 2
    sideways = -scatter[0, 1] / max(1e-10, scatter[1, 1] + 0.03 * np.trace(scatter))
    direction = np.array([1.0, sideways])
    expected = 0.25 * np.sin(2 * np.pi * 0.1 * (clock[cued] - cue_start))
    settled = slice(max(DELAYS), None)
    direct = setup @ direction
    training = history[cued]
    taps = corrections(training[settled], expected[settled], direct[settled], 0.03)
    gain, cue_center = two_cycle_scale(direct + training @ taps, expected)
    if gain is None:
        return np.full(len(clock), np.nan), np.full(len(clock), np.nan)

    range_levels = range_points @ direction + lag_deltas(range_points) @ taps
    range_center = np.mean(np.quantile(range_levels, (0.05, 0.95)))
    levels = points @ direction + history @ taps
    levels[clock < cue_start + 20] = np.nan
    return 0.5 + gain * (levels - range_center), 0.5 + gain * (levels - cue_center)
