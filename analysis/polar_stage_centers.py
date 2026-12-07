"""Freeze a Polar tilt axis using range, relaxed and paced setup positions."""

import csv
import json

import numpy as np
from polar_gravity_correction import remove_direction
from polar_repeat_setup import (
    DELAYS,
    HZ,
    MAX_AGE,
    SMOOTH_S,
    RepeatSetupTracker,
    corrections,
    lag_deltas,
    smooth_rows,
    two_cycle_scale,
    unit,
)
from polar_setup_tempo import HOLD, tempo_fits

STAGE_LEVELS = ("polar_stage_range", "polar_stage_cue")
PAUSE_LEVELS = ("polar_stage_cue", "polar_stage_pause")
NORMAL_LEVELS = ("polar_stage_pause", "polar_stage_normal_center")
HOLD_STABLE_LEVELS = (NORMAL_LEVELS[1], "polar_hold_stable")
HOLD_RADIUS = 0.05  # setup spans either side of the current packet's static position


def pre_baseline_period(folder):
    """Put the two relaxation marker times on the common corrected recording clock."""
    from reconstruct_pilot_feedback import correct_clock, read_clock_offsets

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


def components(geometry, packet, xyz, clock):
    """Project causal packet means and available finite differences on each uninterrupted run."""
    if not np.allclose(np.diff(clock), 1 / HZ, rtol=0, atol=1e-6):
        raise ValueError("Expected regular 10 Hz inference ticks")
    latest = np.searchsorted(packet, clock, side="right") - 1
    fresh = (latest >= 0) & (clock - packet[np.maximum(latest, 0)] <= MAX_AGE)
    edges = np.flatnonzero(np.diff(np.r_[False, fresh, False]))
    points = np.full((len(clock), 2), np.nan)
    history = np.full((len(clock), 2 * len(DELAYS)), np.nan)
    for begin, end in zip(edges[::2], edges[1::2], strict=True):
        part = slice(begin, end)
        body = remove_direction(xyz[latest[part]], geometry.axis, geometry.radius, 1)
        tilt = unit(smooth_rows(body)) @ geometry.tangent
        points[part] = (tilt - geometry.center) / geometry.scale
        history[part] = lag_deltas(points[part])
    return points, history


class StageCenterTracker(RepeatSetupTracker):
    """One frozen fit. Each step retains one smoothed XYZ vector and at most 21 tilt points."""

    LEVEL_KEYS = STAGE_LEVELS

    @classmethod
    def fit(cls, packet, xyz, range_setup, clock, rest_period, cue_start):
        start, end = rest_period
        if (
            not np.isfinite([start, end, cue_start]).all()
            or not start < end <= cue_start
        ):
            raise ValueError("The marked relaxation must precede the paced setup")
        if np.shape(range_setup) != (30 * HZ, 3):
            raise ValueError("Expected thirty seconds of 10 Hz Polar range samples")
        # The fit and all retained state stop before the first tracking tick.
        before = np.asarray(packet) < cue_start + 20
        packet, xyz = np.asarray(packet)[before], np.asarray(xyz)[before]
        clock = np.asarray(clock)[np.asarray(clock) < cue_start + 20]
        tracker = super().fit(packet, xyz, range_setup, clock, cue_start)
        points, history = components(tracker, packet, xyz, clock)
        body = smooth_rows(
            remove_direction(range_setup, tracker.axis, tracker.radius, 1)
        )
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
        tracker.direction = np.array([1.0, sideways])
        expected = 0.25 * np.sin(2 * np.pi * 0.1 * (clock[cued] - cue_start))
        tracker._fit_timing(setup, history[cued], expected)
        range_levels = range_points @ tracker.direction + lag_deltas(range_points) @ tracker.coefficients
        tracker.range_center = float(np.mean(np.quantile(range_levels, (0.05, 0.95))))
        tracker.stage_centers = centers
        return tracker

    def _fit_timing(self, setup, history, expected):
        settled = slice(max(DELAYS), None)
        direct = setup @ self.direction
        self.coefficients = corrections(history[settled], expected[settled], direct[settled], 0.03)
        self.gain, self.cue_center = two_cycle_scale(direct + history @ self.coefficients, expected)

    def _levels(self, values):
        if self.gain is None:
            missing = np.full_like(values, np.nan, dtype=float)
            return missing, missing
        return 0.5 + self.gain * (values - self.range_center), 0.5 + self.gain * (
            values - self.cue_center
        )

    def _selected_levels(self, point, motion):
        return self._levels(point @ self.direction + motion)

    def parameters(self):
        return {
            "hz": HZ,
            "smoothing_seconds": SMOOTH_S,
            "max_packet_age_seconds": MAX_AGE,
            "radius_g": self.radius,
            "nuisance_axis": self.axis.tolist(),
            "tangent": self.tangent.tolist(),
            "center": self.center.tolist(),
            "scale": float(self.scale),
            "stage_center_positions": dict(
                zip(
                    ("range", "rest", "paced"), self.stage_centers.tolist(), strict=True
                )
            ),
            "sideways_weight": float(self.direction[1]),
            "lag_ticks": list(DELAYS),
            "coefficients": self.coefficients.tolist(),
            "gain": self.gain,
            "range_center": self.range_center,
            "cue_center": self.cue_center,
        }


def stage_center_readouts(packet, xyz, range_setup, clock, rest_period, cue_start):
    """Accelerated archive replay of the two frozen origins on the original inference ticks."""
    tracker = StageCenterTracker.fit(
        packet, xyz, range_setup, clock, rest_period, cue_start
    )
    points, history = components(tracker, packet, xyz, clock)
    levels = points @ tracker.direction + history @ tracker.coefficients
    levels[clock < cue_start + 20] = np.nan
    return tracker._levels(levels)


class PauseSetupTracker(StageCenterTracker):
    """Track ordinary and pause-trained lag corrections on the same bounded tilt history."""

    LEVEL_KEYS = PAUSE_LEVELS

    def _fit_timing(self, setup, history, expected):
        super()._fit_timing(setup, history, expected)
        if self.gain is None or not np.isfinite(self.gain) or self.gain <= 0:
            raise ValueError("The paced setup did not resolve a positive rest-adjusted gain")
        self.pause_taps = tempo_fits(setup, expected, self.direction)[HOLD]
        measured = setup @ self.direction + history @ self.pause_taps
        self.pause_gain, self.pause_center = two_cycle_scale(measured, expected)
        if self.pause_gain is None or not np.isfinite(self.pause_gain) or self.pause_gain <= 0:
            raise ValueError("The paced setup did not resolve a positive pause-trained gain")

    def _selected_levels(self, point, motion, pause_motion=0.0):
        # A marked static posture is evaluated with both history corrections at zero.
        direct = point @ self.direction
        return (0.5 + self.gain * (direct + motion - self.cue_center),
                0.5 + self.pause_gain * (direct + pause_motion - self.pause_center))

    def step(self, xyz_g):
        point, motion = self.step_components(xyz_g)
        recent = self._recent
        if not recent:
            return np.nan, np.nan
        prior = np.array([recent[max(0, len(recent) - lag - 1)] for lag in DELAYS])
        pause_motion = (prior - point).ravel() @ self.pause_taps
        return self._selected_levels(point, motion, pause_motion)

    def parameters(self):
        return {**super().parameters(), "pause_coefficients": self.pause_taps.tolist(),
                "pause_gain": self.pause_gain, "pause_center": self.pause_center,
                "added_pause_seconds": 4, "added_pause_count": 4}


def pause_setup_readout(packet, xyz, range_setup, clock, rest_period, cue_start):
    """Accelerated, causal archive replay of only the pause-trained level."""
    tracker = PauseSetupTracker.fit(packet, xyz, range_setup, clock, rest_period, cue_start)
    points, history = components(tracker, packet, xyz, clock)
    raw = points @ tracker.direction + history @ tracker.pause_taps
    return np.where(clock >= cue_start + 20, 0.5 + tracker.pause_gain * (raw - tracker.pause_center), np.nan)


class NormalCenterTracker(PauseSetupTracker):
    """Keep the original pause-trained estimate and its fixed normal-breath height shift."""

    LEVEL_KEYS = NORMAL_LEVELS
    normal_shift = np.nan

    def _selected_levels(self, point, motion, pause_motion=0.0):
        _, parent = super()._selected_levels(point, motion, pause_motion)
        return parent, parent + self.normal_shift

    def parameters(self):
        return {**super().parameters(), "normal_output_shift": float(self.normal_shift)}


def packet_static_level(tracker, xyz):
    """Settled normal-midpoint level if fresh packet means keep this XYZ, in g."""
    if xyz is None:
        return np.nan
    xyz = np.asarray(xyz, dtype=float)
    if xyz.shape[-1:] != (3,):
        raise ValueError("Expected three acceleration coordinates per packet")
    xyz = np.where(np.isfinite(xyz), xyz, np.nan)
    corrected = remove_direction(xyz, tracker.axis, tracker.radius, 1)
    point = (unit(corrected) @ tracker.tangent - tracker.center) / tracker.scale
    direct = point @ tracker.direction
    return 0.5 + tracker.pause_gain * (direct - tracker.pause_center) + tracker.normal_shift


def limit_timing_to_packet(level, static):
    """Limit departure from the current packet's static level, in fixed setup spans."""
    level, static = np.broadcast_arrays(
        np.asarray(level, dtype=float), np.asarray(static, dtype=float)
    )
    valid = np.isfinite(level) & np.isfinite(static)
    residual = np.subtract(level, static, where=valid, out=np.full(level.shape, np.nan))
    return static + np.clip(residual, -HOLD_RADIUS, HOLD_RADIUS)
