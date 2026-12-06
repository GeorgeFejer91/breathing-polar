"""Explicit rest and gain adjustments to the emitted NormalCenterTracker level."""

from copy import deepcopy

import numpy as np
from polar_pose_step import POSE_STEP_MODES
from polar_posture_correction import POSTURE_MODE
from polar_repeat_setup import HZ

REST_GAIN_LEVELS = ("polar_stage_normal_center", "polar_rest_gain")
REST_GAIN_MODES = ("rest_gain", "vibration", POSTURE_MODE, *POSE_STEP_MODES)
REST_GAIN_EPOCH = "polar_rest_gain_epoch"
REST_SECONDS = 10
QUANTILES = (0.1, 0.3, 0.5, 0.7, 0.9)


def cycle_height_adjustment(first, recent, tolerance):
    """Compare low–high–low landmarks on a fixed scale."""
    before, peak, after = np.subtract(first, recent)
    midpoint = float((before + 2 * peak + after) / 4)
    agrees = bool(max(before, peak, after) - min(before, peak, after) <= tolerance)
    return midpoint, agrees


def gain_curve(level, cue, *, affine=False):
    """Fit the archive's single-slope or five-quantile curve from two complete breaths."""
    data = np.asarray([level, cue], dtype=float)
    if data.shape != (2, 200) or not np.isfinite(data).all():
        raise ValueError("Expected two complete normal setup breaths at 10 Hz")
    x, y = np.quantile(data.reshape(2, 2, 100), QUANTILES, axis=2).mean(axis=2).T
    gap = np.diff(x)
    if min(gap) <= 1e-10:
        raise ValueError("Setup breaths did not separate the five measured heights")
    if affine:
        slope = float(np.clip(np.ptp(y) / np.ptp(x), 0.5, 2))
        return {"x": [float(x[2])], "y": [float(y[2])], "tail_slope": slope}
    heights = np.r_[0, np.cumsum(gap * np.clip(np.diff(y) / gap, 0.5, 2))]
    return {
        "x": x.tolist(),
        "y": (y[2] + heights - heights[2]).tolist(),
        "tail_slope": 1.0,
    }


def capture_levels(ticks, levels, start, stop, *, live_rest=False):
    """Keep actual timestamps and values for a complete half-open 10 Hz capture.

    Paced setup uses the scheduled inference grid. Rest can arrive on the live
    scheduler's actual clock. Allow half a tick of jitter, including at the edges,
    and at most one observation above or below the expected count. Never interpolate.
    """
    ticks, levels = np.asarray(ticks, dtype=float), np.asarray(levels, dtype=float)
    period = 1 / HZ
    if (
        ticks.ndim != 1
        or ticks.shape != levels.shape
        or len(ticks) < 2
        or not np.isfinite(ticks).all()
        or not np.isfinite(levels).all()
        or ticks[0] < start
        or ticks[-1] >= stop
    ):
        raise ValueError(
            "Expected complete, fresh 10 Hz Polar levels throughout the marked capture"
        )
    gaps = np.diff(ticks)
    if live_rest:
        edge = 1.5 * period
        regular = abs(len(ticks) - HZ * (stop - start)) <= 1 + 1e-7 and np.all(
            (gaps > period / 2) & (gaps < edge)
        )
    else:
        edge = period + 1e-7
        regular = np.allclose(gaps, period, rtol=0, atol=1e-7)
    if not regular or ticks[0] - start >= edge or stop - ticks[-1] > edge:
        raise ValueError("Missing or irregular 10 Hz ticks in the marked capture")
    return ticks, levels


class RestGainAdjustment:
    """Keep the original normal-midpoint level and apply A + gain * (level − recent).

    The caller advances its existing NormalCenterTracker and passes the emitted parent
    level, or a missing value when input is stale. Only explicitly marked captures
    update this state. Missing or pending captures leave the adjusted output blank.
    """

    def __init__(self):
        self._gain_fit = self._gain_setup = None
        self._first = self._recent = self._pending = None
        self._last_mark = -np.inf

    def fit_gain(self, ticks, parent_levels, cue_start):
        if self._gain_fit is not None:
            raise ValueError("The normal setup gain is already frozen")
        if (
            self._pending is not None
            or not np.isfinite(cue_start)
            or cue_start < self._last_mark
        ):
            raise ValueError("The gain setup must follow earlier completed marks")
        end = float(cue_start + 20)
        ticks, levels = capture_levels(ticks, parent_levels, cue_start, end)
        if len(levels) != 20 * HZ:
            raise ValueError("Both ten-second normal setup breaths are required")
        low, high = np.quantile(levels.reshape(2, 10 * HZ), (0.1, 0.9), axis=1)
        if np.any(high <= low):
            raise ValueError(
                "Both normal setup breaths must have a measured height change"
            )
        cue = 0.5 + 0.25 * np.sin(0.2 * np.pi * (ticks - cue_start))
        self._gain_fit = gain_curve(levels, cue, affine=True)
        self._gain_setup = [float(cue_start), end]
        self._last_mark = end
        return self._gain_fit["tail_slope"]

    def begin_rest(self, start):
        if self._pending is not None:
            raise ValueError("An explicit rest mark is already in progress")
        if not np.isfinite(start) or start < self._last_mark:
            raise ValueError("A rest mark must follow earlier completed marks")
        self._recent = None
        self._pending = self._last_mark = float(start)

    def finish_rest(self, ticks, parent_levels, observed_at, *, stop=None):
        """Commit a complete marked interval; a failed mark requires a new explicit start."""
        start = self._pending
        if start is None:
            raise ValueError("Begin the explicit rest before finishing it")
        self._pending = None
        if np.isfinite(observed_at):
            self._last_mark = max(self._last_mark, observed_at)
        stop = start + REST_SECONDS if stop is None else stop
        if (
            not np.isfinite([stop, observed_at]).all()
            or observed_at < stop
            or not 9.9 <= stop - start <= 10.1
        ):
            raise ValueError(
                "The full ten-second rest must finish before the adjustment is used"
            )
        ticks, levels = capture_levels(
            ticks, parent_levels, start, stop, live_rest=True
        )
        record = {
            "start_s": start,
            "stop_s": float(stop),
            "observed_at_s": float(observed_at),
            "ticks": len(levels),
            "first_tick_s": float(ticks[0]),
            "last_tick_s": float(ticks[-1]),
            "max_tick_gap_s": float(np.max(np.diff(ticks))),
            "median": float(np.median(levels)),
        }
        if self._first is None:
            self._first = record
        self._recent = record
        return record["median"]

    def levels(self, parent_level, tick):
        if (
            parent_level is None
            or tick is None
            or not np.isfinite([parent_level, tick]).all()
        ):
            return np.nan, np.nan
        level = float(parent_level)
        if self._gain_fit is None or self._recent is None or tick < self._last_mark:
            return level, np.nan
        return level, self._first["median"] + self._gain_fit["tail_slope"] * (
            level - self._recent["median"]
        )

    def parameters(self):
        return deepcopy(
            {
                "gain": self._gain_fit["tail_slope"]
                if self._gain_fit is not None
                else None,
                "gain_fit": self._gain_fit,
                "gain_setup": self._gain_setup,
                "first_rest": self._first,
                "recent_rest": self._recent,
                "pending_start_s": self._pending,
            }
        )
