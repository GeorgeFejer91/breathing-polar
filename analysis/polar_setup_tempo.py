"""Fit finite Polar tilt-history taps on the original and time-resampled setup breaths."""

import numpy as np
from polar_repeat_setup import DELAYS, HZ, lag_deltas

PARENT = "rest-adjusted tilt, paced midpoint"
SPEED = "two additional setup speeds"
HOLD = "four added setup pauses"
BOTH = "additional speeds and pauses"
METHODS = (PARENT, SPEED, HOLD, BOTH)


def normal_center_shift(levels, cue):
    """Return one additive display offset from two normal breaths and their zero-centered cue."""

    def endpoints(values):
        samples = np.asarray(values, dtype=float)
        if samples.shape != (20 * HZ,) or not np.isfinite(samples).all():
            raise ValueError("Both normal setup breaths require 200 finite 10 Hz ticks")
        # Weight both cycles equally, averaging each one's P10 and P90 in display units.
        return np.quantile(samples.reshape(2, 10 * HZ), (0.10, 0.90), axis=1)

    low, high = endpoints(levels)
    if np.any(high <= low):
        raise ValueError(
            "Both normal setup breaths require a positive measured P90-P10 span"
        )
    shift = float(0.5 + endpoints(cue).mean() - (low.mean() + high.mean()) / 2)
    if not np.isfinite(shift):
        raise ValueError("Normal setup did not give a finite midpoint offset")
    return 0.0 if abs(shift) <= 1e-12 else shift


def training_view(samples, cue, direction):
    """Drop the common history warm-up, then give one whole setup view one unit of weight."""
    skip = max(DELAYS)
    history = lag_deltas(samples)[skip:]
    residual = (cue - samples @ direction)[skip:]
    history -= history.mean(axis=0)
    residual -= residual.mean()
    return history.T @ history / len(history), history.T @ residual / len(history)


def tempo_fits(samples, cue, direction):
    if samples.shape != (20 * HZ, 2) or cue.shape != (20 * HZ,):
        raise ValueError("Expected the two complete 10 Hz setup breaths")
    ticks = np.arange(len(cue))
    views = [training_view(samples, cue, direction)]
    for speed in (2 / 3, 3 / 2):
        indices = np.arange(0, len(cue) - 1 + 1e-8, speed)
        tilt = np.column_stack([np.interp(indices, ticks, v) for v in samples.T])
        views.append(training_view(tilt, np.interp(indices, ticks, cue), direction))
    repeats = np.ones(len(cue), dtype=int)
    for cycle in np.array_split(ticks, 2):
        extrema = [cycle[np.argmax(cue[cycle])], cycle[np.argmin(cue[cycle])]]
        repeats[extrema] += 4 * HZ
    views.append(
        training_view(
            np.repeat(samples, repeats, axis=0), np.repeat(cue, repeats), direction
        )
    )
    fits = {}
    for name, indices in (
        (PARENT, (0,)),
        (SPEED, (0, 1, 2)),
        (HOLD, (0, 3)),
        (BOTH, (0, 1, 2, 3)),
    ):
        cov = sum(views[i][0] for i in indices) / len(indices)
        rhs = sum(views[i][1] for i in indices) / len(indices)
        ridge = max(1e-10 / (len(samples) - max(DELAYS)), 0.03 * np.trace(cov))
        fits[name] = np.linalg.solve(cov + ridge * np.eye(len(rhs)), rhs)
    return fits
