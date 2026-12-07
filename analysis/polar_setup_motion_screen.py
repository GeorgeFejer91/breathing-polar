"""Exploratory post-setup readouts for the two-breath replay benchmark."""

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
from polar_signal_processing import trailing_mean
from scipy.signal import lfilter
from scipy.spatial.distance import cdist

PACKET_SAMPLES = 36


def level_from_setup(values, setup, expected):
    gain, center = two_cycle_scale(values[setup], expected)
    if gain is None:
        return np.full_like(values, np.nan)
    return 0.5 + gain * (values - center)


def motion_kernel(x, centers, width):
    # Multiplication by the motion inner product enforces exactly zero at rest.
    return (x @ centers.T) * np.exp(-cdist(x, centers, "sqeuclidean") / (2 * width**2))


def fit_motion_kernel(history, training, residual, width, penalty):
    scale = np.sqrt(np.mean(np.sum(history[training] ** 2, axis=1)))
    if scale < 1e-8:
        return None
    normalized = history / scale
    centers = normalized[training]
    gram = motion_kernel(centers, centers, width)
    gram += penalty * np.trace(gram) * np.eye(len(gram))
    # An unpenalized intercept absorbs the arbitrary setup midpoint. Only the
    # motion-dependent part changes tracking. The final anchors set the midpoint.
    fits = np.linalg.solve(gram, np.column_stack((residual, np.ones(len(residual)))))
    weights = fits[:, 0] - fits[:, 1] * fits[:, 0].sum() / fits[:, 1].sum()
    return scale, centers, weights


def nonlinear_adjustment(history, training, residual, width=1.0, penalty=0.03):
    fit = fit_motion_kernel(history, training, residual, width, penalty)
    if fit is None:
        return np.zeros(len(history))
    scale, centers, weights = fit
    normalized = history / scale
    return np.concatenate(
        [
            motion_kernel(normalized[i : i + 1024], centers, width) @ weights
            for i in range(0, len(normalized), 1024)
        ]
    )


def native_history(packet, raw, rate, clock, tracker):
    """Use only the current completed packet and prior packets on each inference tick."""
    if rate <= 0 or raw.shape != (len(packet) * PACKET_SAMPLES, 3):
        raise ValueError(
            "Expected complete ordered native XYZ batches and a positive sample rate"
        )
    available = np.searchsorted(packet, clock, side="right") - 1
    latest_packet = np.maximum(0, available)
    latest_row = (latest_packet + 1) * PACKET_SAMPLES - 1
    starts = np.r_[0, np.flatnonzero(np.diff(packet) > MAX_AGE) + 1]
    segment_starts = starts[np.searchsorted(starts, latest_packet, side="right") - 1]
    points = np.empty((len(raw), 2))
    alpha = -np.expm1(-1 / (rate * SMOOTH_S))
    for start, stop in zip(starts, np.r_[starts[1:], len(packet)], strict=True):
        part = slice(start * PACKET_SAMPLES, stop * PACKET_SAMPLES)
        means = trailing_mean(raw[part] / 1000, max(1, round(0.12 * rate)))
        xyz = remove_direction(means, tracker.axis, tracker.radius, 1)
        filtered = xyz[0] + lfilter([alpha], [1, alpha - 1], xyz - xyz[0], axis=0)
        points[part] = (
            unit(filtered) @ tracker.tangent - tracker.center
        ) / tracker.scale
    age = clock - packet[latest_packet]
    delay = np.array(DELAYS) / HZ
    rows_back = np.maximum(0, np.rint((delay - age[:, None]) * rate)).astype(int)
    taps = np.maximum(
        latest_row[:, None] - rows_back, segment_starts[:, None] * PACKET_SAMPLES
    )
    current = points[latest_row]
    current[(available < 0) | (age > MAX_AGE)] = np.nan
    return current, (points[taps] - current[:, None]).reshape(len(clock), -1)


def alternatives(packet, xyz, anchors, clock, start, raw, rate, *, tracker=None):
    """Read only frozen setup geometry from the optional pre-fitted tracker."""
    from benchmark_polar_only import packet_grid, spans

    if tracker is None:
        tracker = RepeatSetupTracker.fit(
            packet, xyz, anchors, clock, start, projection_matched=True
        )
    mapping = tracker.projection_matched_parameters()
    direction = np.array([1.0, mapping["sideways_weight"]])
    grid, fresh, _ = packet_grid(packet, xyz, clock)
    points = np.full((len(grid), 2), np.nan)
    history = np.full((len(grid), 2 * len(DELAYS)), np.nan)
    for part in spans(fresh):
        filtered = smooth_rows(
            remove_direction(grid[part], tracker.axis, tracker.radius, 1)
        )
        points[part] = (
            unit(filtered) @ tracker.tangent - tracker.center
        ) / tracker.scale
        history[part] = lag_deltas(points[part])
    setup = (clock >= start) & (clock < start + 20)
    cue = 0.25 * np.sin(2 * np.pi * 0.1 * (clock[setup] - start))
    fit = np.flatnonzero(setup)[max(DELAYS) :]
    training_cue = cue[max(DELAYS) :]
    baseline = points @ direction + history @ np.asarray(mapping["coefficients"])
    residual = training_cue - baseline[fit]
    curves = {}
    for width, penalty in (
        (1.0, 0.03),
        (0.5, 0.03),
        (2.0, 0.03),
        (1.0, 0.01),
        (1.0, 0.1),
    ):
        adj = nonlinear_adjustment(history, fit, residual, width, penalty)
        label = f"localized motion {width:g}/{penalty:g}"
        curves[label] = level_from_setup(baseline + adj, setup, cue)
    current, native = native_history(packet, raw, rate, clock, tracker)
    static = current @ direction
    beta = corrections(native[fit], training_cue, static[fit], 0.03)
    native_level = static + native @ beta
    curves["completed-packet history"] = level_from_setup(native_level, setup, cue)
    original_gain = mapping["gain"]
    curves["completed-packet history, original scale"] = (
        np.full_like(native_level, np.nan)
        if original_gain is None
        else 0.5 + original_gain * (native_level - mapping["center"])
    )
    for wave in curves.values():
        wave[~fresh | (clock < start + 20)] = np.nan
    return curves
