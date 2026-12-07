"""Polar-only setup profiles shared by the benchmark and mock trials."""

from dataclasses import dataclass

import numpy as np

from polar_repeat_setup import HZ, repeated_cycle_tangent, unit


METHODS = (
    "original_vibration",
    "latest_span",
    "nearest_span",
    "median_span",
    "transport_original",
    "latest_geometry",
    "nearest_geometry",
    "latest_geometry_half",
    "consensus_direction",
    "consensus_direction_half",
    "consensus_relative",
)
NORMAL = ("normal", "normal_no_feedback")
SETUP_S = 20
MIN_TILT_SPAN = 0.0015
MIN_VIBRATION_SPAN = 0.075


@dataclass(frozen=True)
class Profile:
    trial: int
    completed: float
    pose: np.ndarray
    axis: np.ndarray
    tilt_span: float
    height_span: float

    def slope(self, transport_to=None):
        axis = (
            self.axis
            if transport_to is None
            else transported(self.axis, self.pose, transport_to)
        )
        return axis / self.tilt_span


def transported(tangent, origin, destination):
    """Rotate a tangent through the shortest rotation joining two rest poses."""
    denominator = 1 + origin @ destination
    if denominator <= 1e-8:
        return tangent  # The shortest path is ambiguous at the opposite pose.
    return tangent - (tangent @ destination) / denominator * (origin + destination)


def cycle_span(values):
    ends = np.quantile(values.reshape(2, 10 * HZ), (0.10, 0.90), axis=1)
    return float(np.ptp(ends.mean(axis=1)))


def fit_profile(trial, completed, rest, breathing, height, time):
    if (
        len(time) != SETUP_S * HZ
        or not np.isfinite(rest).all()
        or not np.isfinite(breathing).all()
        or not np.isfinite(height).all()
    ):
        return None
    pose = unit(np.median(rest, axis=0))
    median_phase = 2 * np.pi * 0.1 * time
    basis = repeated_cycle_tangent(
        pose[None, :], breathing, np.sin(median_phase), np.cos(median_phase)
    )
    axis = basis[:, 0]
    span = cycle_span(breathing @ axis)
    height_span = cycle_span(height)
    if span < MIN_TILT_SPAN or height_span < MIN_VIBRATION_SPAN:
        return None
    return Profile(trial, completed, pose, axis, span, height_span)


def select_profiles(profiles, target, rest_ends):
    available = [fit for fit in profiles if fit.completed <= rest_ends]
    if not available:
        return None
    latest = max(available, key=lambda fit: fit.completed)
    nearest = max(available, key=lambda fit: (fit.pose @ target, fit.completed))
    return available, latest, nearest


def reproject(
    vibration, gravity, rest, original_slope, updated_slope, setup_height, weight=1
):
    change = updated_slope - original_slope
    correction = (gravity @ change - np.median(rest @ change)) * setup_height
    return vibration + weight * np.where(np.isfinite(correction), correction, 0)


def representative(slope_vectors):
    """Keep the saved vector with smallest summed distance to the other fits."""
    distances = np.linalg.norm(
        slope_vectors[:, None, :] - slope_vectors[None, :, :], axis=2
    )
    return slope_vectors[np.argmin(distances.sum(axis=1))]


def update_levels(vibration, gravity, rest, baseline, first, selection, target):
    available, latest, nearest = selection
    original = first.slope()
    fixed_height = first.height_span
    measured = vibration - baseline
    directions = np.array(
        [transported(fit.axis, fit.pose, target) for fit in available]
    )
    tilt_spans = np.array([fit.tilt_span for fit in available])
    height_spans = np.array([fit.height_span for fit in available])
    consensus_direction = representative(directions) / first.tilt_span
    consensus_relative = representative(
        directions * (height_spans / tilt_spans / fixed_height)[:, None]
    )
    return np.column_stack(
        (
            vibration,
            baseline + measured * fixed_height / latest.height_span,
            baseline + measured * fixed_height / nearest.height_span,
            baseline + measured * fixed_height / np.median(height_spans),
            reproject(
                vibration, gravity, rest, original, first.slope(target), fixed_height
            ),
            reproject(
                vibration, gravity, rest, original, latest.slope(target), fixed_height
            ),
            reproject(
                vibration, gravity, rest, original, nearest.slope(target), fixed_height
            ),
            reproject(
                vibration,
                gravity,
                rest,
                original,
                latest.slope(target),
                fixed_height,
                weight=0.5,
            ),
            reproject(
                vibration, gravity, rest, original, consensus_direction, fixed_height
            ),
            reproject(
                vibration,
                gravity,
                rest,
                original,
                consensus_direction,
                fixed_height,
                weight=0.5,
            ),
            reproject(
                vibration, gravity, rest, original, consensus_relative, fixed_height
            ),
        )
    )
