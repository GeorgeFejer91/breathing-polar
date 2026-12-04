"""Fit posture-specific anchors while preserving positive breathing gain."""

from dataclasses import dataclass

import numpy as np
from polar_voluntary_tracker import (
    ANGLE_SEPARATION,
    POSTURE_NOISE_GAIN,
    ThreeLevelCalibration,
    anchor_rows,
    upright_level_variation,
)
from scipy.optimize import linprog


def tilt_coordinates(calibration, xyz):
    xyz = np.asarray(xyz, dtype=float)
    forward = xyz @ calibration.center
    cross = np.cross(calibration.center, calibration.tangent)
    return (
        np.arctan2(xyz @ calibration.tangent, forward),
        np.arctan2(xyz @ cross, forward),
    )


def anchor_weights(level):
    """Express the tilt at a specified display level using the three anchors."""
    lower = np.maximum(1 - 2 * level, 0)
    upper = np.maximum(2 * level - 1, 0)
    return np.column_stack((lower, 1 - lower - upper, upper))


@dataclass(frozen=True)
class DepthDependentPostureMap:
    """Interpolate between three ordered tilt anchors at the measured cross tilt."""

    calibration: ThreeLevelCalibration
    anchor_tilt: tuple[float, float, float]
    anchor_cross_tilt: tuple[float, float, float]
    slopes: tuple[float, float, float]
    cross_range: tuple[float, float]

    def levels(self, xyz):
        x, y = tilt_coordinates(self.calibration, xyz)
        cross = np.clip(y, *self.cross_range)
        low, middle, high = np.moveaxis(
            self.anchor_tilt
            + (cross[..., None] - self.anchor_cross_tilt) * self.slopes,
            -1,
            0,
        )
        span = np.where(x >= middle, high - middle, middle - low)
        return 0.5 + 0.5 * (x - middle) / span

    def level(self, xyz):
        return float(self.levels(xyz))


def fit_depth_dependent_posture(levels, middle, outer):
    """Fit the three anchor lines from Polar-only captures of instructed levels."""
    calibration = ThreeLevelCalibration.fit(*levels)
    if set(outer) != {0, 1} or not middle or not all(outer.values()):
        raise ValueError(
            "The posture-dependent map needs low, middle, and high captures"
        )
    anchor_x, anchor_y = tilt_coordinates(
        calibration,
        np.vstack([np.median(anchor_rows(rows), axis=0) for rows in levels]),
    )
    poses, anchors = [], []
    for index, captures in enumerate((outer[0], middle, outer[1])):
        for rows in captures.values():
            poses.append(np.median(anchor_rows(rows), axis=0))
            anchors.append(index)
    poses, anchors = np.vstack(poses), np.asarray(anchors)
    x, y = tilt_coordinates(calibration, poses)
    cross_range = (
        float(min(np.min(y), np.min(anchor_y))),
        float(max(np.max(y), np.max(anchor_y))),
    )
    if cross_range[1] - cross_range[0] < ANGLE_SEPARATION:
        raise ValueError(
            "The posture captures did not produce distinguishable cross tilt"
        )

    # Minimize the maximum residual at the marked captures. Normalize the errors
    # by the upright spans to compare across low, middle and high captures.
    spans = np.diff(anchor_x)
    width = np.array([spans[0], spans.mean(), spans[1]])[anchors]
    points = np.eye(3)[anchors]
    design = points * ((y - anchor_y[anchors]) / width)[:, None]
    residual = (x - anchor_x[anchors]) / width

    # Anchor spacing is affine in cross tilt. Endpoint tests bound it everywhere
    # inside the calibrated range, including the values used beyond its edges.
    coefficients = np.vstack(
        [np.diff(np.diag(edge - anchor_y), axis=0) for edge in cross_range]
    )
    upright = np.tile(spans, 2)
    minimum = np.maximum(ANGLE_SEPARATION, upright / POSTURE_NOISE_GAIN)
    maximum = upright * POSTURE_NOISE_GAIN
    # Invert the map to protect the level at each calibration median. The
    # permitted error is the direct model's error plus observed upright jitter.
    target = anchors / 2
    variation = np.asarray(upright_level_variation(calibration, levels))[anchors]
    allowance = np.abs(calibration.levels(poses) - target) + variation
    lower, upper = (
        anchor_weights(target - allowance),
        anchor_weights(target + allowance),
    )
    cross_offset = y[:, None] - anchor_y
    hold_constraints = np.r_[lower * cross_offset, -upper * cross_offset]
    i = np.eye(3)
    inequalities = np.vstack(
        (
            np.column_stack(
                (
                    np.r_[design, -design],
                    -np.ones(2 * len(design)),
                    np.zeros((2 * len(design), 3)),
                )
            ),
            np.column_stack((np.r_[coefficients, -coefficients], np.zeros((8, 4)))),
            np.column_stack((hold_constraints, np.zeros((len(hold_constraints), 4)))),
            np.column_stack((np.r_[i, -i], np.zeros(6), -np.vstack((i, i)))),
        )
    )
    limit = np.sqrt(POSTURE_NOISE_GAIN**2 - 1)
    fitted = linprog(
        [0, 0, 0, 1, 0.001, 0.001, 0.001],
        A_ub=inequalities,
        b_ub=np.r_[
            residual,
            -residual,
            maximum - upright,
            upright - minimum,
            x - lower @ anchor_x,
            upper @ anchor_x - x,
            np.zeros(6),
        ],
        bounds=[(-limit, limit)] * 3 + [(0, None)] * 4,
        method="highs",
    )
    if not fitted.success:
        raise ValueError(
            f"Unable to keep separated posture-dependent anchors: {fitted.message}"
        )
    return DepthDependentPostureMap(
        calibration,
        tuple(anchor_x.tolist()),
        tuple(anchor_y.tolist()),
        tuple(fitted.x[:3].tolist()),
        cross_range,
    )
