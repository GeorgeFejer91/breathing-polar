"""Fit posture-specific anchors while preserving positive breathing gain."""

from dataclasses import asdict, dataclass

import numpy as np
from polar_voluntary_tracker import (
    ANGLE_SEPARATION,
    POSTURE_NOISE_GAIN,
    POSTURE_PROMPTS,
    ThreeLevelCalibration,
    anchor_rows,
    fit_posture_calibration,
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

    @property
    def anchor_gaps_degrees(self):
        return self.calibration.anchor_gaps_degrees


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


def fit_balanced_posture(levels, setup, repeat_levels, repeat):
    """Fit on one signed sweep and qualify the readouts on a distinct sweep."""
    heights = ("low", "middle", "high")
    directions = tuple(POSTURE_PROMPTS)
    targets = np.array([0.0, 0.5, 1.0])
    if len(setup) != 3 or len(repeat) != 3 or len(repeat_levels) != 3 or any(
        set(captures) != set(POSTURE_PROMPTS) for captures in (*setup, *repeat)
    ):
        raise ValueError("Both posture sweeps need four signed leans at each level")
    low, middle, high = [
        {f"{height}_{cue}": rows for cue, rows in captures.items()}
        for height, captures in zip(heights, setup, strict=True)
    ]
    outer = {0: low, 1: high}
    _, single = fit_posture_calibration(levels, middle, outer_postures=outer)
    direct = ThreeLevelCalibration(**single["baseline_calibration"])
    corrected = single["corrected_calibration"]
    models = {
        "direct": direct,
        "single": ThreeLevelCalibration(**corrected) if corrected is not None else None,
    }
    try:
        models["depth"] = fit_depth_dependent_posture(levels, middle, outer)
        depth_error = None
    except ValueError as error:
        models["depth"] = None
        depth_error = str(error)

    def validation(model):
        upright = np.column_stack(
            [np.quantile(model.levels(anchor_rows(rows)), (0.25, 0.75)) for rows in repeat_levels]
        )
        leans = np.asarray([
            [
                np.quantile(model.levels(anchor_rows(captures[cue])), (0.25, 0.75))
                for cue in directions
            ]
            for captures in repeat
        ])
        gaps = leans[1:, :, 0] - leans[:-1, :, 1]
        errors = np.max(abs(leans - targets[:, None, None]), axis=-1)
        return upright, gaps, errors

    base_upright, base_gaps, direct_errors = validation(direct)
    separated = bool(np.all(base_upright[1, :-1] < base_upright[0, 1:]))
    tolerance = np.ptp(base_upright, axis=0) / 2
    allowed = direct_errors + tolerance[:, None]
    best = float(direct_errors.max())
    selected, checks = "direct", {}
    for name, model in models.items():
        if model is None:
            checks[name] = None
            continue
        upright, gaps, errors = (
            (base_upright, base_gaps, direct_errors) if model is direct else validation(model)
        )
        ordered = bool(np.all(upright[1, :-1] < upright[0, 1:]))
        lean_depths_separated = bool(np.all(gaps > 0))
        worst = float(errors.max())
        within_allowance = bool(np.all(errors <= allowed + 1e-8))
        accepted = (
            separated and ordered and lean_depths_separated and within_allowance
            and worst < direct_errors.max() - 1e-8
        )
        checks[name] = {
            "upright_quartiles": upright.T.tolist(),
            "upright_separated": ordered,
            "lean_depths_separated": lean_depths_separated,
            "lean_depth_gaps": dict(zip(directions, gaps.T.tolist(), strict=True)),
            "worst_lean_error": worst,
            "lean_errors_by_depth": [
                dict(zip(directions, values.tolist(), strict=True)) for values in errors
            ],
            "within_direct_allowance": within_allowance,
            "improved_over_direct": bool(accepted),
        }
        if accepted and worst < best - 1e-8:
            selected, best = name, worst
    return models, {
        "selected": selected,
        "repeat_upright_separated": separated,
        "repeat_upright_noise_allowance": tolerance.tolist(),
        "baseline_calibration": single["baseline_calibration"],
        "corrected_calibration": corrected,
        "depth_calibration": asdict(models["depth"]) if models["depth"] is not None else None,
        "depth_setup_error": depth_error,
        "single_setup_error": single["corrected_setup_error"],
        "validation": checks,
    }
