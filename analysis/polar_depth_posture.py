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


def level_at_posture(tilt, low, middle, high):
    span = np.where(tilt >= middle, high - middle, middle - low)
    return 0.5 + 0.5 * (tilt - middle) / span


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
        return level_at_posture(x, low, middle, high)

    def level(self, xyz):
        return float(self.levels(xyz))

    @property
    def anchor_gaps_degrees(self):
        return self.calibration.anchor_gaps_degrees


@dataclass(frozen=True)
class PostureAnchorTable:
    """Interpolate measured breathing anchors along the common sideways tilt range."""

    calibration: ThreeLevelCalibration
    side_tilts: tuple[float, ...]
    anchor_tilts: tuple[tuple[float, ...], ...]

    def levels(self, xyz):
        tilt, side = tilt_coordinates(self.calibration, xyz)
        low, middle, high = (
            np.interp(side, self.side_tilts, anchor) for anchor in self.anchor_tilts
        )
        return level_at_posture(tilt, low, middle, high)

    def level(self, xyz):
        return float(self.levels(xyz))

    @property
    def anchor_gaps_degrees(self):
        return self.calibration.anchor_gaps_degrees


def fit_posture_anchor_table(levels, near, far):
    """Use near and far setup captures where measured low, middle and high levels stay distinct."""
    calibration = ThreeLevelCalibration.fit(*levels)
    profiles = []
    upright_sides = []
    for level, small, large in zip(levels, near, far, strict=True):
        if set(small) != set(POSTURE_PROMPTS) or set(large) != set(POSTURE_PROMPTS):
            raise ValueError("Both lean sizes need four signed captures at each level")
        marks = []
        for rows in (level, *small.values(), *large.values()):
            tilt, side = tilt_coordinates(calibration, anchor_rows(rows))
            marks.append((np.median(side), *np.quantile(tilt, (0.25, 0.5, 0.75))))
        upright_sides.append(marks[0][0])
        ordered = np.asarray(sorted(marks))
        groups = np.split(ordered, np.flatnonzero(np.diff(ordered[:, 0]) >= ANGLE_SEPARATION) + 1)
        merged = []
        for group in groups:
            if group[:, 1].max() > group[:, 3].min():
                raise ValueError("The same sideways tilt produced conflicting posture anchors")
            side, _, tilt, _ = np.median(group, axis=0)
            merged.append((side, group[:, 1].min(), tilt, group[:, 3].max()))
        profiles.append(np.asarray(merged))

    lower = max(profile[0, 0] for profile in profiles)
    upper = min(profile[-1, 0] for profile in profiles)
    if lower >= min(upright_sides) or upper <= max(upright_sides):
        raise ValueError("The lean captures need a common sideways tilt range on both sides of upright")
    knots = np.unique(np.concatenate(([lower, upper], *[p[:, 0] for p in profiles])))
    knots = knots[(knots >= lower) & (knots <= upper)]
    # Interpolated gaps are affine between successive knots, so checking the knots
    # proves that the stored anchors stay ordered throughout the supported range.
    bands = np.array([
        [np.interp(knots, profile[:, 0], profile[:, band]) for band in (1, 2, 3)]
        for profile in profiles
    ])
    if np.any(bands[1:, 0] <= bands[:-1, 2]) or np.any(np.diff(bands[:, 1], axis=0) < ANGLE_SEPARATION):
        raise ValueError("Breathing levels overlap or their tilt gap is too small across the lean range")
    return PostureAnchorTable(
        calibration, tuple(knots.tolist()), tuple(tuple(row) for row in bands[:, 1].tolist())
    )


def sideways_basis(y, knots):
    """Each slope acts in one region. The outer two regions extend without a limit."""
    hinges = np.maximum(y[:, None] - np.asarray(knots), 0)
    return np.column_stack((y, hinges)) - np.column_stack((hinges, np.zeros(len(y))))


def _median_coordinates(calibration, rows):
    observed = np.asarray(tilt_coordinates(calibration, anchor_rows(rows)))
    return np.median(observed, axis=1)


def fit_robust_posture_table(levels, near, far):
    """Fit bounded piecewise slopes using absolute error across the marked leans."""
    calibration = ThreeLevelCalibration.fit(*levels)
    upright_x, upright_y = np.array(
        [_median_coordinates(calibration, rows) for rows in levels]
    ).T
    captures = np.asarray(
        [
            [
                _median_coordinates(calibration, group[name])
                for group in (small, large)
                for name in POSTURE_PROMPTS
            ]
            for small, large in zip(near, far, strict=True)
        ]
    )
    x, y = np.moveaxis(captures, -1, 0)
    support = np.column_stack((y, upright_y))
    lower, upper = support.min(axis=1).max(), support.max(axis=1).min()
    bend = float(np.median(np.abs(y[:, : len(POSTURE_PROMPTS)] - upright_y[:, None])))
    if lower >= upright_y.min() or upper <= upright_y.max() or bend < ANGLE_SEPARATION:
        raise ValueError(
            "The robust fit needs a common sideways tilt range and distinct near leans"
        )
    hinges = (-bend, bend)
    knots = np.array(
        [lower, *(point for point in hinges if lower < point < upper), upper]
    )
    regions = len(hinges) + 1
    upright_basis = sideways_basis(upright_y, hinges)
    # Each marked depth gets its own slopes, with its upright value fixed.
    adjustment = (
        sideways_basis(y.ravel(), hinges).reshape(*y.shape, regions)
        - upright_basis[:, None, :]
    )
    design = (np.eye(3)[:, None, :, None] * adjustment[:, :, None, :]).reshape(
        y.size, -1
    )
    residual = (x - upright_x[:, None]).ravel()
    knot_design = (
        np.eye(3)[None, :, :, None]
        * (sideways_basis(knots, hinges)[:, None, :] - upright_basis[None, :, :])[
            :, :, None, :
        ]
    ).reshape(len(knots), 3, -1)
    # Between knots, each gap is linear. Bounding the gaps here bounds them everywhere.
    slopes = np.diff(knot_design, axis=1).reshape(2 * len(knots), -1)
    upright_gaps = np.tile(np.diff(upright_x), len(knots))
    minimum = np.maximum(ANGLE_SEPARATION, upright_gaps / POSTURE_NOISE_GAIN)
    maximum = upright_gaps * POSTURE_NOISE_GAIN
    slack = np.eye(y.size)
    limit = np.sqrt(POSTURE_NOISE_GAIN**2 - 1)
    fit = linprog(
        np.r_[np.zeros(design.shape[1]), np.ones(y.size)],
        A_ub=np.block(
            [
                [design, -slack],
                [-design, -slack],
                [np.r_[slopes, -slopes], np.zeros((2 * len(slopes), y.size))],
            ]
        ),
        b_ub=np.r_[residual, -residual, maximum - upright_gaps, upright_gaps - minimum],
        bounds=[(-limit, limit)] * design.shape[1] + [(0, None)] * y.size,
        method="highs",
    )
    if not fit.success:
        raise ValueError(
            f"Unable to keep robust posture anchors separated: {fit.message}"
        )
    anchors = upright_x + knot_design @ fit.x[: design.shape[1]]
    return PostureAnchorTable(
        calibration,
        tuple(knots.tolist()),
        tuple(tuple(row) for row in anchors.T.tolist()),
    )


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
    return models, {
        **validate_posture_repeats(models, repeat_levels, repeat),
        "baseline_calibration": single["baseline_calibration"],
        "corrected_calibration": corrected,
        "depth_calibration": asdict(models["depth"]) if models["depth"] is not None else None,
        "depth_setup_error": depth_error,
        "single_setup_error": single["corrected_setup_error"],
    }


def fit_two_lean_sizes(
    levels, near, far, repeat_levels, repeat_near, repeat_far, *, robust_fallback=False
):
    """Qualify the table and the wider-setup alternatives on both repeated lean sizes."""
    models, wider = fit_balanced_posture(levels, far, repeat_levels, repeat_far)
    try:
        table = fit_posture_anchor_table(levels, near, far)
        error = None
    except ValueError as exc:
        table, error = None, str(exc)
    models["two_lean_sizes"] = table
    repeat = combine_posture_repeats(repeat_near, repeat_far)
    spans = {
        role: {
            cue: float(np.ptp([
                np.median(tilt_coordinates(models["direct"], captures[cue])[1])
                for captures in sweep
            ]))
            for cue in POSTURE_PROMPTS
        }
        for role, sweep in zip(
            ("fit_near", "fit_far", "repeat_near", "repeat_far"),
            (near, far, repeat_near, repeat_far), strict=True,
        )
        if sweep is not None
    }
    report = {
        **wider,
        **validate_posture_repeats(models, repeat_levels, repeat),
        "wider_selected": wider["selected"],
        "table_calibration": asdict(table) if table is not None else None,
        "table_setup_error": error,
        "near_repeat_completed": repeat_near is not None,
        "side_tilt_span_rad_by_lean": spans,
    }
    if robust_fallback:
        apply_robust_posture_fallback(models, report, levels, near, far, repeat_levels, repeat)
    return models, report


def robust_fallback_selected(ordinary, augmented):
    return ordinary != "two_lean_sizes" and augmented == "robust"


def apply_robust_posture_fallback(models, report, levels, near, far, repeat_levels, repeat):
    ordinary = report["selected"]
    fallback = {
        "ordinary_selected": ordinary,
        "ordinary_table_setup_error": report["table_setup_error"],
    }
    report["robust_lean_fallback"] = fallback
    if ordinary == "two_lean_sizes":
        fallback["status"] = "ordinary_table_selected"
        return
    try:
        robust = fit_robust_posture_table(levels, near, far)
    except ValueError as exc:
        fallback.update(status="fit_unavailable", setup_error=str(exc))
        return
    augmented = validate_posture_repeats({**models, "robust": robust}, repeat_levels, repeat)
    fallback["validation"] = augmented["validation"]["robust"]
    if not robust_fallback_selected(ordinary, augmented["selected"]):
        fallback["status"] = "not_selected"
        return
    fallback.update(
        status="selected",
        ordinary_table_calibration=report["table_calibration"],
        ordinary_table_validation=report["validation"]["two_lean_sizes"],
    )
    models["two_lean_sizes"] = robust
    report["selected"] = "two_lean_sizes"
    report["validation"]["two_lean_sizes"] = fallback["validation"]
    report["table_calibration"] = asdict(robust)
    report["table_setup_error"] = None


def combine_posture_repeats(near, far):
    """Label matched repeat captures by lean size for joint qualification."""
    return [
        {**{f"near_{cue}": rows for cue, rows in small.items()},
         **{f"far_{cue}": rows for cue, rows in large.items()}}
        for small, large in zip(({},) * len(far) if near is None else near, far, strict=True)
    ]


def correction_can_still_pass(repeat_report):
    """Further lean captures cannot undo failure of an existing repeat constraint."""
    robust_check = repeat_report.get("robust_lean_fallback", {}).get("validation", {})
    if robust_check.get("repeat_constraints_passed", False):
        return True
    return any(
        name != "direct" and checks is not None and checks["repeat_constraints_passed"]
        for name, checks in repeat_report["validation"].items()
    )


def validate_posture_repeats(models, repeat_levels, repeat):
    """Choose a fitted model using upright and matched-lean capture errors on fresh marks."""
    direct = models["direct"]
    directions = tuple(repeat[0])
    targets = np.array([0.0, 0.5, 1.0])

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
        constraints_passed = separated and ordered and lean_depths_separated and within_allowance
        accepted = constraints_passed and worst < direct_errors.max() - 1e-8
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
            "repeat_constraints_passed": constraints_passed,
            "improved_over_direct": bool(accepted),
        }
        if accepted and worst < best - 1e-8:
            selected, best = name, worst
    return {
        "selected": selected,
        "repeat_upright_separated": separated,
        "repeat_upright_noise_allowance": tolerance.tolist(),
        "validation": checks,
    }
