"""Polar-only two-breath setup and bounded-memory 10 Hz tracking."""

from collections import deque

import numpy as np
from polar_gravity_correction import nuisance_direction, remove_direction

HZ = 10
SMOOTH_S = 0.12
MAX_AGE = 0.75
PRIMARY = "repeat setup 0.25"
STRONG = "repeat setup 0.03"
MATCHED_TIMING = "projection-matched timing"
ALPHA = -np.expm1(-1 / (HZ * SMOOTH_S))
DELAYS = (4, 8, 12, 16, 20)
SCALE_PADDING = 1.4
REGULARIZATIONS = (
    ("one axis", None),
    (STRONG, 0.03),
    (PRIMARY, 0.25),
    ("repeat setup 1", 1.0),
)


def unit(values):
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-12)


def posture_weight(positions, shrink):
    """Keep unit response along the setup breathing axis while minimizing pose motion."""
    if len(positions) < 3 or shrink is None:
        return np.array([1.0, 0.0])
    centered = positions - np.median(positions, axis=0)
    cov = centered.T @ centered / len(positions)
    # In a two-axis tangent plane the constrained covariance solution has this closed form.
    cross = -cov[0, 1] / max(1e-10, cov[1, 1] + shrink * np.trace(cov))
    return np.array([1.0, cross])


def lag_deltas(samples, delays=DELAYS):
    """Stable input has exactly zero contribution after the last lag."""
    idx = np.arange(len(samples))
    return np.column_stack(
        [samples[np.maximum(0, idx - lag)] - samples for lag in delays]
    )


def corrections(design, expected, raw, penalty):
    centered = design - design.mean(axis=0)
    covariance = centered.T @ centered
    residual = expected - raw
    residual -= residual.mean()
    return np.linalg.solve(
        covariance
        + max(1e-10, penalty * np.trace(covariance)) * np.eye(len(covariance)),
        centered.T @ residual,
    )


def setup_tangent(setup_samples, cued_axes, setup_phase):
    gravity = unit(setup_samples.mean(axis=0))
    respiratory = (cued_axes - cued_axes.mean(axis=0)).T @ setup_phase
    axis = unit(respiratory - gravity * (respiratory @ gravity))
    return np.column_stack((axis, np.cross(gravity, axis)))


def repeated_cycle_tangent(setup_samples, cued_axes, sine, cosine):
    """Find the tilt direction with most shared ten-second motion across both breaths."""
    ordinary = setup_tangent(setup_samples, cued_axes, sine)
    if np.linalg.norm(ordinary[:, 0]) < 0.99:
        return ordinary
    # Express both fitted harmonics in the tilt plane. A phase shift common to
    # both breaths rotates the quadratures without changing their cross-product.
    points = (cued_axes @ ordinary).reshape(2, 10 * HZ, 2)
    points = points - points.mean(axis=1, keepdims=True)
    basis = np.column_stack((sine, cosine)).reshape(2, 10 * HZ, 2)
    first, second = points.transpose(0, 2, 1) @ basis
    common = first @ second.T
    values, vectors = np.linalg.eigh((common + common.T) / 2)
    direction = vectors[:, -1]
    if (
        values[-1] <= 0
        or values[-1] - values[0] <= 1e-10 * values[-1]
        or abs(direction[0]) < 1e-6
    ):
        return ordinary
    forward, sideways = direction * np.sign(direction[0])
    return ordinary @ np.array([[forward, -sideways], [sideways, forward]])


def two_cycle_scale(values, cue):
    """Freeze the average of each cycle's low and high anchors in setup units."""

    def endpoints(x):
        return np.quantile(x.reshape(2, 10 * HZ), (0.1, 0.9), axis=1).mean(axis=1)

    measured, expected = endpoints(values), endpoints(cue)
    if not np.isfinite(measured).all() or np.ptp(measured) < 0.05:
        return None, None
    gain = float(np.ptp(expected) / np.ptp(measured))
    center = float(measured.mean() - expected.mean() / gain)
    return gain, center


def smooth_rows(rows):
    result = np.empty_like(rows)
    result[0] = rows[0]
    for i in range(1, len(rows)):
        result[i] = result[i - 1] + ALPHA * (rows[i] - result[i - 1])
    return result


def output_level(points, motion, sideways, gain=0.8, offset=0.0):
    return 0.5 + gain * ((points[..., 0] + sideways * points[..., 1]) + motion - offset)


class RepeatSetupTracker:
    """One fitted wearer. Consume one latest fresh packet mean, or None, per tick."""

    LEVEL_KEYS = (PRIMARY, STRONG + " cue anchors")

    def __init__(self, radius, axis, tangent, center, scale, coefficients, weights):
        self.radius = radius
        self.axis = axis
        self.tangent = tangent
        self.center = center
        self.scale = scale
        self.coefficients = coefficients
        self.weights = weights
        self._smooth = None
        self._recent = deque(maxlen=max(DELAYS) + 1)
        self._matched = None
        self._matched_level = np.nan

    @classmethod
    def fit(
        cls,
        packet_times,
        packet_xyz_g,
        range_setup_xyz_g,
        clock,
        cue_start,
        *,
        projection_matched=False,
        cycle_axis=False,
    ):
        """Fit once from completed packets and two 10 s cycles of the six-breath/min setup cue.

        range_setup_xyz_g is the preceding dedicated range capture sampled at 10 Hz.
        clock contains chronological 10 Hz ticks through the last setup tick and can
        include pre-cue ticks. Samples at/after the end of setup are never used.
        """
        packet = np.asarray(packet_times, dtype=float)
        xyz = np.asarray(packet_xyz_g, dtype=float)
        anchors = np.asarray(range_setup_xyz_g, dtype=float)
        clock = np.asarray(clock, dtype=float)
        if (
            not np.isfinite(cue_start)
            or packet.ndim != 1
            or xyz.shape != (len(packet), 3)
            or clock.ndim != 1
        ):
            raise ValueError(
                "Expected finite cue start, packet times and corresponding XYZ rows"
            )
        # The last packet of setup may arrive between the last setup tick and the
        # first tracking tick. It is eligible for the packet-based gravity fit.
        complete = packet < cue_start + 20
        packet, xyz = packet[complete], xyz[complete]
        clock = clock[clock - cue_start < 20]
        if (
            not len(packet)
            or not np.isfinite(packet).all()
            or not np.isfinite(xyz).all()
            or np.any(np.diff(packet) <= 0)
            or not np.isfinite(clock).all()
            or not np.allclose(np.diff(clock), 1 / HZ, rtol=0, atol=1e-6)
        ):
            raise ValueError(
                "Expected chronological complete Polar packets and regular 10 Hz ticks"
            )
        if (
            anchors.ndim != 2
            or anchors.shape[1] != 3
            or len(anchors) < 3
            or not np.isfinite(anchors).all()
        ):
            raise ValueError("Expected finite XYZ rows in the Polar range capture")
        cued_packets = xyz[packet >= cue_start]
        if len(cued_packets) < 12:
            raise ValueError("Insufficient completed packets in the 20 s Polar setup")
        directions = unit(np.median(cued_packets, axis=0))
        radius = float(np.median(np.linalg.norm(cued_packets, axis=1)))
        if radius <= 1e-12:
            raise ValueError("No gravity measured in the Polar setup")
        axis = nuisance_direction(np.diff(cued_packets, axis=0), directions)
        corrected = remove_direction(xyz, axis, radius, 1)
        range_angles = unit(smooth_rows(remove_direction(anchors, axis, radius, 1)))

        previous = np.searchsorted(packet, clock, side="right") - 1
        fresh = (previous >= 0) & (clock - packet[np.maximum(previous, 0)] <= MAX_AGE)
        cued = clock >= cue_start
        if cued.sum() != 20 * HZ or not fresh[cued].all():
            raise ValueError(
                "Both ten-second setup cycles require continuous Polar coverage"
            )
        # Before the cue, a missing tick resets the smoother and history. Only
        # the last uninterrupted stretch can still affect this fit.
        missing = np.flatnonzero(~fresh)
        begin = int(missing[-1] + 1) if len(missing) else 0
        smooth = smooth_rows(corrected[previous[begin:]])
        angles = unit(smooth)
        cued = cued[begin:]
        phase = 2 * np.pi * 0.1 * (clock[begin:][cued] - cue_start)
        cue = np.sin(phase)
        if cycle_axis:
            tangent = repeated_cycle_tangent(range_angles, angles[cued], cue, np.cos(phase))
        else:
            tangent = setup_tangent(range_angles, angles[cued], cue)
        if np.linalg.norm(tangent[:, 0]) < 0.99:
            raise ValueError("No direction resolved in the Polar setup")
        anchor_points = range_angles @ tangent
        low, high = np.quantile(anchor_points[:, 0], (0.05, 0.95))
        scale = max(0.002, SCALE_PADDING * (high - low))
        center = np.median(anchor_points, axis=0)
        points = (angles @ tangent - center) / scale
        setup = points[cued]
        a, b = np.split(setup, 2)
        history = lag_deltas(points)[cued]
        within = slice(max(DELAYS), None)
        coefficients = corrections(
            history[within], 0.25 * cue[within], setup[within, 0], 0.03
        )
        motion = history @ coefficients
        weights = {}
        for name, shrink in REGULARIZATIONS:
            weight = posture_weight(b - a, shrink)
            weights[name] = float(weight[1])
            if name in (STRONG, PRIMARY):
                estimate = setup @ weight + motion
                gain, offset = two_cycle_scale(estimate, 0.25 * cue)
                weights[name + " cue gain"] = gain
                weights[name + " cue center"] = offset
        tracker = cls(radius, axis, tangent, center, scale, coefficients, weights)
        if projection_matched:
            # Fit the timing residual *after* freezing the final two-axis projection.
            static = setup @ np.array([1.0, weights[STRONG]])
            matched = corrections(
                history[within], 0.25 * cue[within], static[within], 0.03
            )
            gain, offset = two_cycle_scale(static + history @ matched, 0.25 * cue)
            tracker._matched = (matched, gain, offset)
        tracker._smooth = smooth[-1].copy()
        tracker._recent.extend(points[-tracker._recent.maxlen :].copy())
        return tracker

    def parameters(self):
        """JSON-friendly frozen calibration; restart the tick history after any gap."""
        return {
            "hz": HZ,
            "smoothing_seconds": SMOOTH_S,
            "max_packet_age_seconds": MAX_AGE,
            "fixed_gain": 0.8,
            "radius_g": self.radius,
            "nuisance_axis": self.axis.tolist(),
            "tangent": self.tangent.tolist(),
            "center": self.center.tolist(),
            "scale": float(self.scale),
            "lag_ticks": list(DELAYS),
            "coefficients": self.coefficients.tolist(),
            "weights": self.weights.copy(),
        }

    def projection_matched_parameters(self):
        """Frozen parameters unique to the opt-in readout, separate from the live pair."""
        if self._matched is None:
            raise ValueError(
                "Fit with projection_matched=True to enable the experimental readout"
            )
        coefficients, gain, center = self._matched
        return {
            "sideways_weight": self.weights[STRONG],
            "lag_ticks": list(DELAYS),
            "coefficients": coefficients.tolist(),
            "gain": gain,
            "center": center,
        }

    def projection_matched_level(self):
        """Read the experimental estimate after step()/step_components(), without advancing it."""
        if self._matched is None:
            raise ValueError(
                "Fit with projection_matched=True to enable the experimental readout"
            )
        return float(self._matched_level)

    def step_components(self, xyz_g):
        """Advance the common filter once. Return (two tilt coordinates, history correction)."""
        if xyz_g is not None:
            xyz_g = np.asarray(xyz_g, dtype=float)
            if xyz_g.shape != (3,):
                raise ValueError("Expected one Polar XYZ packet mean in g")
        if xyz_g is None or not np.isfinite(xyz_g).all():
            self._smooth = None
            self._recent.clear()
            self._matched_level = np.nan
            return np.full(2, np.nan), np.nan
        corrected = remove_direction(xyz_g, self.axis, self.radius, 1)
        if self._smooth is None:
            self._smooth = corrected
        else:
            self._smooth += ALPHA * (corrected - self._smooth)
        point = (unit(self._smooth) @ self.tangent - self.center) / self.scale
        self._recent.append(point)
        recent = self._recent
        prior = np.array([recent[max(0, len(recent) - lag - 1)] for lag in DELAYS])
        deltas = (prior - point).ravel()
        motion = float(deltas @ self.coefficients)
        if self._matched is not None:
            coefficients, gain, center = self._matched
            if gain is not None:
                self._matched_level = output_level(
                    point, deltas @ coefficients, self.weights[STRONG], gain, center
                )
        return point, motion

    def _selected_levels(self, point, motion):
        fixed = output_level(point, motion, self.weights[PRIMARY])
        gain = self.weights[STRONG + " cue gain"]
        anchored = (
            np.full_like(fixed, np.nan)
            if gain is None
            else output_level(
                point,
                motion,
                self.weights[STRONG],
                gain,
                self.weights[STRONG + " cue center"],
            )
        )
        return fixed, anchored

    def check_marked_levels(self, levels_xyz_g):
        """Report steady output at three independent wearer marks, without advancing the filter.

        Accept low, middle, high in that order. Each capture is N-by-3 XYZ
        acceleration in g, or one XYZ row in g. Use the componentwise median
        of its finite rows. Missing marks and unresolved gains have null outputs.
        """
        labels = ("low", "middle", "high")
        medians = np.full((len(labels), 3), np.nan)
        for i, capture in zip(range(len(labels)), levels_xyz_g, strict=True):
            rows = np.atleast_2d(np.asarray(capture, dtype=float))
            if rows.ndim != 2 or rows.shape[1] != 3:
                continue
            finite = rows[np.isfinite(rows).all(axis=1)]
            if len(finite):
                median = np.median(finite, axis=0)
                if np.linalg.norm(median) > 1e-12:
                    medians[i] = median
        corrected = remove_direction(medians, self.axis, self.radius, 1)
        points = (unit(corrected) @ self.tangent - self.center) / self.scale

        def named_values(names, values):
            return {
                k: float(v) if np.isfinite(v) else None
                for k, v in zip(names, values, strict=True)
            }

        steady = dict(
            zip(
                self.LEVEL_KEYS,
                self._selected_levels(points, 0.0),
                strict=True,
            )
        )
        if self._matched is not None:
            _, gain, center = self._matched
            steady[MATCHED_TIMING] = (
                np.full(len(points), np.nan)
                if gain is None
                else output_level(points, 0.0, self.weights[STRONG], gain, center)
            )
        result = {}
        for name, levels in steady.items():
            steps = np.diff(levels)
            if not np.isfinite(steps).all():
                ordering = "unavailable"
            elif np.all(steps > 0):
                ordering = "increasing"
            elif np.all(steps < 0):
                ordering = "reversed"
            else:
                ordering = "mixed/tied"
            result[name] = {
                "levels": named_values(labels, levels),
                "steps": named_values(("low_to_middle", "middle_to_high"), steps),
                "ordering": ordering,
            }
        return result

    def step(self, xyz_g):
        """Return primary (0.25, fixed gain) and 0.03 cue-anchored levels in that order."""
        point, motion = self.step_components(xyz_g)
        fixed, anchored = self._selected_levels(point, motion)
        return float(fixed), float(anchored)
