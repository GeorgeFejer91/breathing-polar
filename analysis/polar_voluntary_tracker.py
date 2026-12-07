# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pylsl==1.18.2", "scipy==1.17.0"]
# ///
"""Polar-only three-level calibration, causal readout and LSL acquisition bridge."""

import argparse
import csv
import json
import socket
import time
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from functools import partial
from itertools import pairwise
from pathlib import Path

import numpy as np
from polar_acc_capture import RAW_ACC_NAME, start_capture
from polar_box_cues import STREAM_TYPE as MARKER_STREAM_TYPE
from polar_gravity_correction import nuisance_direction, remove_direction
from polar_height_check import (
    HEIGHT_CHECK_METHODS,
    HEIGHT_TRACE_LABELS,
    HEIGHT_TRACE_TYPE,
    HeightCheck,
    parse_height_plan,
)
from polar_packet_readout import (
    DIRECT_PACKET_MODES,
    LOWER_SITE_LEVELS,
    LOWER_SITE_MODE,
    LOWER_SITE_WINDOWS_MS,
    PacketCadence,
)
from polar_pose_step import POSE_MIDPOINT_MODE, POSE_STEP_MODE, POSE_STEP_SIDE
from polar_posture_correction import POSTURE_MODE
from polar_repeat_live import TWO_BREATH_MODES, run_two_breath
from polar_rest_adjustment import REST_GAIN_MODES
from polar_vibration import VIBRATION_HZ

OUTPUT_HZ = 10
MAX_INPUT_AGE_S = 0.75
MIN_ANCHOR_SAMPLES = 12
QUIET_ANCHOR_WINDOW_S = 1.0
ANGLE_SEPARATION = 0.002
MIN_ROTOR_SAGITTA = 0.005
MIN_ROTOR_GRAVITY_FRACTION = 0.20
OUTLET_NAME = "respyra_polar_control"
OUTLET_LABELS = ("polar_level", "sample_time_s", "receipt_time_s", "inference_time_s")
COMPARISON_NAME = "respyra_polar_comparison"
COMPARISON_TYPE = "PolarControlComparison"
COMPARISON_LEVELS = ("polar_direct", "polar_posture_corrected")
BALANCED_POSTURE_MODE = "balanced_posture"
BALANCED_POSTURE_LEVELS = (*COMPARISON_LEVELS, "polar_depth_posture_corrected")
TWO_LEAN_SIZES_MODE = "two_lean_sizes"
TWO_LEAN_SIZES_LEVELS = (*BALANCED_POSTURE_LEVELS, "polar_posture_table")
UPRIGHT_COMPARISON_MODE = "upright_comparison"
UPRIGHT_COMPARISON_LEVELS = (
    *TWO_LEAN_SIZES_LEVELS, "polar_posture_first_upright", "polar_posture_repeated_upright",
)
ORDER_BALANCED_MODE = "order_balanced"
ORDER_BALANCED_LEVELS = (
    "polar_upright_middle_checked",
    "polar_upright_endpoint_checked",
)
TWO_LEAN_MODES = (TWO_LEAN_SIZES_MODE, UPRIGHT_COMPARISON_MODE)
POSTURE_SETUP_MODES = (BALANCED_POSTURE_MODE, *TWO_LEAN_MODES)
MAGNITUDE_LEVELS = ("polar_direct", "polar_magnitude_corrected")
PACKET_LEVELS = ("polar_direct", "polar_packet_lead")
SHORT_PACKET_LEVELS = (*PACKET_LEVELS, "polar_packet_short", "polar_packet_short_lead")
PACKET_AVERAGE_LEVELS = ("polar_packet_short", "polar_packet_mean_60ms")
PACKET_HOLD_LEVELS = (*PACKET_AVERAGE_LEVELS, "polar_packet_mean_120ms")
PACKET_MODES = ("packet", "packet_short", *DIRECT_PACKET_MODES, LOWER_SITE_MODE)
TWO_BREATH_LEVELS = TWO_BREATH_MODES["two_breath"]
COMPARISON_MODES = {
    "posture": COMPARISON_LEVELS,
    BALANCED_POSTURE_MODE: BALANCED_POSTURE_LEVELS,
    TWO_LEAN_SIZES_MODE: TWO_LEAN_SIZES_LEVELS,
    UPRIGHT_COMPARISON_MODE: UPRIGHT_COMPARISON_LEVELS,
    ORDER_BALANCED_MODE: ORDER_BALANCED_LEVELS,
    "magnitude": MAGNITUDE_LEVELS,
    "packet": PACKET_LEVELS,
    "packet_short": SHORT_PACKET_LEVELS,
    "packet_averages": PACKET_AVERAGE_LEVELS,
    "packet_hold": PACKET_HOLD_LEVELS,
    LOWER_SITE_MODE: LOWER_SITE_LEVELS,
    **TWO_BREATH_MODES,
}
OSC_MODES = (*PACKET_MODES, *TWO_BREATH_MODES)
MAGNITUDE_CAPTURE_S = 20
LOWER_SITE_RATE_HZ = 200
LOWER_SITE_WARMUP_S = 5
LOWER_SITE_RANGE_S = 30
MAGNITUDE_GROUP_S = 0.36
MAGNITUDE_SMOOTHING_S = 0.65
AVERAGE_S = 0.12
POSTURE_PROMPTS = {
    "lean_forward": "slightly forward",
    "lean_backward": "slightly back",
    "lean_left": "slightly left",
    "lean_right": "slightly right",
}
POSTURE_NOISE_GAIN = 1.5


def direction(vector):
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length <= 1e-8:
        raise ValueError("A finite nonzero gravity vector is required")
    return vector / length


def anchor_rows(samples):
    rows = np.asarray(samples, dtype=float)
    if (
        rows.ndim != 2
        or rows.shape[1] != 3
        or len(rows) < MIN_ANCHOR_SAMPLES
        or not np.isfinite(rows).all()
    ):
        raise ValueError(f"Each setup capture needs at least {MIN_ANCHOR_SAMPLES} finite XYZ samples")
    return rows


def central_capture_index(captures):
    """Choose the capture whose gravity direction is closest overall to the others."""
    directions = np.array([direction(np.median(anchor_rows(rows), axis=0)) for rows in captures])
    distances = np.linalg.norm(directions[:, None] - directions[None, :], axis=2)
    return int(distances.sum(axis=1).argmin())


def rotor_basis(low, middle, high):
    chord = high - low
    length = np.linalg.norm(chord)
    if length <= 1e-8:
        raise ValueError("Rotor setup needs an identifiable low-to-high arc")
    normal = np.cross(chord / length, middle - low)
    sagitta = np.linalg.norm(normal)
    if sagitta < MIN_ROTOR_SAGITTA:
        raise ValueError(
            "The rotor setup arc is too shallow. Increase the marked travel."
        )
    shaft = normal / sagitta
    radial = middle - (middle @ shaft) * shaft
    if np.linalg.norm(radial) < MIN_ROTOR_GRAVITY_FRACTION:
        raise ValueError("Too little gravity is visible across the rotor shaft")
    center = direction(radial)
    tangent = direction(np.cross(shaft, center))
    return center, tangent if tangent @ chord > 0 else -tangent


@dataclass(frozen=True)
class ThreeLevelCalibration:
    """Fixed signed angular plane and two positive slopes through 0, 0.5 and 1."""

    center: tuple[float, float, float]
    tangent: tuple[float, float, float]
    low_angle: float
    high_angle: float

    @classmethod
    def fit(
        cls,
        low,
        middle,
        high,
        *,
        projection=None,
        rotor_axis=False,
        sensor_calibration=None,
        grouped=False,
    ):
        """Use one mark per level or give each mark in a group equal weight."""
        levels = (low, middle, high) if grouped else ((low,), (middle,), (high,))
        captures = [[anchor_rows(mark) for mark in group] for group in levels]
        if any(not group for group in captures):
            raise ValueError("Each setup level needs at least one mark")
        if sensor_calibration is not None:
            captures = [
                [sensor_calibration.apply(mark) for mark in group] for group in captures
            ]
        low_point, center, high_point = [
            direction(np.mean([np.median(mark, axis=0) for mark in group], axis=0))
            for group in captures
        ]
        delta = high_point - low_point
        if rotor_axis:
            if projection is not None:
                raise ValueError("Choose one angular calibration geometry")
            center, tangent = rotor_basis(low_point, center, high_point)
        elif projection is None:
            tangent = direction(delta - (delta @ center) * center)
        else:
            proposed = np.asarray(projection, dtype=float)
            if proposed.shape != (3,) or not np.isfinite(proposed).all():
                raise ValueError(
                    "A finite three-axis correction projection is required"
                )
            tangent = proposed - (proposed @ center) * center

        def tilt(vector):
            return np.arctan2(vector @ tangent, vector @ center)

        lower = float(tilt(low_point))
        upper = float(tilt(high_point))
        if (
            lower > -ANGLE_SEPARATION
            or upper < ANGLE_SEPARATION
            or min(low_point @ center, high_point @ center) <= 0
        ):
            raise ValueError(
                "The setup needs distinct low and high tilt on either side of the middle"
            )
        quartiles = [
            np.array([np.quantile(tilt(mark), [0.25, 0.75]) for mark in group])
            for group in captures
        ]
        if any(
            left[:, 1].max() >= right[:, 0].min()
            for left, right in pairwise(quartiles)
        ):
            raise ValueError("Polar tilt levels overlap during setup")
        return cls(tuple(center.tolist()), tuple(tangent.tolist()), lower, upper)

    def level(self, xyz):
        """Extrapolate from the same calibration slope outside either anchor."""
        return float(self.levels(xyz))

    def levels(self, xyz):
        """Evaluate the same fixed scale over one or several acceleration readings."""
        vector = np.asarray(xyz, dtype=float)
        angle = np.arctan2(vector @ self.tangent, vector @ self.center)
        return self.levels_at_angle(angle)

    def levels_at_angle(self, angle):
        """Use the frozen setup slopes for a signed angle relative to the middle."""
        angle = np.asarray(angle, dtype=float)
        span = np.where(angle >= 0, self.high_angle, -self.low_angle)
        return 0.5 + angle / (2 * span)

    @property
    def anchor_gaps_degrees(self):
        return np.rad2deg([-self.low_angle, self.high_angle])


def upright_level_variation(calibration, levels):
    """Half the interquartile output width at each upright level."""
    return [
        0.5 * float(np.ptp(np.quantile(calibration.levels(rows), (0.25, 0.75))))
        for rows in levels
    ]


def fit_lower_site_scale(smoothed_xyz, nominal_axis, low, high):
    """Freeze the range at its observed median, with a single angular slope."""
    rows = anchor_rows(smoothed_xyz)
    magnitudes = np.linalg.norm(rows, axis=1)
    if np.any(magnitudes <= 1e-8):
        raise ValueError(
            "The breathing range needs a nonzero Polar gravity measurement"
        )
    center = direction(np.median(rows / magnitudes[:, None], axis=0))
    tangent = direction(nominal_axis - (nominal_axis @ center) * center)

    def angle(values):
        return np.arctan2(values @ tangent, values @ center)

    if np.any(rows @ center <= 0):
        raise ValueError("Keep the Polar in the intended posture during range setup")
    lower, middle, upper = np.quantile(angle(rows), (0.05, 0.5, 0.95))
    low_point, high_point = (
        np.median(anchor_rows(mark), axis=0) for mark in (low, high)
    )
    signed_change = float(angle(high_point) - angle(low_point))
    if (
        min(low_point @ center, high_point @ center) <= 0
        or abs(signed_change) < ANGLE_SEPARATION
        or upper - lower < 2 * ANGLE_SEPARATION
    ):
        raise ValueError(
            "The chosen sensor axis needs a clear marked rise and breathing range"
        )
    median_direction = np.cos(middle) * center + np.sin(middle) * tangent
    signed_tangent = np.copysign(1, signed_change) * (
        np.cos(middle) * tangent - np.sin(middle) * center
    )
    half_span = float((upper - lower) / 2)
    return ThreeLevelCalibration(
        tuple(median_direction.tolist()),
        tuple(signed_tangent.tolist()),
        -half_span,
        half_span,
    )


def capture_lower_site_range(inlet, clock):
    """Sample both complete packet tails on ten-Hz setup ticks before freezing either fit."""
    from polar_packet_readout import SMOOTHING_S

    inlet.flush()
    cadence = PacketCadence(LOWER_SITE_RATE_HZ)
    counts = [width * LOWER_SITE_RATE_HZ // 1000 for width in LOWER_SITE_WINDOWS_MS]
    samples = []
    latest = average = smoothed = previous_tick = None
    start = clock()
    fit_start = start + LOWER_SITE_WARMUP_S
    end = fit_start + LOWER_SITE_RANGE_S
    while (scheduled := clock()) < end:
        for packet in inlet.pull_packets():
            status = cadence.check(packet)
            if status == "out_of_order":
                continue
            latest = packet.received_s
            if status == "confirmed" and len(packet.xyz_mg) >= max(counts):
                average = np.array(
                    [packet.xyz_mg[-n:].mean(axis=0, dtype=float) for n in counts]
                )
                if np.any(np.linalg.norm(average, axis=1) <= 1e-8):
                    average = smoothed = None
            else:
                average = smoothed = None
        tick = clock()
        if tick >= end:
            break
        if (
            average is not None
            and tick - latest + cadence.excess_delay <= MAX_INPUT_AGE_S
        ):
            if smoothed is None:
                smoothed = average.copy()
            else:
                alpha = -np.expm1(-(tick - previous_tick) / SMOOTHING_S)
                smoothed += alpha * (average - smoothed)
            if tick >= fit_start:
                samples.append(smoothed.copy())
        else:
            smoothed = None
            if tick >= fit_start:
                raise ValueError(
                    "Polar input was incomplete during the lower-site breathing range"
                )
        previous_tick = tick
        time.sleep(max(0.0, scheduled + 1 / OUTPUT_HZ - clock()))
    if not samples:
        raise ValueError("No complete lower-site breathing range was recorded")
    return np.asarray(samples), (fit_start, end)


def fit_posture_calibration(levels, posture, *, outer_postures=None):
    """Compare frozen readouts on marked postures with known level instructions."""
    from polar_lean_projection import minimax_weights

    baseline = ThreeLevelCalibration.fit(*levels)
    captures = {name: anchor_rows(rows) for name, rows in posture.items()}
    if not captures:
        raise ValueError("At least one marked posture capture is needed")
    targets = dict.fromkeys(captures, 0.5)
    if outer_postures is not None:
        if set(outer_postures) != {0, 1} or not all(outer_postures.values()):
            raise ValueError("Depth setup needs both low and high posture captures")
        for target, marked in outer_postures.items():
            for name, rows in marked.items():
                if name in captures:
                    raise ValueError("Posture capture names must be distinct")
                captures[name] = anchor_rows(rows)
                targets[name] = target
    centers = {
        name: direction(np.median(rows, axis=0)) for name, rows in captures.items()
    }
    tangent = np.asarray(baseline.tangent)
    middle = np.asarray(baseline.center)
    plane = np.column_stack((tangent, np.cross(middle, tangent)))

    def metrics(model):
        return {
            name: {
                "center_level": model.level(centers[name]),
                "level_quartiles": np.quantile(
                    model.levels(rows), (0.25, 0.75)
                ).tolist(),
                "target_level": targets[name],
            }
            for name, rows in captures.items()
        }

    def capture_errors(summary):
        return np.array(
            [
                max(abs(q - row["target_level"]) for q in row["level_quartiles"])
                for row in summary.values()
            ]
        )

    direct = metrics(baseline)
    baseline_errors = capture_errors(direct)
    corrected = None
    setup_error = None
    allowances = None
    if outer_postures is None:
        changes = np.vstack(list(centers.values())) @ plane
        upper, lower = [
            direction(np.median(rows, axis=0)) for rows in (levels[2], levels[0])
        ]
        breath = (upper - lower) @ plane
        try:
            weights = minimax_weights(
                breath, changes, POSTURE_NOISE_GAIN
            ) * np.linalg.norm(breath)
            corrected = ThreeLevelCalibration.fit(*levels, projection=plane @ weights)
        except ValueError as error:
            setup_error = str(error)
    else:
        # Permit changes smaller than the observed half-interquartile width
        # at the corresponding upright anchor.
        upright_variation = dict(
            zip((0, 0.5, 1), upright_level_variation(baseline, levels), strict=True)
        )
        allowances = {
            name: upright_variation[target] for name, target in targets.items()
        }
        allowed = baseline_errors + np.array(list(allowances.values()))
        limit = np.sqrt(POSTURE_NOISE_GAIN**2 - 1)
        best = (float(np.max(baseline_errors)), float(np.mean(baseline_errors)), 0.0)
        for cross_weight in np.linspace(-limit, limit, 121):
            try:
                candidate = ThreeLevelCalibration.fit(
                    *levels, projection=plane @ [1, cross_weight]
                )
            except ValueError:
                continue
            errors = capture_errors(metrics(candidate))
            if np.any(errors > allowed + 1e-8):
                continue
            key = (float(np.max(errors)), float(np.mean(errors)), abs(cross_weight))
            if key < best and max(baseline_errors - errors) > 1e-8:
                corrected, best = candidate, key
        if corrected is None:
            setup_error = (
                "No tested projection improved the setup without worsening a held level"
            )

    alternative = metrics(corrected) if corrected is not None else None
    accepted = bool(
        alternative is not None
        and (
            max(capture_errors(alternative)) < max(baseline_errors) - 1e-8
            if outer_postures is None
            else True
        )
    )
    return (corrected if accepted else baseline), {
        "correction_selected": accepted,
        "baseline_calibration": asdict(baseline),
        "corrected_calibration": asdict(corrected) if corrected is not None else None,
        "baseline_postures": direct,
        "corrected_postures": alternative,
        "corrected_setup_error": setup_error,
        "geometry_noise_gain_bound": POSTURE_NOISE_GAIN,
        "posture_fit": "middle" if outer_postures is None else "low_middle_high",
        "posture_setup_variation_allowances": allowances,
    }


def fit_magnitude_calibration(rows, levels, sample_rate):
    rows = anchor_rows(rows)
    group = max(1, round(MAGNITUDE_GROUP_S * sample_rate))
    count = len(rows) // group
    if count < 12:
        raise ValueError("Magnitude setup needs at least 12 complete XYZ groups")
    means = rows[: count * group].reshape(count, group, 3).mean(axis=1)
    gravity = direction(np.median(means, axis=0))
    radius = float(np.median(np.linalg.norm(means, axis=1)))
    axis = direction(nuisance_direction(np.diff(means, axis=0), gravity))
    correction = partial(remove_direction, axis=axis, radius=radius, strength=1.0)
    # Fit the anchors to the same trailing-average inputs the live correction sees.
    window = max(1, round(AVERAGE_S * sample_rate))
    captures = [anchor_rows(rows) for rows in levels]
    if any(len(rows) < window + 11 for rows in captures):
        raise ValueError(
            "Magnitude setup needs 12 full trailing averages at each level"
        )
    averaged = [
        np.lib.stride_tricks.sliding_window_view(rows, window, axis=0).mean(axis=-1)
        for rows in captures
    ]
    direct = ThreeLevelCalibration.fit(*averaged)
    corrected = ThreeLevelCalibration.fit(*(correction(rows) for rows in averaged))
    return (
        direct,
        corrected,
        correction,
        {
            "baseline_calibration": asdict(direct),
            "corrected_calibration": asdict(corrected),
            "acceleration_radius": radius,
            "nuisance_axis_xyz": axis.tolist(),
            "fit_group_samples": group,
            "fit_groups": count,
            "input_average_s": AVERAGE_S,
            "smoothing_s": MAGNITUDE_SMOOTHING_S,
        },
    )


class CausalReadout:
    """Input rows arrive in acquisition order. Each output uses only received rows."""

    def __init__(self, calibration, sample_rate, *, smoothing_s=0.12, correction=None):
        if (
            not np.isfinite([sample_rate, smoothing_s]).all()
            or sample_rate <= 0
            or smoothing_s <= 0
        ):
            raise ValueError("Sampling rate and smoothing time must be positive")
        self.calibration = calibration
        self.window = max(1, round(AVERAGE_S * sample_rate))
        self.smoothing_s = smoothing_s
        self.correction = correction
        self.recent = np.empty((0, 3))
        self.sample_time = None
        self.received = None
        self.last_step = None
        self.smoothed = None

    def clear_input(self):
        self.recent = self.recent[:0]
        self.sample_time = self.received = self.smoothed = None

    def observe(self, received_s, stamps, xyz):
        if not len(stamps):
            return
        rows = np.asarray(xyz, dtype=float)
        stamps = np.asarray(stamps, dtype=float)
        if rows.shape != (len(stamps), 3) or not np.isfinite(received_s):
            raise ValueError("Expected paired row times and three acceleration axes")
        if self.received is not None and received_s < self.received:
            raise ValueError("Receipt times must increase")
        finite = (
            np.isfinite(rows).all(axis=1)
            & np.isfinite(stamps)
            & (np.linalg.norm(rows, axis=1) > 1e-8)
        )
        rows, stamps = rows[finite], stamps[finite]
        if not len(stamps):
            return
        # A long dropout may occur inside a transport chunk. Backdating at
        # ordinary packet boundaries can instead make adjacent stamps overlap.
        gaps = np.flatnonzero(np.diff(stamps) > MAX_INPUT_AGE_S)
        if len(gaps):
            rows, stamps = rows[gaps[-1] + 1 :], stamps[gaps[-1] + 1 :]
        if (
            self.received is None
            or received_s - self.received > MAX_INPUT_AGE_S
            or stamps[0] - self.sample_time > MAX_INPUT_AGE_S
            or len(gaps)
        ):
            self.recent = self.recent[:0]
            self.smoothed = None
        self.recent = np.concatenate((self.recent, rows))[-self.window :]
        self.received = received_s
        self.sample_time = float(stamps[-1])

    def step(self, now):
        if self.received is None or now < self.received:
            return None
        if self.last_step is not None and now <= self.last_step:
            raise ValueError("Inference times must increase")
        previous, self.last_step = self.last_step, now
        if (
            now - min(self.sample_time, self.received) > MAX_INPUT_AGE_S
            or len(self.recent) < self.window
        ):
            self.smoothed = None
            return None
        average = self.recent.mean(axis=0)
        if self.correction is not None:
            average = self.correction(average)
        if self.smoothed is None:
            self.smoothed = average
        else:
            alpha = -np.expm1(-(now - previous) / self.smoothing_s)
            self.smoothed += alpha * (average - self.smoothed)
        if np.linalg.norm(self.smoothed) <= 1e-8:
            return None
        return self.calibration.level(self.smoothed)


def quieter_anchor_window(rows, stamps, arrivals, start, stop):
    """Use the one-second window with less apparent tilt movement during setup."""
    xyz = np.asarray(rows, dtype=float)
    stamps, arrivals = np.asarray(stamps), np.asarray(arrivals)
    options = []
    for lo, hi in ((start, start + QUIET_ANCHOR_WINDOW_S), (stop - QUIET_ANCHOR_WINDOW_S, stop)):
        candidate = xyz[(stamps >= lo) & (stamps <= hi) & (arrivals <= hi)]
        if len(candidate) < MIN_ANCHOR_SAMPLES:
            continue
        norms = np.linalg.norm(candidate, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or np.any(norms <= 1e-8):
            continue
        unit = candidate / norms
        _, spread = anchor_tilt_distribution(unit)
        options.append((spread, candidate, (lo, hi)))
    if not options:
        return xyz, (start, stop)
    _, selected, interval = min(options, key=lambda option: option[0])
    return selected, interval


def anchor_tilt_distribution(unit):
    middle = np.median(unit, axis=0)
    spread = np.quantile(np.linalg.norm(unit - middle, axis=1), 0.90)
    return middle, spread


def anchor_tilt_shift(rows, stamps, arrivals, start, stop):
    """Look for two compact groups of sensor directions within a calibration mark."""
    xyz, stamps, arrivals = np.asarray(rows, dtype=float), np.asarray(stamps), np.asarray(arrivals)
    use = (stamps >= start) & (stamps <= stop) & (arrivals <= stop)
    xyz, stamps = xyz[use], stamps[use]
    if len(xyz) < 2 * MIN_ANCHOR_SAMPLES:
        return None
    norms = np.linalg.norm(xyz, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 1e-8):
        return None
    unit = xyz / norms
    margin = (stop - start) / 6
    minimum = 2 * np.sin(ANGLE_SEPARATION / 2)
    best = None
    for split in np.linspace(start + margin, stop - margin, 21):
        before = stamps < split
        count = np.count_nonzero(before)
        if min(count, len(unit) - count) < MIN_ANCHOR_SAMPLES:
            continue
        early, early_spread = anchor_tilt_distribution(unit[before])
        late, late_spread = anchor_tilt_distribution(unit[~before])
        if min(np.linalg.norm(early), np.linalg.norm(late)) <= 1e-8:
            continue
        distance = np.linalg.norm(direction(late) - direction(early))
        allowance = max(minimum, 2 * (early_spread + late_spread))
        excess = distance - allowance
        if best is None or excess > best[0]:
            best = (excess, split, distance, allowance)
    if best is None:
        return None
    excess, split, distance, allowance = best
    return {
        "flagged": bool(excess > 0),
        "split_s": float(split),
        "angle_deg": float(np.degrees(2 * np.arcsin(min(1, distance / 2)))),
        "allowance_deg": float(np.degrees(2 * np.arcsin(min(1, allowance / 2)))),
    }


def capture_anchor(inlet, clock, duration, *, contiguous=False, quiet_window=None):
    # Discard data from before the wearer requested this capture.
    inlet.flush()
    start = clock()
    stop = start + duration
    rows = []
    seen = []
    receipts = []
    while clock() < stop:
        batch, stamps = inlet.pull_chunk(timeout=0.05, max_samples=512)
        observed = clock() if quiet_window is not None else None
        for row, stamp in zip(batch, stamps, strict=True):
            if start <= stamp <= stop:
                rows.append(row)
                seen.append(stamp)
                if observed is not None:
                    receipts.append(observed)
    if contiguous and (
        not seen or np.any(np.diff([start, *seen, stop]) > MAX_INPUT_AGE_S)
    ):
        raise SystemExit("Polar setup lost its input stream. Repeat the setup.")
    if quiet_window is not None:
        shift = anchor_tilt_shift(rows, seen, receipts, start, stop)
        rows, chosen = quieter_anchor_window(rows, seen, receipts, start, stop)
        stamps = np.asarray(seen)
        lo, hi = chosen
        if chosen != (start, stop):
            stamps = stamps[
                (stamps >= lo) & (stamps <= hi) & (np.asarray(receipts) <= hi)
            ]
        quiet_window.update(
            window_s=chosen,
            samples=len(rows),
            tilt_shift=shift,
            median_sample_lsl_s=float(np.median(stamps)) if len(stamps) else None,
        )
    return rows, (start, stop)


def capture_setup_anchor(
    inlet, clock, duration, prompt, *, contiguous=False, quiet_window=None, repeat_shifted=False
):
    input(prompt)
    rows, interval = capture_anchor(inlet, clock, duration, contiguous=contiguous, quiet_window=quiet_window)
    shift = (quiet_window or {}).get("tilt_shift")
    if repeat_shifted and shift is not None and shift["flagged"]:
        first = {"capture_window_s": interval, **quiet_window}
        input("Polar detected a tilt shift during this mark. Regain the same position and breath level. "
              "When settled, press Enter to repeat this mark once.")
        rows, interval = capture_anchor(inlet, clock, duration, contiguous=contiguous, quiet_window=quiet_window)
        quiet_window["first_attempt"] = first
        second = quiet_window["tilt_shift"]
        if second is not None and second["flagged"]:
            print("Polar detected another tilt shift. The setup file records both attempts for review.")
    return rows, interval


def capture_upright_mark(
    inlet, clock, duration, windows, key, prompt, *, contiguous=False,
    quiet_windows=None, repeat_shifted=False, repeated_upright=None, first_upright=None,
):
    def capture(label, message):
        readings, windows[label] = capture_setup_anchor(
            inlet, clock, duration, message, contiguous=contiguous,
            quiet_window=None if quiet_windows is None else quiet_windows.setdefault(label, {}),
            repeat_shifted=repeat_shifted,
        )
        return readings

    if repeated_upright is None:
        return capture(key, prompt)
    attempts = [f"{key}_attempt_{number}" for number in (1, 2, 3)]
    readings = [
        capture(
            label,
            f"Upright attempt {number} of 3. Return to the same supported position and "
            f"breathe normally first. {prompt}",
        )
        for number, label in enumerate(attempts, 1)
    ]
    if first_upright is not None:
        first_upright[key] = readings[0]
    try:
        selected = central_capture_index(readings)
    except ValueError as exc:
        raise SystemExit(f"Could not compare the three {key} marks. {exc}") from exc
    chosen = attempts[selected]
    windows[key] = windows[chosen]
    if quiet_windows is not None:
        quiet_windows[key] = quiet_windows[chosen]
    repeated_upright[key] = chosen
    return readings[selected]


def capture_order_balanced(
    inlet, clock, duration, windows, quiet_windows, *, repeat_shifted=False
):
    from polar_upright_calibration import EQUAL_CAPTURE_WEIGHTING, ORDERS, fit_anchors

    keys = (
        "low",
        "middle",
        "high",
        "reverse_high",
        "reverse_middle",
        "reverse_low",
        "check_low",
        "check_high",
        "check_middle",
    )
    captures, times = [], []
    for index, key in enumerate(keys, 1):
        level = key.split("_")[-1]
        details = quiet_windows.setdefault(key, {})
        readings, windows[key] = capture_setup_anchor(
            inlet,
            clock,
            duration,
            f"Upright mark {index} of {len(keys)}. Breathe comfortably between marks. "
            f"At the settled {level} chest level, press Enter to sample.",
            contiguous=True,
            quiet_window=details,
            repeat_shifted=repeat_shifted,
        )
        if details["median_sample_lsl_s"] is None:
            raise SystemExit(f"No dated Polar samples for {key}. Repeat the setup.")
        times.append(details["median_sample_lsl_s"])
        captures.append(readings)
    try:
        fits, outcome = fit_anchors(
            ORDERS["reversed_order"],
            times[:6],
            captures[:6],
            times[-1],
            captures[-1],
            endpoint_checks=tuple(zip(times[6:8], captures[6:8], strict=True)),
        )
    except ValueError as exc:
        raise SystemExit(f"Upright setup failed. {exc}") from exc
    baseline = fits["final_check"]
    qualified = (
        fits["endpoint_check"] if outcome["endpoints"] != "unqualified" else None
    )
    return (baseline, qualified), {
        "comparison_channels": list(ORDER_BALANCED_LEVELS),
        "baseline_calibration": asdict(baseline) if baseline is not None else None,
        "corrected_calibration": asdict(qualified) if qualified is not None else None,
        "endpoint_selection": outcome["endpoints"],
        "repeated_mark_weighting": EQUAL_CAPTURE_WEIGHTING,
        "middle_check": {key: outcome[key] for key in ("pairs", "final", "fallback")},
    }


def capture_balanced_posture(
    inlet, clock, duration, windows, levels, *, two_lean_sizes=False, stop_failed_repeat=False,
    quiet_windows=None, repeat_shifted=False, repeated_upright=None, first_upright=None,
    robust_fallback=False,
):
    """Capture signed posture examples and an independent repeat for selection."""
    from polar_depth_posture import (
        correction_can_still_pass,
        fit_balanced_posture,
        fit_two_lean_sizes,
    )

    heights = ("low", "middle", "high")

    def mark(key, prompt):
        values, windows[key] = capture_setup_anchor(
            inlet, clock, duration, f"{prompt} When settled, press Enter to sample.", contiguous=True,
            quiet_window=None if quiet_windows is None else quiet_windows.setdefault(key, {}),
            repeat_shifted=repeat_shifted,
        )
        return values

    def sweep(prefix, larger=False):
        poses = {
            name: f"make a larger comfortable lean {cue.removeprefix('slightly ')}" if larger else f"lean {cue}"
            for name, cue in POSTURE_PROMPTS.items()
        }
        captures = {height: {} for height in heights}
        visits = (
            ((height, name) for name in poses for height in heights) if two_lean_sizes
            else ((height, name) for height in heights for name in poses)
        )
        for height, name in visits:
            if not two_lean_sizes:
                prompt = ("Return upright and breathe normally before this mark. When ready, "
                          f"hold a comfortable {height} chest level and {poses[name]}.")
            elif height == "low":
                prompt = ("Return upright and breathe normally before this group. When ready, "
                          f"{poses[name]} and stay in this lean for three marks. "
                          "Capture your comfortable low chest level.")
            else:
                prompt = ("Stay in the same lean and breathe normally between marks. "
                          f"Capture your comfortable {height} chest level.")
            captures[height][name] = mark(f"{prefix}_{height}_{name}", prompt)
        return list(captures.values())

    setup = sweep("fit_near" if two_lean_sizes else "fit")
    far = sweep("fit_far", larger=True) if two_lean_sizes else None
    repeat_levels = [
        capture_upright_mark(
            inlet, clock, duration, windows, f"repeat_{height}",
            f"Return upright and repeat the comfortable {height} level. When settled, press Enter to sample.",
            contiguous=True, quiet_windows=quiet_windows, repeat_shifted=repeat_shifted,
            repeated_upright=repeated_upright, first_upright=first_upright,
        )
        for height in heights
    ]
    if two_lean_sizes:
        def fit(repeat_near, repeat_far):
            models, report = fit_two_lean_sizes(
                levels, setup, far, repeat_levels, repeat_near, repeat_far, robust_fallback=robust_fallback
            )
            can_continue = correction_can_still_pass(report)
            if first_upright is not None:
                first_model, first_mapping, first_error = None, None, None
                try:
                    first_models, first_check = fit_two_lean_sizes(
                        [first_upright[height] for height in heights], setup, far,
                        [first_upright[f"repeat_{height}"] for height in heights],
                        repeat_near, repeat_far, robust_fallback=robust_fallback,
                    )
                except ValueError as exc:
                    first_error = str(exc)
                else:
                    selected = first_check["selected"]
                    first_model = first_models[selected]
                    first_mapping = TWO_LEAN_SIZES_LEVELS[tuple(first_models).index(selected)]
                    can_continue |= correction_can_still_pass(first_check)
                chosen = report["selected"]
                report["repeated_upright_mapping"] = TWO_LEAN_SIZES_LEVELS[tuple(models).index(chosen)]
                report["first_upright"] = {
                    "mapping": first_mapping,
                    "calibration": asdict(first_model) if first_model is not None else None,
                    "setup_error": first_error,
                }
                if robust_fallback and first_error is None:
                    report["first_upright"]["robust_lean_fallback"] = first_check["robust_lean_fallback"]
                models["first_upright"] = first_model
                models["repeated_upright"] = models[chosen]
            return models, {**report, "capture_order": "lean_then_level"}, can_continue

        if stop_failed_repeat:
            repeat_far = sweep("repeat_far", larger=True)
            models, report, can_continue = fit(None, repeat_far)
            if not can_continue:
                print("The larger repeat ruled out all corrections. Using direct tilt.")
                return models, report
            repeat_near = sweep("repeat_near")
        else:
            repeat_near = sweep("repeat_near")
            repeat_far = sweep("repeat_far", larger=True)
        models, report, _ = fit(repeat_near, repeat_far)
        return models, report
    return fit_balanced_posture(levels, setup, repeat_levels, sweep("repeat"))


def step_readouts(readouts, inference):
    levels = [
        branch.step(inference) if branch is not None else None for branch in readouts
    ]
    if any(
        branch is not None and value is None
        for branch, value in zip(readouts, levels, strict=True)
    ):
        return [None] * len(readouts)
    return levels


def live(
    inlet,
    outlet,
    clock,
    writer,
    readout,
    duration,
    *,
    comparison=None,
    packet_log=None,
    packet_tick_log=False,
    sensor_calibration=None,
    osc_rate=None,
    output_hz=OUTPUT_HZ,
    height_check=None,
):
    started = clock()
    interval = 1 / output_hz
    readouts = (readout,) if comparison is None else comparison[1]
    available = tuple(branch for branch in readouts if branch is not None)
    active = readouts.index(readout)
    cadence = PacketCadence(osc_rate) if osc_rate is not None else None
    missing = float("nan")
    while duration is None or clock() - started < duration:
        scheduled = clock()
        if packet_log is not None:
            batch = inlet.pull_packets()
            for packet in batch:
                if sensor_calibration is not None:
                    packet = sensor_calibration.correct_packet(packet)
                for branch in readouts:
                    branch.observe_packet(packet)
                if not packet_tick_log:
                    packet_log.writerow(
                        (packet.received_s, packet.sensor_ns, len(packet.xyz_mg))
                    )
        elif cadence is not None:
            for packet in inlet.pull_packets():
                status = cadence.check(packet)
                if status == "out_of_order":
                    continue
                if status != "confirmed":
                    for branch in available:
                        branch.clear_input()
                    continue
                stamps = packet.received_s + np.arange(1 - len(packet.xyz_mg), 1) / osc_rate
                for branch in available:
                    branch.observe(packet.received_s, stamps, packet.xyz_mg)
        else:
            samples, stamps = inlet.pull_chunk(timeout=0, max_samples=512)
            if stamps:
                received = clock()
                for branch in available:
                    branch.observe(received, stamps, samples)
        inference = clock()
        levels = step_readouts(readouts, inference)
        level = levels[active]
        if height_check is not None:
            height, markers, trace = height_check
            events, stamps = markers.pull_chunk(timeout=0)
            received = clock()
            for marked, row in zip(stamps, events, strict=True):
                height.accept(marked, row[0], received)
        emitted = clock()
        if height_check is not None:
            height.observe(emitted, level)
            trace.push_sample([height.offset, height.sequence], timestamp=emitted)
            if level is not None:
                level += height.offset
        outlet.push_sample(
            [
                missing if level is None else level,
                missing if readout.sample_time is None else readout.sample_time,
                missing if readout.received is None else readout.received,
                inference,
            ],
            timestamp=emitted,
        )
        if comparison is not None:
            comparison[0].push_sample(
                [missing if value is None else value for value in levels],
                timestamp=emitted,
            )
        writer.writerow((emitted, "polar", "" if level is None else level, ""))
        if packet_log is not None and packet_tick_log:
            packet_log.writerows(
                (packet.received_s, packet.sensor_ns, len(packet.xyz_mg), inference)
                for packet in batch
            )
        time.sleep(max(0.0, scheduled + interval - clock()))


def main(args):
    import pylsl

    setup_path = args.csv.with_suffix(".setup.json")
    mode = args.comparison_mode
    packet_path = args.csv.with_suffix(".packets.csv")
    if (
        args.csv.exists()
        or setup_path.exists()
        or (mode in OSC_MODES and packet_path.exists())
        or (mode in REST_GAIN_MODES and args.csv.with_suffix(".rests.jsonl").exists())
    ):
        raise SystemExit(
            "Use a new session filename. Existing recordings are preserved."
        )
    raw_osc_id = f"{args.csv.stem}-raw-acc" if args.record_raw_osc else None
    sensor_calibration = None
    if args.osc_acc_address is not None:
        import polar_packet_readout as packet_mode

        if args.rotor_sensor_calibration is not None:
            try:
                sensor_calibration = packet_mode.SensorCalibration.from_report(
                    json.loads(args.rotor_sensor_calibration.read_bytes())
                )
            except (OSError, KeyError, TypeError, ValueError) as error:
                raise SystemExit(
                    f"Invalid rotor sensor calibration: {error}"
                ) from error
        sample_rate = args.osc_acc_rate
        axis_source = args.osc_acc_address
        inlet = packet_mode.PolarOscInlet(
            axis_source,
            sample_rate,
            pylsl.local_clock,
            port=args.osc_port,
            capture=start_capture(raw_osc_id) if raw_osc_id else None,
        )
    else:
        sources = pylsl.resolve_byprop("name", args.stream, timeout=3.0)
        if len(sources) != 1:
            raise SystemExit("Expected one LSL stream with the specified name")
        spec = sources[0]
        if (
            spec.type() != "Accelerometer"
            or spec.channel_count() != 3
            or spec.nominal_srate() <= 0
        ):
            raise SystemExit("Expected the three-axis Polar H10 Accelerometer stream")
        sample_rate, axis_source = spec.nominal_srate(), spec.name()
        inlet = pylsl.StreamInlet(
            spec, max_buflen=1, processing_flags=pylsl.proc_clocksync
        )
        inlet.open_stream(timeout=3.0)

    def make_outlet(name, kind, labels, source_id):
        info = pylsl.StreamInfo(
            name, kind, len(labels), 0, pylsl.cf_double64, source_id
        )
        channels = info.desc().append_child("channels")
        for label in labels:
            channel = channels.append_child("channel")
            channel.append_child_value("label", label)
            channel.append_child_value(
                "unit", "seconds" if label.endswith("_s") else "normalized"
            )
        return pylsl.StreamOutlet(info)

    outlet = make_outlet(OUTLET_NAME, "PolarControl", OUTLET_LABELS, args.csv.stem)
    comparison_id = f"{args.csv.stem}-comparison"
    comparison_outlet = (
        make_outlet(
            COMPARISON_NAME, COMPARISON_TYPE, COMPARISON_MODES[mode], comparison_id
        )
        if mode is not None
        else None
    )
    levels, windows = [], {}
    quiet_windows = (
        {} if args.quieter_anchor_window or mode == ORDER_BALANCED_MODE else None
    )
    repeated_upright = {} if args.repeat_upright_anchors else None
    first_upright = {} if mode == UPRIGHT_COMPARISON_MODE else None
    marker_inlet = height_check = None
    try:
        if args.height_check_marker_id:
            sources = pylsl.resolve_byprop("source_id", args.height_check_marker_id, timeout=3.0)
            if (
                len(sources) != 1
                or sources[0].type() != MARKER_STREAM_TYPE
                or sources[0].channel_count() != 1
                or sources[0].hostname().casefold() != socket.gethostname().casefold()
            ):
                raise SystemExit("Expected the operator marker outlet on this tracker PC")
            marker_inlet = pylsl.StreamInlet(sources[0], recover=False)
            marker_inlet.open_stream(timeout=3.0)
            height_trace_id = f"{args.csv.stem}-height-check"
            trace = make_outlet(
                "respyra_polar_height_check", HEIGHT_TRACE_TYPE,
                HEIGHT_TRACE_LABELS, height_trace_id,
            )
            height_check = (
                HeightCheck(args.height_check_method, plan=args.height_check_plan),
                marker_inlet, trace,
            )
            print(f"LSL height check ready: {height_trace_id}.")
        print(f"LSL output ready: {OUTLET_NAME}.")
        if comparison_outlet is not None:
            print(f"LSL comparison ready: {COMPARISON_NAME}.")
        if raw_osc_id is not None:
            print(f"LSL raw packet capture ready: {RAW_ACC_NAME} ({raw_osc_id}).")
        if mode in TWO_BREATH_MODES:
            run_two_breath(
                args,
                inlet,
                outlet,
                comparison_outlet,
                pylsl.local_clock,
                capture_anchor,
                comparison_id,
                raw_osc_id=raw_osc_id,
            )
            return
        if mode == "magnitude":
            input(
                "Press Enter to begin 20 seconds of Polar-only setup. "
                "Breathe comfortably at a pace you choose."
            )
            magnitude_rows, windows["magnitude"] = capture_anchor(
                inlet, pylsl.local_clock, MAGNITUDE_CAPTURE_S, contiguous=True
            )
        for label in () if mode == ORDER_BALANCED_MODE else ("low", "middle", "high"):
            prompt = (
                f"At the marked {label} drum position, press Enter to sample."
                if args.rotor_axis_setup
                else f"At the comfortable {label} chest level, press Enter to sample."
            )
            readings = capture_upright_mark(
                inlet,
                pylsl.local_clock,
                args.anchor_s,
                windows,
                label,
                prompt,
                contiguous=args.rotor_axis_setup
                or mode in ("magnitude", *POSTURE_SETUP_MODES, *PACKET_MODES),
                quiet_windows=quiet_windows,
                repeat_shifted=args.repeat_shifted_anchors,
                repeated_upright=repeated_upright,
                first_upright=first_upright,
            )
            levels.append(readings)
        comparison = summary = None
        if mode == ORDER_BALANCED_MODE:
            models, summary = capture_order_balanced(
                inlet,
                pylsl.local_clock,
                args.anchor_s,
                windows,
                quiet_windows,
                repeat_shifted=args.repeat_shifted_anchors,
            )
            if summary["endpoint_selection"] == "unqualified":
                print(
                    "The fresh upright marks did not qualify an endpoint-checked calibration."
                )
            if all(model is None for model in models):
                raise SystemExit(
                    "The upright setup did not produce a valid mapping. Repeat the setup."
                )
            default_mapping = ORDER_BALANCED_LEVELS[int(models[0] is None)]
            paired_readouts = tuple(
                CausalReadout(model, sample_rate) if model is not None else None
                for model in models
            )
        elif mode in POSTURE_SETUP_MODES:
            models, summary = capture_balanced_posture(
                inlet, pylsl.local_clock, args.anchor_s, windows, levels,
                two_lean_sizes=mode in TWO_LEAN_MODES,
                stop_failed_repeat=args.stop_failed_repeat,
                quiet_windows=quiet_windows,
                repeat_shifted=args.repeat_shifted_anchors,
                repeated_upright=repeated_upright,
                first_upright=first_upright,
                robust_fallback=args.robust_lean_fallback,
            )
            channels = COMPARISON_MODES[mode]
            labels = dict(zip(models, channels, strict=True))
            default_mapping = channels[-1] if mode == UPRIGHT_COMPARISON_MODE else labels[summary["selected"]]
            summary["comparison_channels"] = list(channels)
            if summary.get("table_setup_error"):
                print(f"Two-lean-size mapping unavailable. {summary['table_setup_error']}")
            if summary.get("robust_lean_fallback", {}).get("status") == "selected":
                print("The robust lean fit passed the independent setup check.")
            paired_readouts = tuple(
                CausalReadout(model, sample_rate) if model is not None else None
                for model in models.values()
            )
        elif mode == "posture":
            posture = {}
            for label, cue in POSTURE_PROMPTS.items():
                input(
                    f"Return upright, then lean {cue} at the same comfortable middle chest level. "
                    "When settled, press Enter to sample."
                )
                posture[label], windows[label] = capture_anchor(
                    inlet, pylsl.local_clock, args.anchor_s
                )
            outer_postures = None
            if args.posture_depth_check:
                outer_postures = {}
                for target, depth in ((0, "low"), (1, "high")):
                    outer_postures[target] = {}
                    for label in ("lean_forward", "lean_left"):
                        cue = POSTURE_PROMPTS[label]
                        name = f"{depth}_{label}"
                        input(
                            f"Return upright, then lean {cue} at the comfortable {depth} chest level. "
                            "When settled, press Enter to sample."
                        )
                        outer_postures[target][name], windows[name] = capture_anchor(
                            inlet, pylsl.local_clock, args.anchor_s
                        )
            _, summary = fit_posture_calibration(
                levels, posture, outer_postures=outer_postures
            )
            direct = ThreeLevelCalibration(**summary["baseline_calibration"])
            corrected_meta = summary["corrected_calibration"]
            corrected = (
                ThreeLevelCalibration(**corrected_meta)
                if corrected_meta is not None
                else None
            )
            default_mapping = COMPARISON_LEVELS[int(summary["correction_selected"])]
            paired_readouts = (
                CausalReadout(direct, sample_rate),
                CausalReadout(corrected, sample_rate)
                if corrected is not None
                else None,
            )
        elif mode == "magnitude":
            try:
                direct, corrected, correction, summary = fit_magnitude_calibration(
                    magnitude_rows, levels, sample_rate
                )
            except ValueError as exc:
                raise SystemExit(f"Magnitude setup failed. {exc}") from exc
            default_mapping = MAGNITUDE_LEVELS[1]
            paired_readouts = (
                CausalReadout(direct, sample_rate, smoothing_s=MAGNITUDE_SMOOTHING_S),
                CausalReadout(
                    corrected,
                    sample_rate,
                    smoothing_s=MAGNITUDE_SMOOTHING_S,
                    correction=correction,
                ),
            )
        elif mode in PACKET_MODES:
            default_mapping = PACKET_LEVELS[0]
            summary = {
                "transport": "Polar Stream Mini raw ACC OSC on loopback",
                "udp_port": args.osc_port,
                "osc_address": axis_source,
                "packet_log": packet_path.name,
                "sample_time_s": "local OSC receipt time proxy",
                "age_clock": "local time since OSC reception",
                "max_age_s": packet_mode.MAX_AGE_S,
            }
            if mode == LOWER_SITE_MODE:
                input(
                    "Press Enter for 35 seconds of comfortable uncued breathing in the same posture."
                )
                axis = np.eye(3)["xyz".index(args.lower_site_axis)]
                try:
                    rows, windows["lower_site_range"] = capture_lower_site_range(
                        inlet, pylsl.local_clock
                    )
                    calibration = {
                        str(width): fit_lower_site_scale(
                            rows[:, column], axis, levels[0], levels[2]
                        )
                        for column, width in enumerate(LOWER_SITE_WINDOWS_MS)
                    }
                except ValueError as exc:
                    raise SystemExit(f"Lower-site setup failed. {exc}") from exc
                default_mapping = LOWER_SITE_LEVELS[-1]
                summary.update(
                    comparison_channels=list(LOWER_SITE_LEVELS),
                    nominal_axis=args.lower_site_axis,
                    range_ticks=len(rows),
                    trailing_average_ms=list(LOWER_SITE_WINDOWS_MS),
                    calibrations={
                        width: asdict(model) for width, model in calibration.items()
                    },
                )
            else:
                calibration = ThreeLevelCalibration.fit(
                    *levels,
                    rotor_axis=args.rotor_axis_setup,
                    sensor_calibration=sensor_calibration,
                )
            paired_readouts = packet_mode.packet_readouts(
                calibration, sample_rate, mode
            )
            if mode not in DIRECT_PACKET_MODES:
                summary.update(
                    slope_clock="Polar device nanoseconds",
                    history_packets=packet_mode.HISTORY,
                    advance_s=packet_mode.ADVANCE_S,
                    correction_limit_setup_spans=packet_mode.LIMIT,
                    smoothing_s=packet_mode.SMOOTHING_S,
                )
                if mode != LOWER_SITE_MODE:
                    summary["trailing_average_s"] = packet_mode.AVERAGE_S
            if raw_osc_id is not None:
                summary["packet_inference_logged"] = True
            if mode == "packet_short":
                summary.update(
                    comparison_channels=list(SHORT_PACKET_LEVELS),
                    short_average_s=paired_readouts[-1].short_block_s,
                    short_trend_blocks=packet_mode.SHORT_BLOCKS,
                    short_advance_s=paired_readouts[-1].short_block_s / 2,
                )
            elif mode in DIRECT_PACKET_MODES:
                default_mapping = PACKET_AVERAGE_LEVELS[0]
                summary.update(
                    comparison_channels=list(COMPARISON_MODES[mode]),
                    short_average_s=paired_readouts[0].short_block_s,
                    terminal_average_samples=paired_readouts[1].terminal_count,
                    terminal_average_s=paired_readouts[1].terminal_count / sample_rate,
                )
                if mode == "packet_hold":
                    count = paired_readouts[2].terminal_count
                    summary.update(
                        hold_average_samples=count, hold_average_s=count / sample_rate
                    )
        else:
            calibration = ThreeLevelCalibration.fit(
                *levels, rotor_axis=args.rotor_axis_setup
            )
            readout = CausalReadout(calibration, sample_rate)
        if mode is not None:
            chosen = (
                default_mapping
                if args.feedback_mapping == "setup-choice"
                else args.feedback_mapping
            )
            readout = paired_readouts[COMPARISON_MODES[mode].index(chosen)]
            if readout is None:
                raise SystemExit(
                    "The marked setup did not produce a valid corrected mapping"
                    if mode != ORDER_BALANCED_MODE
                    else f"The marked setup did not qualify {chosen}."
                )
            summary["feedback_mapping"] = chosen
            comparison = comparison_outlet, paired_readouts
            print(f"Selected feedback mapping {chosen}.")
        calibration = readout.calibration
        gaps = calibration.anchor_gaps_degrees
        if np.any(gaps < args.min_anchor_gap_deg):
            raise SystemExit(
                f"Measured adjacent setup gaps {gaps[0]:.2f}° and {gaps[1]:.2f}°. "
                f"Both must reach {args.min_anchor_gap_deg:g}°. Refit and repeat setup."
            )
        setup = {
            "axis_stream": axis_source,
            "sample_rate_hz": sample_rate,
            "output_hz": args.output_hz,
            "windows_lsl_s": windows,
            "calibration": asdict(calibration),
            "min_anchor_gap_deg": args.min_anchor_gap_deg,
        }
        if quiet_windows is not None:
            setup["quiet_anchor_windows_lsl_s"] = quiet_windows
        if repeated_upright is not None:
            setup["upright_repeat_selection"] = repeated_upright
        if raw_osc_id is not None:
            setup["raw_osc_source_id"] = raw_osc_id
        if height_check is not None:
            setup["live_height_check"] = {
                "method": args.height_check_method,
                "marker_source_id": args.height_check_marker_id,
                "trace_source_id": height_trace_id,
            }
            if args.height_check_plan is not None:
                setup["live_height_check"]["plan"] = args.height_check_plan
        if args.rotor_axis_setup:
            setup["calibration_geometry"] = "rotor_axis"
            setup["rotor_anchors_mg"] = [np.asarray(rows).tolist() for rows in levels]
        if sensor_calibration is not None:
            setup["rotor_sensor_calibration"] = sensor_calibration.as_report()
        if summary is not None:
            setup[f"{mode}_check"] = summary
            setup["comparison_source_id"] = comparison_id
        with setup_path.open("x", encoding="utf-8") as file:
            json.dump(setup, file, indent=2)
        with ExitStack() as stack:
            file = stack.enter_context(
                args.csv.open("x", newline="", encoding="utf-8", buffering=1)
            )
            packet_log = None
            if mode in PACKET_MODES:
                packet_file = stack.enter_context(
                    packet_path.open("x", newline="", encoding="utf-8", buffering=1)
                )
                packet_log = csv.writer(packet_file)
                packet_log.writerow(
                    packet_mode.PACKET_TICK_COLUMNS
                    if raw_osc_id
                    else packet_mode.PACKET_LOG_COLUMNS
                )
                inlet.flush()
            writer = csv.writer(file)
            writer.writerow(("time_s", "source", "level", "clipped"))
            print("Tracking. Press Ctrl+C to finish.")
            live(
                inlet,
                outlet,
                pylsl.local_clock,
                writer,
                readout,
                args.duration_s,
                comparison=comparison,
                packet_log=packet_log,
                packet_tick_log=raw_osc_id is not None,
                sensor_calibration=sensor_calibration,
                osc_rate=sample_rate
                if args.osc_acc_address is not None
                and mode in (*POSTURE_SETUP_MODES, ORDER_BALANCED_MODE)
                else None,
                output_hz=args.output_hz,
                height_check=height_check,
            )
    except KeyboardInterrupt:
        print("Recording stopped.")
    finally:
        inlet.close_stream()
        if marker_inlet is not None:
            marker_inlet.close_stream()


def arguments(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--stream", help="exact Polar acceleration LSL stream name")
    source.add_argument(
        "--osc-acc-address", help="exact Polar Stream Mini raw ACC OSC address"
    )
    cli.add_argument(
        "--osc-acc-rate",
        type=int,
        choices=(25, 50, 100, 200),
        help="configured native ACC rate in Hz",
    )
    cli.add_argument(
        "--osc-port",
        type=int,
        help="local Polar Stream Mini OSC destination port (default 9000)",
    )
    cli.add_argument(
        "--record-raw-osc",
        action="store_true",
        help="publish the original received OSC packets to an LSL recording outlet",
    )
    cli.add_argument(
        "--output-hz",
        type=int,
        choices=(OUTPUT_HZ, 50),
        default=OUTPUT_HZ,
        help="feedback updates per second (50 is available for three-level OSC setups)",
    )
    cli.add_argument("--csv", required=True, type=Path, help="new Polar emission CSV")
    cli.add_argument("--anchor-s", type=float, default=1.5)
    cli.add_argument(
        "--rotor-axis-setup",
        action="store_true",
        help="fit the drum's rotation plane from the three Polar-only marks",
    )
    cli.add_argument(
        "--rotor-sensor-calibration",
        type=Path,
        help="frozen XYZ calibration JSON from this H10's stationary capture audit",
    )
    cli.add_argument(
        "--min-anchor-gap-deg",
        type=float,
        default=0.0,
        help="optional minimum angle between each adjacent pair of setup levels",
    )
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument(
        "--short-packet-comparison",
        dest="comparison_mode",
        action="store_const",
        const="packet_short",
        help="record the shorter packet readouts alongside the existing two",
    )
    modes.add_argument(
        "--packet-average-comparison",
        dest="comparison_mode",
        action="store_const",
        const="packet_averages",
        help="record the direct 30 ms and 60 ms Polar packet averages",
    )
    modes.add_argument(
        "--packet-hold-comparison",
        dest="comparison_mode",
        action="store_const",
        const="packet_hold",
        help="record the direct 30, 60 and 120 ms Polar packet averages",
    )
    modes.add_argument(
        "--lower-site-packet-comparison",
        dest="comparison_mode",
        action="store_const",
        const=LOWER_SITE_MODE,
        help="record smoothed 60 and 120 ms averages with and without bounded lead",
    )
    cli.add_argument(
        "--lower-site-axis", choices=("x", "y", "z"),
        help="head-to-foot H10 axis for lower-site setup (default x)",
    )
    cli.add_argument("--height-check-marker-id", help="opt in to live correction using this local operator marker source")
    cli.add_argument("--height-check-method", choices=HEIGHT_CHECK_METHODS,
                     help="height correction rule (default agreeing-cycle)")
    cli.add_argument("--height-check-plan", type=Path,
                     help="ordered JSON display assignments for comparison in one recording")
    modes.add_argument(
        "--two-breath-setup",
        dest="comparison_mode",
        action="store_const",
        const="two_breath",
        help="use 30 s unpaced range and two 10 s paced breaths from Mini OSC packets",
    )
    modes.add_argument(
        "--rest-adjusted-setup",
        dest="comparison_mode",
        action="store_const",
        const="stage_centers",
        help="use 30 s of range, 180 s of uncued rest and two paced breaths to compare range and paced midpoints",
    )
    modes.add_argument(
        "--pause-augmented-setup",
        dest="comparison_mode",
        action="store_const",
        const="pause_augmented",
        help="use the same 30 s range, 180 s rest and two paced breaths to compare timing fits with and without simulated setup pauses",
    )
    modes.add_argument(
        "--normal-midpoint-setup",
        dest="comparison_mode",
        action="store_const",
        const="normal_midpoint",
        help="use a designated normal-depth pair of paced breaths to set the pause-trained height offset",
    )
    modes.add_argument(
        "--hold-stable-setup",
        dest="comparison_mode",
        action="store_const",
        const="hold_stable",
        help="compare normal-midpoint feedback with a readout kept within 0.05 setup spans of the current H10 packet's steady level",
    )
    modes.add_argument(
        "--rest-gain-setup",
        dest="comparison_mode",
        action="store_const",
        const="rest_gain",
        help="compare normal-midpoint feedback and a positive setup gain aligned to explicitly marked ten-second rests",
    )
    modes.add_argument(
        "--vibration-setup",
        dest="comparison_mode",
        action="store_const",
        const="vibration",
        help="record rest-gain feedback and its optional vibration correction from 100 Hz H10 packets",
    )
    modes.add_argument(
        "--posture-correction-setup",
        dest="comparison_mode",
        action="store_const",
        const=POSTURE_MODE,
        help="record vibration tilt and both chest-only posture corrections from 100 Hz H10 packets",
    )
    modes.add_argument(
        "--pose-step-setup",
        dest="comparison_mode",
        action="store_const",
        const=POSE_STEP_MODE,
        help="record the confirmed sideways half correction from 100 Hz H10 packets",
    )
    modes.add_argument(
        "--pose-midpoint-setup",
        dest="comparison_mode",
        action="store_const",
        const=POSE_MIDPOINT_MODE,
        help="record both original and midpoint-shifted sideways corrections",
    )
    modes.add_argument(
        "--projection-matched-timing",
        dest="comparison_mode",
        action="store_const",
        const="projection_matched",
        help="compare two-breath calibrated gain with a timing correction fitted to that same tilt projection",
    )
    modes.add_argument(
        "--posture-setup",
        dest="comparison_mode",
        action="store_const",
        const="posture",
        help="sample four marked leans during setup",
    )
    modes.add_argument(
        "--balanced-posture-setup",
        dest="comparison_mode",
        action="store_const",
        const=BALANCED_POSTURE_MODE,
        help="fit signed leans at three chest levels and check the mapping on a separate repeat",
    )
    modes.add_argument(
        "--two-lean-sizes-setup",
        dest="comparison_mode",
        action="store_const",
        const=TWO_LEAN_SIZES_MODE,
        help="fit and check small and larger comfortable leans at three chest levels",
    )
    modes.add_argument(
        "--magnitude-setup",
        dest="comparison_mode",
        action="store_const",
        const="magnitude",
        help="fit Polar-only acceleration magnitude correction before the three level anchors",
    )
    modes.add_argument(
        "--order-balanced-setup",
        dest="comparison_mode",
        action="store_const",
        const=ORDER_BALANCED_MODE,
        help="compare upright calibration with and without fresh low and high checks",
    )
    cli.add_argument(
        "--posture-depth-check",
        action="store_true",
        help="include low and high chest levels in the posture calibration",
    )
    cli.add_argument(
        "--stop-failed-repeat",
        action="store_true",
        help="skip smaller repeat leans if the larger ones rule out every correction for automatic feedback",
    )
    cli.add_argument(
        "--quieter-anchor-window",
        action="store_true",
        help="fit each two-lean-size mark from the quieter of its first and last one-second windows",
    )
    cli.add_argument(
        "--repeat-shifted-anchors",
        action="store_true",
        help="prompt for one repeat if a setup mark separates into two distinct tilt levels",
    )
    cli.add_argument(
        "--repeat-upright-anchors",
        action="store_true",
        help="take three independent captures for each upright fitting and qualification mark",
    )
    cli.add_argument(
        "--compare-upright-anchors",
        action="store_true",
        help="record first-attempt and repeated upright setups on the same Polar output ticks",
    )
    cli.add_argument(
        "--robust-lean-fallback",
        action="store_true",
        help="try a robust lean table when the ordinary table does not win the repeat check",
    )
    cli.add_argument("--duration-s", type=float)
    cli.add_argument(
        "--feedback-mapping",
        choices=(
            "setup-choice",
            *dict.fromkeys(
                label
                for labels in COMPARISON_MODES.values()
                for label in labels
                if label != POSE_STEP_SIDE
            ),
        ),
        default="setup-choice",
        help="choose which of the paired readouts appears in the live display",
    )
    args = cli.parse_args(argv)
    if args.compare_upright_anchors:
        if args.comparison_mode != TWO_LEAN_SIZES_MODE:
            cli.error("--compare-upright-anchors requires --two-lean-sizes-setup")
        args.comparison_mode = UPRIGHT_COMPARISON_MODE
        args.repeat_upright_anchors = True
    if args.osc_acc_address is not None:
        if args.osc_acc_rate is None or args.comparison_mode not in (
            None,
            *POSTURE_SETUP_MODES,
            ORDER_BALANCED_MODE,
            *OSC_MODES,
        ):
            cli.error(
                "OSC input needs --osc-acc-rate and a packet, two-breath, or posture comparison setup"
            )
        if (
            not args.osc_acc_address.startswith("/")
            or not 1 <= (9000 if args.osc_port is None else args.osc_port) <= 65535
        ):
            cli.error(
                "Specify an OSC address beginning with / and a port from 1 through 65535"
            )
        args.osc_port = 9000 if args.osc_port is None else args.osc_port
        args.comparison_mode = args.comparison_mode or "packet"
    elif args.comparison_mode in TWO_BREATH_MODES:
        cli.error("Two-breath comparisons require --osc-acc-address and --osc-acc-rate")
    elif args.comparison_mode in ("packet_short", *DIRECT_PACKET_MODES, LOWER_SITE_MODE):
        cli.error("Packet comparisons require --osc-acc-address and --osc-acc-rate")
    elif args.osc_acc_rate is not None or args.osc_port is not None:
        cli.error("--osc-acc-rate and --osc-port require --osc-acc-address")
    if args.record_raw_osc and args.osc_acc_address is None:
        cli.error("--record-raw-osc requires --osc-acc-address")
    if args.comparison_mode == LOWER_SITE_MODE:
        if (
            args.osc_acc_rate != LOWER_SITE_RATE_HZ
            or args.output_hz != OUTPUT_HZ
            or args.rotor_axis_setup
        ):
            cli.error(
                "The lower-site comparison needs 200 Hz Polar input and 10 Hz output with a chest mount"
            )
        args.lower_site_axis = args.lower_site_axis or "x"
    elif args.lower_site_axis is not None:
        cli.error("--lower-site-axis requires --lower-site-packet-comparison")
    if args.output_hz != OUTPUT_HZ and args.comparison_mode not in PACKET_MODES:
        cli.error("--output-hz 50 requires a three-level OSC packet setup")
    if args.rotor_axis_setup and args.comparison_mode not in (None, *PACKET_MODES):
        cli.error(
            "--rotor-axis-setup requires the plain three-level or OSC packet setup"
        )
    if args.rotor_sensor_calibration is not None and (
        not args.rotor_axis_setup or args.comparison_mode not in PACKET_MODES
    ):
        cli.error(
            "--rotor-sensor-calibration requires --rotor-axis-setup and OSC packets"
        )
    requested = args.feedback_mapping
    if args.height_check_marker_id is not None:
        if (
            not args.height_check_marker_id
            or args.comparison_mode != LOWER_SITE_MODE
            or requested not in ("setup-choice", LOWER_SITE_LEVELS[-1])
        ):
            cli.error("A live height check needs the lower-site 120 ms lead mapping and a local marker source")
        args.height_check_method = args.height_check_method or "agreeing-cycle"
    elif args.height_check_method is not None or args.height_check_plan is not None:
        cli.error("A height-check method or plan requires --height-check-marker-id")
    if args.height_check_plan is not None:
        try:
            plan = json.loads(args.height_check_plan.read_bytes())["blocks"]
            args.height_check_plan = [asdict(block) for block in parse_height_plan(plan)]
        except (OSError, KeyError, TypeError, ValueError) as error:
            cli.error(f"Invalid height-check plan: {error}")
    if args.stop_failed_repeat and (args.comparison_mode not in TWO_LEAN_MODES or requested != "setup-choice"):
        cli.error("--stop-failed-repeat needs --two-lean-sizes-setup and automatic feedback selection")
    allowed = COMPARISON_MODES.get(args.comparison_mode, ())
    if requested != "setup-choice" and requested not in allowed:
        cli.error("--feedback-mapping must match the selected comparison setup")
    vibration_options = {
        "vibration": "--vibration-setup",
        POSTURE_MODE: "--posture-correction-setup",
        POSE_STEP_MODE: "--pose-step-setup",
        POSE_MIDPOINT_MODE: "--pose-midpoint-setup",
    }
    if args.comparison_mode in vibration_options and args.osc_acc_rate != VIBRATION_HZ:
        flag = vibration_options[args.comparison_mode]
        cli.error(f"{flag} needs 100 Hz H10 acceleration")
    if args.posture_depth_check and args.comparison_mode != "posture":
        cli.error("--posture-depth-check requires --posture-setup")
    if args.comparison_mode in TWO_BREATH_MODES and args.min_anchor_gap_deg != 0:
        cli.error(
            "--min-anchor-gap-deg applies to three-level calibration, not two-breath setup"
        )
    if not np.isfinite(args.anchor_s) or args.anchor_s <= 0:
        cli.error("--anchor-s must be positive")
    if (
        args.comparison_mode == ORDER_BALANCED_MODE
        and args.anchor_s <= QUIET_ANCHOR_WINDOW_S
    ):
        cli.error("--order-balanced-setup requires --anchor-s above 1 second")
    if args.quieter_anchor_window and (
        args.comparison_mode not in (*TWO_LEAN_MODES, ORDER_BALANCED_MODE)
        or args.anchor_s <= QUIET_ANCHOR_WINDOW_S
    ):
        cli.error(
            "--quieter-anchor-window requires a supported marked setup and --anchor-s above 1 second"
        )
    if args.repeat_shifted_anchors and not (
        args.quieter_anchor_window or args.comparison_mode == ORDER_BALANCED_MODE
    ):
        cli.error("--repeat-shifted-anchors requires --quieter-anchor-window")
    if args.repeat_upright_anchors and args.comparison_mode not in TWO_LEAN_MODES:
        cli.error("--repeat-upright-anchors requires --two-lean-sizes-setup")
    if args.robust_lean_fallback and args.comparison_mode not in TWO_LEAN_MODES:
        cli.error("--robust-lean-fallback requires --two-lean-sizes-setup")
    if (
        not np.isfinite(args.min_anchor_gap_deg)
        or not 0 <= args.min_anchor_gap_deg < 90
    ):
        cli.error("--min-anchor-gap-deg must be at least zero and below 90")
    if args.duration_s is not None and (
        not np.isfinite(args.duration_s) or args.duration_s <= 0
    ):
        cli.error("--duration-s must be positive")
    return args


if __name__ == "__main__":
    main(arguments())
