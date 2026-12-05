# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Test a fixed single-lean rotation model for Polar-only respiratory level feedback."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import BASE, read_pilots, summarize, uncued_pace
from benchmark_marked_rest_offset import interval
from benchmark_packet_coupling import levels as vibration_levels
from benchmark_polar_only import packet_grid, spans
from benchmark_quiet_levels import PRIMARY
from benchmark_volitional_feedback import OUTCOMES
from polar_gravity_correction import remove_direction
from polar_repeat_setup import (
    HZ,
    MAX_AGE,
    lag_deltas,
    smooth_rows,
    two_cycle_scale,
    unit,
)
from polar_setup_tempo import HOLD, tempo_fits
from polar_vibration import REPLAY_RECIPE
from reconstruct_pilot_feedback import ROOT
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits

VIBRATION = "vibration-corrected tilt"
MODES = ("direct angle", "linear pose projection", "rotation inverse")
NAMES = (BASE, VIBRATION, *MODES, *(f"{m} + timing" for m in MODES))
MIN_SENSITIVITY = 0.5
MIN_SETUP_GAIN = 0.75


def rotation_angle(points, neutral, breath_axis, pose_axis):
    """Undo breathing rotation until gravity lies on the neutral posture arc."""
    posture_height = pose_axis @ neutral
    along_axis = pose_axis @ breath_axis * (points @ breath_axis)
    cosine = points @ pose_axis - along_axis
    sine = -np.cross(breath_axis, points) @ pose_axis
    slope = -np.cross(breath_axis, neutral) @ pose_axis
    if abs(slope) < 1e-8:
        raise ValueError("Breathing and modeled posture are indistinguishable at setup")
    radius = np.hypot(cosine, sine)
    ratio = np.divide(
        posture_height - along_axis,
        radius,
        out=np.full_like(radius, np.nan),
        where=radius > 1e-12,
    )
    phase = np.arctan2(sine, cosine)
    root = phase - np.sign(slope) * np.arccos(np.clip(ratio, -1, 1))
    angle = (root + np.pi) % (2 * np.pi) - np.pi
    return np.where(np.abs(ratio) <= 1 + 8 * np.finfo(float).eps, angle, np.nan)


def posture_angles(points, neutral, breath_axis, pose_axis):
    tangent = np.cross(breath_axis, neutral)
    direct = np.arctan2(points @ tangent, points @ neutral)
    sensitivity = pose_axis @ tangent
    linear = ((points - neutral) @ pose_axis) / sensitivity
    inverse = rotation_angle(points, neutral, breath_axis, pose_axis)
    return direct, linear, inverse


def dominant_pose(neutral, centers):
    # A horizontal rotation around the fitted axis best explains separation of rest medians.
    tangent = centers - (centers @ neutral)[:, None] * neutral
    _, singular, directions = np.linalg.svd(
        tangent - tangent.mean(axis=0), full_matrices=False
    )
    axis = unit(np.cross(neutral, directions[0]))
    share = singular[0] ** 2 / max(1e-12, singular @ singular)
    return axis, float(share)


def preserve_setup_gain(direct, corrected, setup):
    """Retain at least three quarters of signed within-breath setup variation."""
    current, proposed = (a[setup].reshape(2, 10 * HZ) for a in (direct, corrected))
    current = current - current.mean(axis=1, keepdims=True)
    power = np.sum(current**2)
    if power <= 1e-12:
        raise ValueError(
            "The direct setup did not give readable within-breath variation"
        )
    proposed = proposed - proposed.mean(axis=1, keepdims=True)
    gain = float(np.sum(current * proposed) / power)
    weight = 1.0 if gain >= MIN_SETUP_GAIN else (1 - MIN_SETUP_GAIN) / (1 - gain)
    return direct + weight * (corrected - direct), gain, weight


def freeze_scale(angle, cue, setup, *, timing):
    """Positive scale from two completed setup breaths and optional static-zero lag terms."""
    anchor_gain, anchor_center = two_cycle_scale(angle[setup], cue)
    if anchor_gain is None:
        raise ValueError("The normal setup did not give a readable angle span")
    level = anchor_gain * (angle - anchor_center)
    if timing:
        points = np.column_stack((level, np.zeros(len(level))))
        taps = tempo_fits(points[setup], cue, np.array([1.0, 0.0]))[HOLD]
        for part in spans(np.isfinite(level)):
            level[part] += lag_deltas(points[part]) @ taps
        gain, center = two_cycle_scale(level[setup], cue)
        if gain is None:
            raise ValueError("The timed normal setup did not give a readable span")
        level = gain * (level - center)
    level[: setup.stop] = np.nan
    return 0.5 + level


def build_levels(streams, timeline, parent, tracker, settings, pose_diagnostics):
    clock = timeline.clock
    xyz, fresh, _ = packet_grid(timeline.packet, timeline.xyz, clock, max_age=MAX_AGE)
    orient = np.full_like(xyz, np.nan)
    for part in spans(fresh):
        orient[part] = unit(
            smooth_rows(remove_direction(xyz[part], tracker.axis, tracker.radius, 1))
        )
    start, stop = timeline.periods["pre_baseline"]
    rest = orient[interval(clock, start, stop)][: 180 * HZ]
    if rest.shape != (180 * HZ, 3) or not np.isfinite(rest).all():
        raise ValueError(
            "Expected the complete first 180 seconds of Polar-only baseline"
        )
    centers = unit(np.median(rest.reshape(18, 10 * HZ, 3), axis=1))
    neutral = unit(np.median(centers, axis=0))
    direction = tracker.tangent @ tracker.direction
    tangent = unit(direction - (direction @ neutral) * neutral)
    breath_axis = np.cross(neutral, tangent)
    pose_axis, share = dominant_pose(neutral, centers)
    sensitivity = abs(float(pose_axis @ tangent))
    if sensitivity < MIN_SENSITIVITY:
        direct = np.arctan2(orient @ tangent, orient @ neutral)
        angles = (direct, direct, direct)
        fallback_count = int(fresh.sum())
    else:
        direct, linear, inverse = posture_angles(
            orient, neutral, breath_axis, pose_axis
        )
        angles = (direct, linear, np.where(np.isfinite(inverse), inverse, direct))
        fallback_count = int((fresh & ~np.isfinite(inverse)).sum())
    normal = timeline.windows[settings["gain_setup_trial"] - 1][-2]
    setup = interval(clock, normal, normal + 20)
    direct, *corrected = angles
    corrections = [preserve_setup_gain(direct, a, setup) for a in corrected]
    angles = (direct, *(a for a, _, _ in corrections))
    pose_diagnostics.append(
        {
            "baseline_dominant_variance_fraction": share,
            "separate_breath_sensitivity": sensitivity,
            "fresh_ticks_using_direct_instead_of_inverse": fallback_count,
            "fresh_ticks": int(fresh.sum()),
            "linear_and_inverse_unblended_setup_gain": [g for _, g, _ in corrections],
            "linear_and_inverse_correction_weight": [w for _, _, w in corrections],
        }
    )
    cue = 0.25 * np.sin(0.2 * np.pi * (clock[setup] - normal))
    candidates = [
        freeze_scale(a / tracker.scale, cue, setup, timing=timing)
        for timing in (False, True)
        for a in angles
    ]
    baseline = vibration_levels(
        timeline, streams, parent, settings, tilt_training=True, recipe=REPLAY_RECIPE
    )
    return np.column_stack((baseline, *candidates))


def simulations():
    """Known trunk-then-breath rotations with shifting lean during deep box holds."""
    seconds = np.arange(600) / HZ
    neutral, r = np.eye(3)[[2, 1]]
    pose = unit(np.array([0.8, 0.6, 0]))
    depth = np.deg2rad(
        np.interp(
            seconds,
            [0, 3, 7, 11, 15, 17, 21, 28, 33, 38, 42, 48, 52, 59.9],
            [-2, 6, 6, -5, -5, 2, 2, -2, -2, 7, 7, -6, -6, -1],
        )
    )
    lean = np.deg2rad(
        np.interp(
            seconds,
            [0, 4, 8, 12, 16, 22, 33, 38, 43, 45, 50, 59.9],
            [0, 15, -12, -16, 12, 2, -16, -12, 18, 9, -15, 15],
        )
    )
    span = np.deg2rad(4)
    hold = ((seconds >= 3) & (seconds < 7)) | ((seconds >= 11) & (seconds < 15))
    results = {}
    for offset in (0, 1, -1, 2, -2, 3, -3, 5, -5, 15, -15):
        actual_pose = Rotation.from_rotvec(np.deg2rad(offset) * neutral).apply(pose)
        trunk = Rotation.from_rotvec(lean[:, None] * actual_pose).apply(neutral)
        measured = Rotation.from_rotvec(depth[:, None] * r).apply(trunk)
        angles = posture_angles(measured, neutral, r, pose)
        results[str(offset)] = {
            method: {
                "r": float(np.corrcoef(depth, a)[0, 1]),
                "hold_mae_setup_spans": float(
                    np.mean(abs(a[hold] - depth[hold])) / span
                ),
                "depth_ratio": float(
                    (np.median(a[30:70]) - np.median(a[110:150])) / np.deg2rad(11)
                ),
            }
            for method, a in zip(MODES, angles, strict=True)
        }
    return results


def report(data, replay):
    diagnostics = []

    def build(streams, timeline, parent, tracker, settings):
        return build_levels(streams, timeline, parent, tracker, settings, diagnostics)

    pilots = read_pilots(
        data, replay, build, chronological=True, fixed_columns=range(2, len(NAMES))
    )
    development, _ = summarize(pilots, development=True, names=NAMES)
    reserved, rests = summarize(pilots, development=False, names=NAMES)
    trial_r = np.stack(
        [
            s[:, OUTCOMES.index("r")]
            for rows, _ in pilots
            for repeat, s in rows
            if repeat >= 5
        ]
    )
    for column, name in enumerate(NAMES):
        reserved[name]["trials_at_r_0_90"] = int((trial_r[:, column] >= 0.90).sum())
        reserved[name]["joint_quiet_pass"] = sum(
            int(
                (
                    (row["motion"][:, column] <= PRIMARY)
                    & (row["errors"][:, column] <= PRIMARY)
                ).sum()
            )
            for row in rests
        )
        reserved[name]["uncued_pace"] = uncued_pace(rests, column)
    return {
        "reserved_trials": len(trial_r),
        "setup": diagnostics,
        "development": development,
        "reserved": reserved,
        "simulation": simulations(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
