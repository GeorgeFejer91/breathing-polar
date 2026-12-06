# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "pyxdf==1.17.5", "scikit-learn==1.8.0", "matplotlib==3.10.8", "pandas==3.0.1", "threadpoolctl==3.6.0"]
# ///
"""Compare earlier Polar-only setup profiles as stance and placement change."""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import (
    read_pilots,
    recorded_rest_blocks,
    replay_with_marked_rest,
    summarize,
)
from benchmark_breath_error_components import readout
from benchmark_emowear_transfer import smooth_direction
from benchmark_marked_rest_offset import interval
from benchmark_packet_coupling import pace_in_pilot_rests
from benchmark_polar_correlation import load_trials
from benchmark_polar_only import packet_grid, unit
from benchmark_quiet_levels import PRIMARY
from polar_repeat_setup import HZ, MAX_AGE, repeated_cycle_tangent
from reconstruct_pilot_feedback import ROOT
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits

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


def timeline_rest_marks(streams, timeline):
    times, labels, _ = streams["markers"]
    labels = np.asarray(labels)
    before_trial = dict(
        zip(
            (row[0] for row in timeline.windows),
            zip(
                times[labels == "baseline_start"],
                times[labels == "baseline_end"],
                strict=True,
            ),
            strict=True,
        )
    )
    return before_trial


def pilot_readouts(streams, timeline, parent, tracker, settings, reserved, diagnostics):
    start_profiles = settings["gain_setup_trial"]
    clock = timeline.clock
    before_trial = timeline_rest_marks(streams, timeline)
    xyz, fresh, _ = packet_grid(timeline.packet, timeline.xyz, clock, max_age=MAX_AGE)
    gravity = smooth_direction(np.where(fresh[:, None], xyz, np.nan))
    vibration = readout(streams, timeline, parent, tracker, settings)[:, 1]
    anchored = replay_with_marked_rest(streams, timeline, parent, vibration, settings)
    profiles = []
    cutoff = min(reserved)
    for trial, condition, _, begin, end in timeline.windows:
        if not (start_profiles <= trial < cutoff and condition in NORMAL):
            continue
        rest_start, rest_end = before_trial[trial]
        before = interval(clock, rest_start, rest_end)
        samples = interval(clock, begin, begin + SETUP_S)
        candidate = fit_profile(
            trial,
            end,
            gravity[before],
            gravity[samples],
            vibration[samples],
            clock[samples] - begin,
        )
        if candidate is not None:
            profiles.append(candidate)
    if not profiles or profiles[0].trial != start_profiles:
        raise ValueError(
            "The original gain setup must qualify under the Polar profile checks"
        )
    first = profiles[0]
    result = np.repeat(anchored[:, None], len(METHODS), axis=1)
    comparisons = [
        ("trial", number, *before_trial[number], begin, end)
        for number, _, _, begin, end in timeline.windows
    ]
    comparisons.extend(
        ("rest", name, begin, begin + 10, begin + 10, end)
        for name, begin, end in recorded_rest_blocks(streams, timeline)
    )
    latest_trials, nearest_trials = Counter(), Counter()
    distances = []
    for kind, identifier, rest_start, rest_end, begin, end in comparisons:
        if rest_end < first.completed or rest_end > begin or begin >= end:
            continue
        rest = gravity[interval(clock, rest_start, rest_end)]
        if not np.isfinite(rest).all():
            continue
        target = unit(np.median(rest, axis=0))
        selection = select_profiles(profiles, target, rest_end)
        take = interval(clock, begin, end)
        result[take] = update_levels(
            anchored[take],
            gravity[take],
            rest,
            settings["first_rest"],
            first,
            selection,
            target,
        )
        if kind == "trial" and identifier in reserved:
            _, latest, nearest = selection
            latest_trials[latest.trial] += 1
            nearest_trials[nearest.trial] += 1
            distances.append(
                np.rad2deg(
                    np.arccos(
                        np.clip([latest.pose @ target, nearest.pose @ target], -1, 1)
                    )
                )
            )
    diagnostics.append(
        {
            "profile_trials": [p.trial for p in profiles],
            "profile_relative_height_spans": [
                p.height_span / first.height_span for p in profiles
            ],
            "profile_relative_tilt_spans": [
                p.tilt_span / first.tilt_span for p in profiles
            ],
            "latest_used_on_reserved_trials": dict(latest_trials),
            "nearest_used_on_reserved_trials": dict(nearest_trials),
            "reserved_median_pose_distance_deg": np.median(distances, axis=0).tolist(),
        }
    )
    return result


def pilot_report(data, replay):
    trials = load_trials(replay)
    reserved = [
        {trial.number for trial in trials if trial.pilot == pilot and trial.repeat >= 5}
        for pilot in (1, 2)
    ]
    diagnostics = []

    def build(streams, timeline, parent, tracker, settings):
        return pilot_readouts(
            streams,
            timeline,
            parent,
            tracker,
            settings,
            reserved[len(diagnostics)],
            diagnostics,
        )

    pilots = read_pilots(
        data, replay, build, chronological=True, fixed_columns=range(len(METHODS))
    )
    outcomes, rests = summarize(pilots, False, names=METHODS)
    error, sway = (
        np.concatenate([row[key] for row in rests]) for key in ("errors", "motion")
    )
    for i, method in enumerate(METHODS):
        outcomes[method]["quiet_pass"] = int(
            ((error[:, i] <= PRIMARY) & (sway[:, i] <= PRIMARY)).sum()
        )
        outcomes[method]["pace"] = pace_in_pilot_rests(rests, i)
    return {
        "reserved_paced_trials": sum(
            repeat >= 5 for paced, _ in pilots for repeat, _ in paced
        ),
        "methods": outcomes,
        "profiles_by_pilot": diagnostics,
    }


def simulation():
    pose = np.array([0.0, 0.0, 1.0])
    axis = np.array([1.0, 0.0, 0.0])
    held_levels = np.array([1.4, -0.8, 1.52, -0.92])
    ticks = 4 * HZ
    level = np.repeat(held_levels, ticks)
    lift = 0.05
    rotation = Rotation.from_rotvec(np.deg2rad([22, -15, 0]))
    shifted_pose = rotation.apply(pose)
    unchanged_tilt = np.column_stack(
        (lift * level, np.zeros_like(level), np.sqrt(1 - (lift * level) ** 2))
    )
    turned = rotation.apply(unchanged_tilt)
    remount = Rotation.from_euler("z", 50, degrees=True)
    changed = remount.apply(unchanged_tilt)
    first = Profile(1, 0, pose, axis, lift, 1)
    refit = Profile(2, 10, pose, remount.apply(axis), lift, 1)
    transported_hold = (turned - shifted_pose) @ first.slope(shifted_pose)
    refit_hold = (changed - pose) @ refit.slope(pose)
    return {
        "imposed_levels": held_levels.tolist(),
        "fixed_axis_under_shared_lean": ((turned - shifted_pose) @ first.slope())[
            ::ticks
        ].tolist(),
        "transport_under_shared_lean": transported_hold[::ticks].tolist(),
        "fixed_under_same_pose_remount": ((changed - pose) @ first.slope(pose))[
            ::ticks
        ].tolist(),
        "refit_under_same_pose_remount": refit_hold[::ticks].tolist(),
        "max_four_second_drift": float(
            max(
                np.ptp(x.reshape(-1, ticks), axis=1).max()
                for x in (transported_hold, refit_hold)
            )
        ),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        output = pilot_report(args.data, args.replay)
    output["simulation"] = simulation()
    print(json.dumps(output, indent=2, allow_nan=False))
