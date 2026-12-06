# /// script
# requires-python = ">=3.11"
# dependencies = ["h5py==3.16.0", "numpy==2.4.2", "scipy==1.17.1", "pyxdf==1.17.5", "scikit-learn==1.8.0", "matplotlib==3.10.8", "pandas==3.0.1", "threadpoolctl==3.6.0"]
# ///
"""Recover a single accelerometer's original frame from two repeated poses."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import read_pilots, summarize
from benchmark_packet_coupling import pace_in_pilot_rests, replay_levels
from benchmark_polar_correlation import load_trials
from benchmark_polar_only import align_packets, unit
from benchmark_polar_pose_recalibration import timeline_rest_marks
from benchmark_quiet_levels import PRIMARY
from benchmark_tilt_axis import calibration_axis
from benchmark_volitional_feedback import extrema_scores
from polar_signal_processing import HZ, ema
from reconstruct_pilot_feedback import PACKET_SAMPLES, ROOT
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits

POSES = ("Standing", "Lying on Bed")
POSE_S = 8
MARGIN_S = 4
SMOOTH_S = 0.22
MIN_POSE_DEG = 15
REMAP_DEG = (0, 50, -50)
METHODS = (
    "original_frame",
    "unregistered",
    "one_pose",
    "two_poses",
    "two_poses_primary_exact",
)
H10_METHODS = (
    *METHODS,
    "two_poses_short_lean",
    "two_poses_primary_exact_short_lean",
    "exact_pose_pair",
)


def pose_frame(primary, secondary):
    """Make a right-handed frame with the primary gravity direction held exact."""
    lateral = secondary - primary * (primary @ secondary)
    if np.linalg.norm(lateral) + 1e-12 < np.sin(np.deg2rad(MIN_POSE_DEG)):
        return None
    lateral = unit(lateral)
    return np.column_stack((primary, lateral, np.cross(primary, lateral)))


def registration(reference, observed):
    """Map new sensor coordinates back into the original sensor frame."""
    one = Rotation.align_vectors(reference[0], observed[0])[0]
    original_frame = pose_frame(*reference)
    observed_frame = pose_frame(*observed)
    if original_frame is None or observed_frame is None:
        return None
    two = Rotation.align_vectors(reference, observed)[0]
    anchored = Rotation.from_matrix(original_frame @ observed_frame.T)
    return one, two, anchored


def angular_distance(first, second):
    return float(np.degrees(np.arccos(np.clip(first @ second, -1, 1))))


def clip_directions(data, rotate=None):
    time, acceleration, _, reference = data
    if rotate is not None:
        # Model a change in axes before quantization and packet averaging.
        acceleration = (
            np.round(
                rotate.apply(acceleration.reshape(-1, 3)).reshape(acceleration.shape)
                * 1000
            )
            / 1000
        )
    else:
        acceleration = np.round(acceleration * 1000) / 1000
    directions = unit(ema(acceleration.mean(axis=1), SMOOTH_S))
    mark = (time >= MARGIN_S) & (time < MARGIN_S + POSE_S)
    neutral = unit(np.median(directions[mark], axis=0))
    return time, directions, reference, neutral


def available_clips(scenario):
    from benchmark_gravity_weighted_packets import read_scenario

    return {
        name: (stamp, data)
        for name, stamp, data in read_scenario(scenario)
        if name in POSES and data[0][-1] >= MARGIN_S + POSE_S
    }


def score_person(standard, later, yaw):
    from benchmark_gravity_weighted_packets import setup_samples, setup_scale

    if not all(name in standard and name in later for name in POSES):
        return None
    # Match the two setup poses by their activity marker and let the pose seen
    # last be the primary anchor. Only its post-setup remainder is scored.
    secondary, primary = sorted(POSES, key=lambda pose: later[pose][0])
    order = primary, secondary
    before = [clip_directions(standard[name][1]) for name in order]
    reference_directions = np.array([clip[-1] for clip in before])
    rotation = Rotation.from_rotvec(reference_directions[0] * np.deg2rad(yaw))
    after = [clip_directions(later[name][1], rotation) for name in order]
    observed = np.array([clip[-1] for clip in after])
    transforms = registration(reference_directions, observed)
    if transforms is None:
        return None
    time, baseline, reference, _ = before[0]
    setup = setup_samples(time)
    if setup.sum() < 12 * HZ:
        return None
    axis = calibration_axis(baseline[setup], None)
    if axis[2] < 0:
        axis = -axis
    center, span = setup_scale(baseline[setup] @ axis)
    ref_center, ref_span = setup_scale(reference[setup])
    if span < 0.001 or ref_span < 0.02:
        return None
    time, shifted, reference, _ = after[0]
    score = (time >= MARGIN_S + POSE_S) & (time <= time[-1] - MARGIN_S)
    if score.sum() < 5 * HZ:
        return None
    belt = ((reference - ref_center) / ref_span)[score]
    # The unmodified replay is an upper-bound check for reversing the imposed
    # remount. None of the fitted alternatives receives that original trace.
    original = clip_directions(later[primary][1])[1]
    axes = (original, shifted, *(fit.apply(shifted) for fit in transforms))
    waves = np.column_stack(
        [((samples @ axis - center) / span)[score] for samples in axes]
    )
    span = np.ptp(np.quantile(belt, (0.05, 0.95)))
    if span < 0.05 or np.any(np.ptp(waves, axis=0) < 1e-10):
        return None
    try:
        _, _, rise, fall, _, _ = extrema_scores(belt, waves, span)
    except ValueError:
        return None
    distance = np.sqrt(np.mean((waves - waves[:, :1]) ** 2, axis=0))
    scores = np.column_stack(
        (
            np.corrcoef(belt, waves.T)[0, 1:],
            np.ptp(np.quantile(waves, (0.05, 0.95), axis=0), axis=0) / span,
            np.sqrt(np.mean((waves - belt[:, None]) ** 2, axis=0)),
            rise,
            fall,
            distance,
        )
    )
    separation_before = angular_distance(*reference_directions)
    separation_after = angular_distance(*observed)
    return {
        "posture": primary,
        "pose_separation": separation_before,
        "pose_separation_change": abs(separation_after - separation_before),
        "rotation_error_degrees": [
            (fit * rotation).magnitude() * 180 / np.pi for fit in transforms
        ],
        "paired_scores": scores,
    }


def external_report(folder):
    import h5py

    by_rotation = {yaw: [] for yaw in REMAP_DEG}
    paths = sorted(folder.glob("participant_*.h5"))
    for path in paths:
        with h5py.File(path) as source:
            before = available_clips(source["STANDARD"])
            later = available_clips(source["AFTER_EXERCISE"])
        variants = [score_person(before, later, yaw) for yaw in REMAP_DEG]
        if all(result is not None for result in variants):
            for yaw, result in zip(REMAP_DEG, variants, strict=True):
                by_rotation[yaw].append(result)
    if not by_rotation[0]:
        raise ValueError(
            "No matching standing and lying clips with held-out respiratory turns"
        )
    keys = (
        "r",
        "swing_ratio",
        "impedance_rmse",
        "rise_gain",
        "fall_gain",
        "original_frame_rmse",
    )
    report = {}
    for yaw, records in by_rotation.items():
        stats = np.median([r["paired_scores"] for r in records], axis=0)
        report[yaw] = {
            "people_scored": len(records),
            "participant_files": len(paths),
            "standing": sum(r["posture"] == "Standing" for r in records),
            "lying": sum(r["posture"] == "Lying on Bed" for r in records),
            "median_pose_separation_degrees": float(
                np.median([r["pose_separation"] for r in records])
            ),
            "median_separation_mismatch_degrees": float(
                np.median([r["pose_separation_change"] for r in records])
            ),
            "median_rotation_error_degrees": np.median(
                [r["rotation_error_degrees"] for r in records], axis=0
            ).tolist(),
            "methods": {
                name: dict(zip(keys, row.tolist(), strict=True))
                for name, row in zip(METHODS, stats, strict=True)
            },
        }
    return report


def posed_remount(neutral, separation, mismatch, *, short_lean=False):
    basis = np.eye(3)[np.argmin(np.abs(neutral))]
    hinge = unit(np.cross(neutral, basis))
    secondary = Rotation.from_rotvec(np.deg2rad(separation) * hinge).apply(neutral)
    mismatch_axis = -hinge if short_lean else np.cross(hinge, neutral)
    repeated = Rotation.from_rotvec(np.deg2rad(mismatch) * mismatch_axis).apply(
        secondary
    )
    remount = Rotation.from_rotvec(np.deg2rad(50) * neutral)
    return remount, registration(
        np.array([neutral, secondary]), remount.apply([neutral, repeated])
    )


def h10_waves(streams, timeline, settings, first_reserved):
    rest_start, rest_end = timeline_rest_marks(streams, timeline)[first_reserved]
    mark = (timeline.packet >= rest_start) & (timeline.packet < rest_end)
    neutral = unit(np.median(timeline.xyz[mark], axis=0))
    remount, mappings = posed_remount(neutral, 30, 3)
    _, short_lean = posed_remount(neutral, 30, 3, short_lean=True)
    _, exact = posed_remount(neutral, 30, 0)
    times, original, rate = streams["Accelerometer"]
    after = np.repeat(timeline.packet >= rest_end, PACKET_SAMPLES)
    if not np.array_equal(times[PACKET_SAMPLES - 1 :: PACKET_SAMPLES], timeline.packet):
        raise ValueError("The simulated remount must start at a complete native packet")
    remounted = np.round(remount.apply(original[after]))
    results = [replay_levels(streams, timeline, settings)]
    earlier = timeline.clock < rest_end
    for rotation in (Rotation.identity(), *mappings, *short_lean[1:], exact[-1]):
        samples = original.copy()
        samples[after] = rotation.apply(remounted)
        packet, xyz = align_packets(times, samples, rate)
        np.testing.assert_array_equal(packet, timeline.packet)
        result = replay_levels(
            {**streams, "Accelerometer": (times, samples, rate)},
            replace(timeline, xyz=xyz),
            settings,
        )
        np.testing.assert_array_equal(result[earlier], results[0][earlier])
        results.append(result)
    return np.column_stack(results)


def pilot_rehearsal(data, replay):
    trials = load_trials(replay)
    cutoff = iter(
        min(t.number for t in trials if t.pilot == p and t.repeat >= 5) for p in (1, 2)
    )

    def build(streams, timeline, _parent, _tracker, settings):
        return h10_waves(streams, timeline, settings, next(cutoff))

    pilots = read_pilots(
        data, replay, build, chronological=True, fixed_columns=range(len(H10_METHODS))
    )
    scores, rests = summarize(pilots, False, names=H10_METHODS)
    error, sway = (
        np.concatenate([row[key] for row in rests]) for key in ("errors", "motion")
    )
    for i, method in enumerate(H10_METHODS):
        scores[method]["quiet_pass"] = int(
            ((error[:, i] <= PRIMARY) & (sway[:, i] <= PRIMARY)).sum()
        )
        scores[method]["pace"] = pace_in_pilot_rests(rests, i)
    return {
        "trials": sum(repeat >= 5 for paced, _ in pilots for repeat, _ in paced),
        "methods": scores,
    }


def known_holds():
    neutral = np.array([0.0, 0.0, 1.0])
    axis = np.array([1.0, 0.0, 0.0])
    tilt_axis = np.array([0.0, 1.0, 0.0])
    ticks = 4 * HZ
    levels = np.repeat([1.40, 1.52, -0.80, -0.92], ticks)
    lift = 0.05
    movement = lift * levels
    original = np.column_stack(
        (movement, np.zeros_like(movement), np.sqrt(1 - movement**2))
    )
    remount = Rotation.from_rotvec(np.deg2rad(50) * neutral)
    observed = remount.apply(original)
    results = []
    for spacing in (10, 15, 30, 60):
        second = Rotation.from_rotvec(np.deg2rad(spacing) * tilt_axis).apply(neutral)
        reference = np.array([neutral, second])
        for mismatch in (0, 1, 3):
            row = {
                "pose_separation_degrees": spacing,
                "pose_mismatch_degrees": mismatch,
            }
            if pose_frame(neutral, second) is None:
                results.append(row)
                continue
            outcomes = []
            # The later lean can be short, long, or to either side. Track
            # failures of the angle check as well as errors from accepted fits.
            for direction in (axis, -axis, tilt_axis, -tilt_axis):
                different = Rotation.from_rotvec(
                    np.deg2rad(mismatch) * direction
                ).apply(second)
                fitted = registration(reference, remount.apply([neutral, different]))
                if fitted is None:
                    continue
                readings = []
                for fit in fitted:
                    wave = (fit.apply(observed) @ axis) / lift
                    starts = wave[::ticks]
                    gains = np.diff(starts)[[0, 2]] / np.diff(levels[::ticks])[[0, 2]]
                    readings.append(
                        (
                            np.max(abs(wave - levels)),
                            np.min(gains),
                            np.ptp(wave.reshape(-1, ticks), axis=1).max(),
                        )
                    )
                outcomes.append(readings)
            if outcomes:
                metrics = np.array(outcomes)
                row.update(
                    accepted=len(outcomes),
                    max_hold_error=metrics[:, :, 0].max(axis=0).tolist(),
                    minimum_small_step_gain=metrics[:, :, 1].min(axis=0).tolist(),
                    max_hold_width=metrics[:, :, 2].max(axis=0).tolist(),
                )
            results.append(row)
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, help="Local HOPE-R HDF5 files")
    cli.add_argument(
        "--pilots",
        action="store_true",
        help="Replay simulated remounts on the native H10 packets",
    )
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        result = {"hope_r": external_report(args.folder), "known_holds": known_holds()}
        if args.pilots:
            result["pilot_rehearsal"] = pilot_rehearsal(args.data, args.replay)
        print(json.dumps(result, indent=2, allow_nan=False))
