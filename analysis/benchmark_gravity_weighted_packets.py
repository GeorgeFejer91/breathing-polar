# /// script
# requires-python = ">=3.11"
# dependencies = ["h5py==3.16.0", "numpy==2.4.2", "scipy==1.17.1", "pyxdf==1.17.5", "scikit-learn==1.8.0", "matplotlib==3.10.8", "pandas==3.0.1", "threadpoolctl==3.6.0"]
# ///
"""Compare causal ways to reject acceleration within each completed packet."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
from benchmark_adaptive_feedback import read_pilots, replay_with_marked_rest, summarize
from benchmark_breath_error_components import readout
from benchmark_packet_coupling import pace_in_pilot_rests
from benchmark_polar_only import packet_grid, spans, unit
from benchmark_quiet_levels import PRIMARY
from benchmark_tilt_axis import calibration_axis
from polar_repeat_setup import HZ, MAX_AGE
from polar_signal_processing import ema
from polar_stage_centers import packet_static_level
from reconstruct_pilot_feedback import PACKET_SAMPLES, ROOT
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits

METHODS = ("mean", "median", "near_gravity", "robust_center")
EXTERNAL_METHODS = (*METHODS, "gyro_diagnostic")
SMOOTH_S = 0.22
SOFT_RADIUS_G = 0.025
SETUP_S = 12
LABEL_MARGIN_S = 4
ACTIVITIES = ("Sitting at Desk", "Watching TV", "Standing", "Lying on Bed", "Pacing")
SETUP_ACTIVITIES = ACTIVITIES[:2]
COHORT = (
    1,
    2,
    4,
    5,
    6,
    7,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    22,
    23,
    24,
    25,
    26,
    27,
    28,
)


def packet_centers(packets, gravity_norm):
    """Return vector means with several treatments of transient nongravity forces."""
    median = np.median(packets, axis=1)
    radial_error = np.linalg.norm(packets, axis=2) - gravity_norm
    center_error = np.linalg.norm(packets - median[:, None, :], axis=2)
    centers = [packets.mean(axis=1), median]
    for error in (radial_error, center_error):
        weight = 1 / (1 + (error / SOFT_RADIUS_G) ** 2)
        centers.append(
            (packets * weight[..., None]).sum(axis=1) / weight.sum(axis=1)[:, None]
        )
    return np.stack(centers, axis=1)


def reduce_activity(shimmer, start, stop):
    stamps = shimmer["timestamps"]
    # Read only one of the allowlisted ordinary activities and its matching sensors.
    time = stamps[:]
    left = np.searchsorted(time, start)
    right = np.searchsorted(time, stop, side="right")
    take = slice(left, right)
    time = time[take]
    if len(time) < 512 * 14 or not np.all(np.diff(time) == 1_953_125):
        return None
    time = (time - time[0]) * 1e-9
    grid = np.arange(1, int(time[-1] * HZ) + 1) / HZ
    end = np.searchsorted(time, grid, side="right")
    native_indices = end[:, None] + np.arange(-51, 0)
    acceleration = (
        np.column_stack([shimmer[f"accel_{axis}"][take] for axis in "xyz"]) / 9.80665
    )
    gyro = np.column_stack([shimmer[f"gyro_{axis}"][take] for axis in "xyz"])
    reference = shimmer["resp"][take][native_indices]
    if not np.isfinite(acceleration).all() or not np.isfinite(reference).all():
        return None
    if not np.isfinite(gyro).all():
        return None
    return (
        grid,
        acceleration[native_indices],
        gyro[native_indices].mean(axis=1),
        reference.mean(axis=1),
    )


def read_scenario(scenario):
    phase = scenario["activities"]
    output = []
    for name, start, stop in zip(
        phase["name"].asstr()[:], phase["start"][:], phase["stop"][:], strict=True
    ):
        if name in ACTIVITIES:
            data = reduce_activity(scenario["shimmer"], start, stop)
            if data is not None:
                output.append((name, int(start), data))
    return sorted(output, key=lambda row: row[1])


def smooth_centers(packets, gravity_norm):
    p = packet_centers(packets, gravity_norm)
    return unit(ema(p.reshape(-1, p.shape[1] * 3), SMOOTH_S).reshape(p.shape))


def gravity_with_gyro(packets, gyro, bias):
    """Use Shimmer angular velocity as an independent diagnostic of body rotation."""
    measurement = unit(packets.mean(axis=1))
    rotations = Rotation.from_rotvec(-np.deg2rad(gyro - bias) / HZ).as_matrix()
    gravity = np.empty_like(measurement)
    gravity[0] = measurement[0]
    alpha = -np.expm1(-1 / (0.65 * HZ))
    for i in range(1, len(gravity)):
        predicted = rotations[i] @ gravity[i - 1]
        gravity[i] = unit((1 - alpha) * predicted + alpha * measurement[i])
    return gravity


def external_directions(packets, gyro, gravity_norm, gyro_bias):
    estimates = smooth_centers(packets, gravity_norm)
    fused = gravity_with_gyro(packets, gyro, gyro_bias)
    return np.concatenate((estimates, fused[:, None, :]), axis=1)


def setup_scale(values):
    low, middle, high = np.quantile(values, (0.05, 0.50, 0.95), axis=0)
    return middle, high - low


def setup_samples(time):
    return (time >= LABEL_MARGIN_S) & (time < LABEL_MARGIN_S + SETUP_S)


def calibrated_activity(setup):
    time, packets, gyro, _ = setup
    use = setup_samples(time)
    gravity_norm = np.median(np.linalg.norm(packets[use], axis=2))
    gyro_bias = np.median(gyro[use], axis=0)
    gravity = external_directions(packets, gyro, gravity_norm, gyro_bias)
    axis = calibration_axis(gravity[use, 0], None)
    # Orient once using the documented positive anterior sensor axis.
    if axis[2] < 0:
        axis = -axis
    center, scale = setup_scale(gravity[use] @ axis)
    return gravity_norm, gyro_bias, axis, center, scale


def score_activity(data, calibration, reference_setup, extra_margin=0):
    time, packets, gyro, reference = data
    gravity_norm, gyro_bias, axis, center, scale = calibration
    ref_center, ref_scale = reference_setup
    use = (time >= LABEL_MARGIN_S + extra_margin) & (time <= time[-1] - LABEL_MARGIN_S)
    if use.sum() < 5 * HZ or np.min(scale) < 0.001 or ref_scale < 0.02:
        return None
    gravity = external_directions(packets, gyro, gravity_norm, gyro_bias)
    output = ((gravity @ axis - center) / scale)[use]
    reference = ((reference - ref_center) / ref_scale)[use]
    ref_span = np.ptp(np.quantile(reference, (0.05, 0.95)))
    if ref_span < 0.05 or np.any(np.ptp(output, axis=0) < 1e-9):
        return None
    return np.array(
        [
            np.corrcoef(reference, output.T)[0, 1:],
            np.ptp(np.quantile(output, (0.05, 0.95), axis=0), axis=0) / ref_span,
            np.abs(np.median(output, axis=0)),
        ]
    )


def external_scores(folder):
    windows = defaultdict(list)
    missing = []
    for person in COHORT:
        path = folder / f"participant_{person}.h5"
        if not path.is_file():
            missing.append(person)
            continue
        with h5py.File(path) as source:
            standard = read_scenario(source["STANDARD"])
            after_exercise = read_scenario(source["AFTER_EXERCISE"])
        anchor = next(
            (
                row
                for row in standard
                if row[0] in SETUP_ACTIVITIES and row[2][0][-1] >= 16
            ),
            None,
        )
        if anchor is None:
            continue
        setup_name, start, setup = anchor
        calibration = calibrated_activity(setup)
        reference_setup = setup_scale(setup[-1][setup_samples(setup[0])])
        posture_setups = {
            name: calibrated_activity(data)
            for name, _, data in standard
            if name in ("Standing", "Lying on Bed") and data[0][-1] >= 16
        }
        for condition, clips in (
            ("standard", standard),
            ("after exercise", after_exercise),
        ):
            for name, stamp, data in clips:
                if condition == "standard" and stamp < start:
                    continue
                same_clip = condition == "standard" and stamp == start
                score = score_activity(
                    data, calibration, reference_setup, SETUP_S if same_clip else 0
                )
                if score is not None:
                    key = "seated" if name in SETUP_ACTIVITIES else name
                    if same_clip:
                        key = f"setup remainder ({setup_name})"
                    windows[condition, key].append((person, score))
                    if condition == "after exercise" and name in posture_setups:
                        local_score = score_activity(
                            data, posture_setups[name], reference_setup
                        )
                        if local_score is not None:
                            windows["matched seated setup", name].append(
                                (person, score)
                            )
                            windows["matched posture setup", name].append(
                                (person, local_score)
                            )

    report = {}
    for (condition, activity), records in sorted(windows.items()):
        people = sorted({person for person, _ in records})
        per_person = np.array(
            [
                np.median([row for p, row in records if p == person], axis=0)
                for person in people
            ]
        )
        r, swing, shift = np.median(per_person, axis=0)
        report[f"{condition} / {activity}"] = {
            "people": len(people),
            "clips": len(records),
            "methods": {
                name: {
                    "r": float(r[i]),
                    "abs_r": float(np.median(np.abs(per_person[:, 0, i]))),
                    "abs_r_at_least_090": int(
                        (np.abs(per_person[:, 0, i]) >= 0.90).sum()
                    ),
                    "high_signed_r_excursions": per_person[
                        per_person[:, 0, i] >= 0.90, 1:, i
                    ].tolist(),
                    "swing_ratio": float(swing[i]),
                    "median_abs_shift_spans": float(shift[i]),
                }
                for i, name in enumerate(EXTERNAL_METHODS)
            },
        }
    return {"missing": missing, "conditions": report}


def h10_readouts(streams, timeline, parent, tracker, settings):
    native_time, xyz, rate = streams["Accelerometer"]
    if rate != 100 or not np.array_equal(
        native_time[PACKET_SAMPLES - 1 :: PACKET_SAMPLES], timeline.packet
    ):
        raise ValueError("Expected the two pilots' original 100 Hz packets")
    packets = xyz.reshape(-1, PACKET_SAMPLES, 3) / 1000
    start = timeline.windows[settings["gain_setup_trial"] - 1][-2]
    setup = (timeline.packet >= start) & (timeline.packet < start + 20)
    gravity_norm = np.median(np.linalg.norm(packets[setup], axis=2))
    centers = packet_centers(packets, gravity_norm)
    levels = np.column_stack(
        [packet_static_level(tracker, v) for v in centers.transpose(1, 0, 2)]
    )
    delta = (levels[:, 1:] - levels[:, :1]) * settings["gain"]
    delta -= np.median(delta[setup], axis=0)
    clock = timeline.clock
    delta, fresh, _ = packet_grid(timeline.packet, delta, clock, max_age=MAX_AGE)
    for valid in spans(fresh):
        delta[valid] = ema(delta[valid], SMOOTH_S)
    delta[~fresh | (clock < start + 20)] = 0
    original = readout(streams, timeline, parent, tracker, settings)[:, 1]
    vibration = replay_with_marked_rest(streams, timeline, parent, original, settings)
    return np.column_stack((vibration, vibration[:, None] + delta))


def h10_scores(data, replay):
    pilots = read_pilots(
        data,
        replay,
        h10_readouts,
        chronological=True,
        fixed_columns=range(len(METHODS)),
    )
    scores, rests = summarize(pilots, False, names=METHODS)
    error, sway = (
        np.concatenate([row[key] for row in rests]) for key in ("errors", "motion")
    )
    for i, method in enumerate(METHODS):
        scores[method]["quiet_pass"] = int(
            ((error[:, i] <= PRIMARY) & (sway[:, i] <= PRIMARY)).sum()
        )
        scores[method]["pace"] = pace_in_pilot_rests(rests, i)
    return scores


def engineering_checks():
    time = np.arange(60 * HZ) / HZ
    # One setup span is the level change from rest to a two-degree rotation.
    setup_span = np.sin(np.deg2rad(2))
    truth = 1.5 * np.clip(time - 3, 0, 1) - 3.5 * np.clip(time - 35, 0, 1)
    angle = np.arcsin(setup_span * truth)

    def tilted(theta):
        return np.column_stack((np.sin(theta), np.zeros_like(theta), np.cos(theta)))

    clean = np.repeat(tilted(angle)[:, None, :], PACKET_SAMPLES, axis=1)
    pulse = clean.copy()
    pulse[:, -4:] += (0.20, 0, 0.12)
    # An extra whole-sensor rotation stays on the gravity sphere.
    rotation = np.repeat(
        tilted(angle + np.deg2rad(2))[:, None, :], PACKET_SAMPLES, axis=1
    )
    phases = {"first": (4, 5), "fourth": (7, 8), "late": (30, 34), "low": (50, 56)}
    y = {
        name: smooth_centers(rows, 1.0)[:, :, 0] / setup_span
        for name, rows in (
            ("clean", clean),
            ("four_impulse_samples", pulse),
            ("two_degree_rotation", rotation),
        )
    }
    return {
        case: {
            method: {
                phase: float(
                    np.mean((data[:, i] - truth)[(time >= start) & (time < stop)])
                )
                for phase, (start, stop) in phases.items()
            }
            for i, method in enumerate(METHODS)
        }
        for case, data in y.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_folder", type=Path, nargs="?")
    parser.add_argument("--pilots", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        output = external_scores(args.archive_folder) if args.archive_folder else {}
        output["simulated_holds"] = engineering_checks()
        if args.pilots:
            output["polar_h10"] = h10_scores(
                ROOT / "data" / "xdf-csv", ROOT / "docs" / "replay"
            )
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
