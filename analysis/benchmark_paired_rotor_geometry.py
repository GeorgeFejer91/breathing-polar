# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "pyxdf==1.17.5", "pandas==3.0.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare a three-axis paired rotor calibration with a nominal sensor mount."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_circumference_linkage import ROTOR_RADIUS_MM
from benchmark_paired_support import (
    DISPLAY_HZ,
    RATE,
    SUPPORT_OFFSETS,
    completed_vector_windows,
    latest_released,
    shared_capture_indices,
)
from benchmark_rotor_axis_setup import PROFILE_S, SETUP_TRAVEL, positions, score
from benchmark_standing_chest_depth import (
    DATASET,
    DT,
    back_frame,
    clean,
    previous_sample,
    relative_seconds,
    sample,
    supported,
)
from benchmark_straight_back_packets import (
    PACKET_SAMPLES,
    STANDING_ARRIVAL,
    modeled_travel,
    standing_scores,
)
from benchmark_straight_back_support import (
    AXLES,
    DRIVE,
    cohorts,
    read_tracks,
    select_axis,
)
from check_polar_linkage import level_to_mm
from polar_paired_rotor import MIN_IN_PLANE_MG, PairedRotorCalibration
from polar_voluntary_tracker import ThreeLevelCalibration
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits

MODES = (
    "single rigid",
    "single quarter tilt",
    "paired nominal axes",
    "paired registered axes",
    "paired registered with 30 ms skew",
)
STANDING_MODES = (
    "optical width",
    *(f"{delivery} {name}" for delivery in STANDING_ARRIVAL for name in MODES),
)


def rotate_in_plane(vectors, angle):
    x, y, z = vectors.T
    c, s = np.cos(angle), np.sin(angle)
    return np.column_stack((x * c - y * s, x * s + y * c, z))


def setup(misalignment_deg):
    # Turn the support sensor about the neutral gravity vector. A single
    # neutral capture therefore cannot reveal the difference in mounting.
    mount = Rotation.from_euler("x", misalignment_deg, degrees=True).as_matrix()
    poses = 1000 * Rotation.from_euler(
        "zyx", [[0, 0, 0], [25, 0, 0], [0, -30, 0]], degrees=True
    ).apply([1, 0, 0])
    anchors = rotate_in_plane(np.tile(poses[0], (3, 1)), SETUP_TRAVEL / ROTOR_RADIUS_MM)
    rotor = ThreeLevelCalibration.fit(
        *[np.tile(np.rint(row), (20, 1)) for row in anchors], rotor_axis=True
    )
    nominal = PairedRotorCalibration(rotor, np.eye(3))
    paired = PairedRotorCalibration.fit(rotor, np.rint(poses @ mount), np.rint(poses))
    return mount, nominal, paired


def track(vectors, phase, schedule, *, support=False, transition=None):
    native = np.rint(np.repeat(vectors, round(RATE * DT), axis=0))
    return completed_vector_windows(
        native, phase, schedule, support=support, transition=transition
    )


def observe(
    travel, apparent, phase, schedule, geometry, *, transition=None, differential_mg=0
):
    mount, nominal, paired = geometry
    time = np.arange(round(len(travel) * DT * DISPLAY_HZ)) / DISPLAY_HZ
    angle = travel / ROTOR_RADIUS_MM
    base_tip = np.arctan2(apparent[:, 1], apparent[:, 0])
    differential = np.array([0, differential_mg, 0])
    rotor, clock = track(
        rotate_in_plane(apparent, angle) + differential, phase, schedule
    )
    quarter, quarter_clock = track(
        rotate_in_plane(apparent, angle - 0.75 * base_tip) + differential,
        phase,
        schedule,
    )
    offset = SUPPORT_OFFSETS[
        (phase * len(SUPPORT_OFFSETS) // PACKET_SAMPLES) % len(SUPPORT_OFFSETS)
    ]
    base, base_clock = track(
        apparent @ mount,
        (phase + offset) % PACKET_SAMPLES,
        schedule,
        support=True,
        transition=transition,
    )
    capture = np.arange(len(rotor)) / RATE

    def single_levels(rows, arrival):
        calibration = paired.rotor
        visible = (
            np.hypot(rows @ calibration.center, rows @ calibration.tangent)
            >= MIN_IN_PLANE_MG
        )
        value = np.where(visible, calibration.levels(rows), np.nan)
        return latest_released(value, arrival, capture, time)

    def paired_levels(calibration, skew=0):
        r, s = shared_capture_indices(len(rotor), len(base), skew_ticks=skew)
        value = calibration.levels(rotor[r], base[s])
        arrival = np.maximum(clock[r], base_clock[s])
        return latest_released(value, arrival, np.minimum(r, s) / RATE, time)

    levels = np.column_stack(
        (
            single_levels(rotor, clock),
            single_levels(quarter, quarter_clock),
            paired_levels(nominal),
            paired_levels(paired),
            paired_levels(paired, skew=round(0.030 * RATE)),
        )
    )
    return time, level_to_mm(levels, SETUP_TRAVEL)


def wide_drum_inputs():
    ticks = np.arange(round(PROFILE_S[-1] / DT)) * DT
    travel = positions(ticks)
    pitch = np.deg2rad(28 + 22 * np.sin(2 * np.pi * 0.13 * ticks))
    tip = np.deg2rad(12 * np.sin(2 * np.pi * 0.19 * ticks + 0.3))
    measured = rotate_in_plane(
        1000 * np.column_stack((np.cos(pitch), np.zeros_like(pitch), np.sin(pitch))),
        tip,
    )
    measured[:, 1] += 65 * np.sin(2 * np.pi * 0.23 * ticks)
    return travel, measured, ticks


def simulated_drums():
    travel, measured, ticks = wide_drum_inputs()
    geometry = setup(20)
    cases = {}
    for label, amount in (("shared motion", 0), ("30 mg rotor-only acceleration", 30)):
        time, output = observe(
            travel, measured, 0, "jitter", geometry, differential_mg=amount
        )
        cases[label] = {
            name: score(time, values)
            for name, values in zip(MODES, output.T, strict=True)
        }

    poor = measured.copy()
    poor[(ticks >= 6.0) & (ticks < 10)] = np.array([100, 0, 995])
    time, near_axis = observe(travel, poor, 0, "jitter", geometry)
    _, loss = observe(travel, measured, 0, "loss", geometry, transition=10.5)
    registered = MODES.index("paired registered axes")
    return {
        "support_sensor_mounting_offset_degrees": 20,
        "setup_mm": SETUP_TRAVEL.tolist(),
        "fit_in_plane_blanking": {
            "available_fraction_after_settling_near_shaft": float(
                np.isfinite(near_axis[(time >= 7) & (time < 10), registered]).mean()
            ),
            "available_fraction_after_recovery": float(
                np.isfinite(near_axis[(time >= 11.5) & (time < 14), registered]).mean()
            ),
            "unavailable_ticks_after_support_packet_loss": int(
                np.count_nonzero(
                    ~np.isfinite(loss[(time >= 10) & (time < 14), registered])
                )
            ),
        },
        "case_results": cases,
    }


def read_three_axes(data, axes, *, axles=AXLES, route="straight"):
    time, length, width, tip, sync = read_tracks(data, axes, axles=axles, route=route)
    up, front = back_frame(data["xyz"])
    left = np.cross(up, front)
    stamp = relative_seconds(data["time_merged"])
    body = np.column_stack(
        [sample(stamp - stamp[0], axis @ axes[0], time) for axis in (up, left, front)]
    )
    body[~supported(time, relative_seconds(data["time_back"]) - stamp[0])] = np.nan
    return time, length, width, np.column_stack((tip, body)), sync


def standing_waves(time, width, gravity, _anchors, phase, *, axis, geometry):
    up, left, front = gravity.T
    bearing = np.deg2rad(AXLES[axis])
    c, s = np.cos(bearing), np.sin(bearing)
    apparent = 1000 * np.column_stack((up, c * left - s * front, c * front + s * left))
    travel = modeled_travel(width, np.zeros(len(width)), tilt_transfer=0)
    waves = {"optical width": width}
    for delivery in STANDING_ARRIVAL:
        ticks, levels = observe(travel, apparent, phase, delivery, geometry)
        for name, values in zip(MODES, levels.T, strict=True):
            waves[f"{delivery} {name}"] = previous_sample(
                ticks, DRIVE.distance(values), np.round(time, 9)
            )
    return waves


def report(optics):
    development, held_out = cohorts(optics, track_reader=read_three_axes)
    # Use the same axle selection on the earlier wearers as the one-pod benchmark.
    axis = select_axis(development, columns=slice(len(AXLES)))
    geometry = setup(20)

    def waves(*args):
        return standing_waves(*args, axis=axis, geometry=geometry)

    return clean(
        {
            "source": DATASET,
            "axle_degrees_from_front_to_back": AXLES[axis],
            "wide_drum": simulated_drums(),
            "standing": standing_scores(
                held_out,
                axis,
                build_waves=waves,
                modes=STANDING_MODES,
                setup_transfer=0,
                motion_columns=slice(len(AXLES), None),
            ),
        }
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--optics", type=Path, required=True)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        print(json.dumps(report(args.optics), indent=2, allow_nan=False))
