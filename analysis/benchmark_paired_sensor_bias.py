# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "pyxdf==1.17.5", "pandas==3.0.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///

"""Check whether constant XYZ offsets turn locked mount tilt into false breathing."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from benchmark_circumference_linkage import ROTOR_RADIUS_MM
from benchmark_linkage_ble import COUNT, TRIALS, captures
from benchmark_paired_live_windows import standing_motion
from benchmark_paired_packet_phase import packet_phase_readout
from benchmark_paired_rotor_geometry import (
    read_three_axes,
    rotate_in_plane,
    wide_drum_inputs,
)
from benchmark_rotor_axis_setup import FULL_HOLDS_S, SETUP_TRAVEL
from benchmark_standing_chest_depth import DATASET, clean, previous_sample
from benchmark_straight_back_packets import standing_scores
from benchmark_straight_back_support import AXLES, DRIVE, cohorts, select_axis
from check_polar_linkage import level_to_mm
from polar_paired_rotor import PairedRotorCalibration
from polar_voluntary_tracker import ThreeLevelCalibration
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits

POSE_NAMES = (
    "three poses",
    "six poses",
    "six pose mean offsets",
    "six pose fitted offsets",
)
OFFSET_FIXTURE = np.array([[15, -10, 8], [-9, 9, -11]], dtype=float)
MOUNT = Rotation.from_euler("x", 20, degrees=True).as_matrix()
SHIFTED_MOUNT = Rotation.from_euler("z", 2, degrees=True).as_matrix() @ MOUNT
NEAR_POSES = 1000 * Rotation.from_euler(
    "zyx", [[0, 0, 0], [25, 0, 0], [0, -30, 0]], degrees=True
).apply([1, 0, 0])
CALIBRATION_POSES = 1000 * Rotation.from_euler(
    "zyx",
    [[2, 1, 0], [0, -4, 1], [3, 0, 2], [-2, 1, 4], [4, -2, 0], [1, 0, -3]],
    degrees=True,
).apply(np.vstack((np.eye(3), -np.eye(3))))
RESERVED_POSES = 1000 * Rotation.from_euler(
    "zy", [(a, b) for a in (-35, 0, 35) for b in (-52, -26, 22, 46)], degrees=True
).apply([1, 0, 0])
MIN_SPHERE_SPREAD = 0.10


def fit_bias_mg(gravity):
    """Find the center of the common gravity sphere from still XYZ averages."""
    gravity = np.asarray(gravity, dtype=float)
    if (
        gravity.ndim != 2
        or gravity.shape[1] != 3
        or len(gravity) < 4
        or not np.isfinite(gravity).all()
    ):
        raise ValueError("Use four or more finite stationary XYZ orientations")
    mid = gravity.mean(axis=0)
    centered = gravity - mid
    radius_sq = np.sum(centered**2, axis=1)
    shift, _, rank, singular = np.linalg.lstsq(
        2 * centered, radius_sq - radius_sq.mean(), rcond=None
    )
    if rank != 3 or singular[-1] < MIN_SPHERE_SPREAD * singular[0]:
        raise ValueError("Use widely spread gravity directions in all three dimensions")
    return mid + shift


@dataclass(frozen=True)
class OffsetReadout:
    paired: PairedRotorCalibration
    offsets_mg: np.ndarray

    def levels(self, rotor_mg, support_mg):
        return self.paired.levels(
            rotor_mg - self.offsets_mg[0], support_mg - self.offsets_mg[1]
        )


def fit_setups(offsets_mg):
    raw_anchors = rotate_in_plane(
        np.tile(NEAR_POSES[0], (3, 1)), SETUP_TRAVEL / ROTOR_RADIUS_MM
    )
    raw_anchors = np.rint(raw_anchors + offsets_mg[0])
    near = np.rint(np.stack((NEAR_POSES, NEAR_POSES @ MOUNT)) + offsets_mg[:, None, :])
    broad = np.rint(
        np.stack((CALIBRATION_POSES, CALIBRATION_POSES @ MOUNT))
        + offsets_mg[:, None, :]
    )
    none = np.zeros_like(offsets_mg)
    offsets_fitted = np.stack([fit_bias_mg(poses) for poses in broad])
    methods = (
        (near, none),
        (broad, none),
        (broad, broad.mean(axis=1)),
        (broad, offsets_fitted),
    )
    models = {}
    for name, (poses, estimate) in zip(POSE_NAMES, methods, strict=True):
        try:
            rotor = ThreeLevelCalibration.fit(
                *[np.tile(row, (20, 1)) for row in raw_anchors - estimate[0]],
                rotor_axis=True,
            )
            rotor_mg, support_mg = poses - estimate[:, None, :]
            models[name] = OffsetReadout(
                PairedRotorCalibration.fit(rotor, support_mg, rotor_mg), estimate
            )
        except ValueError:
            models[name] = None
    return models


def validation_error(models, offsets_mg):
    rotor = np.rint(RESERVED_POSES + offsets_mg[0])
    result = {}
    for name, model in models.items():
        if model is None:
            result[name] = {"accepted": False}
            continue
        errors = []
        for mount in (MOUNT, SHIFTED_MOUNT):
            levels = model.levels(
                rotor, np.rint(RESERVED_POSES @ mount + offsets_mg[1])
            )
            errors.append(float(np.max(abs(level_to_mm(levels, SETUP_TRAVEL)))))
        result[name] = {
            "accepted": True,
            "max_locked_error_mm": errors[0],
            "max_error_after_support_shift_mm": errors[1],
            "estimated_offsets_mg": model.offsets_mg.tolist(),
        }
    return result


def holds(models, offsets_mg, quiet):
    travel, posture, _ = wide_drum_inputs()
    result = {}
    for name, model in models.items():
        if model is None:
            continue
        errors = []
        complete = 0
        for delays in (quiet, quiet[::-1]):
            for seed, (phase, offset_s) in enumerate(TRIALS, 1):
                time, estimate, _ = packet_phase_readout(
                    travel,
                    posture,
                    phase,
                    0,
                    delays,
                    offset_s,
                    (MOUNT, None, model),
                    seed=seed,
                    offsets_mg=offsets_mg,
                )
                for (start, stop), target in zip(FULL_HOLDS_S, (20, -20), strict=True):
                    full = (time >= start) & (time < stop)
                    if np.isfinite(estimate[full]).all():
                        complete += 1
                        errors.extend(
                            abs(estimate[full & (time >= start + 1)] - target)
                        )
        result[name] = {
            "complete_holds": complete,
            "p95_settled_error_mm": float(np.quantile(errors, 0.95))
            if errors
            else None,
        }
    return result


def standing_waves(time, width, body, _anchors, phase, *, axis, models, quiet):
    travel, posture = standing_motion(width, body, axis)
    case = phase // (COUNT // 3)
    rotor_phase, offset_s = TRIALS[case]
    delays = quiet if case % 2 == 0 else quiet[::-1]
    waves = {"optical width": width}
    for name, model in models.items():
        tick, estimate, _ = packet_phase_readout(
            travel,
            posture,
            rotor_phase,
            0,
            delays,
            offset_s,
            (MOUNT, None, model),
            offsets_mg=OFFSET_FIXTURE,
        )
        waves[name] = previous_sample(tick, DRIVE.distance(estimate), np.round(time, 9))
    return waves


def report(optics, chamber):
    delays, _ = captures(chamber)
    quiet = delays["quiet"]
    development, held_out = cohorts(optics, track_reader=read_three_axes)
    axis = select_axis(development, columns=slice(len(AXLES)))
    fixture = fit_setups(OFFSET_FIXTURE)
    models = {name: model for name, model in fixture.items() if model is not None}

    def waves(*args):
        return standing_waves(*args, axis=axis, models=models, quiet=quiet)

    return clean(
        {
            "standing_source": DATASET,
            "fixture_offsets_mg": OFFSET_FIXTURE.tolist(),
            "validation": {
                name: validation_error(fit_setups(offset), offset)
                for name, offset in (
                    ("zero offsets", np.zeros_like(OFFSET_FIXTURE)),
                    ("imposed offsets", OFFSET_FIXTURE),
                    ("double offsets", 2 * OFFSET_FIXTURE),
                )
            },
            "holds": holds(fixture, OFFSET_FIXTURE, quiet),
            "held_out_quiet": standing_scores(
                held_out,
                axis,
                build_waves=waves,
                modes=("optical width", *models),
                setup_transfer=0,
                motion_columns=slice(len(AXLES), None),
            ),
        }
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--optics", type=Path, required=True)
    cli.add_argument("--chamber", type=Path, required=True)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        print(json.dumps(report(args.optics, args.chamber), indent=2, allow_nan=False))
