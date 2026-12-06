# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8", "pandas==3.0.1", "threadpoolctl==3.6.0"]
# ///
"""Measure stationary sensor calibration error on a single-H10 rotor."""

import argparse
import json
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_linkage_packets import NS, replay_packets
from benchmark_polar_correlation import ROOT, balanced, load_trials
from benchmark_rotor_axis_setup import PROFILE_S, gravity, positions, score
from benchmark_straight_back_packets import delivery_clock
from benchmark_volitional_feedback import OUTCOMES, vernier_scores
from check_polar_linkage import level_to_mm
from polar_voluntary_tracker import ThreeLevelCalibration, anchor_rows
from threadpoolctl import threadpool_limits

FACES = ("x+", "x-", "y+", "y-", "z+", "z-")
FACE_DIRECTIONS = np.stack((np.eye(3), -np.eye(3)), axis=1).reshape(6, 3)
OBLIQUE_DIRECTIONS = np.array(
    [[1, 1, 1], [-1, 1, 1], [1, -1, 1], [1, 1, -1]]
) / np.sqrt(3)
EDGE_DIRECTIONS = np.array(
    [axis for axis in product((-1, 0, 1), repeat=3) if axis.count(0) == 1]
) / np.sqrt(2)
GRAVITY_FIT = "gravity magnitude only"
BIAS_MG = np.array([18.0, -13.0, 9.0])
AXIS_RESPONSE = np.array(
    [[1.035, 0.017, -0.022], [0.024, 0.968, 0.011], [-0.015, 0.019, 1.020]]
)
RATE = 200
DISPLAY_HZ = 50
PACKET_ROWS = 36
NOISE_MG = 2
SETUP_MM = np.array([-4, 0, 4])
REPEATS = 8
METRICS = (
    "r",
    "plv",
    "depth_ratio_at_vernier_turns",
    "return_ratio_at_vernier_turns",
    "upper_mae_at_vernier_peak",
    "lower_mae_at_vernier_trough",
)


def fit_faces(captures):
    """Return frozen offsets and inverse responses for ordered opposite-face medians."""
    medians = np.array(
        [np.median(anchor_rows(captures[face]), axis=0) for face in FACES]
    )
    opposite = medians.reshape(3, 2, 3)
    bias = medians.mean(axis=0)
    complete = (opposite[:, 0] - opposite[:, 1]) / 2000
    if np.linalg.det(complete) <= 0 or np.linalg.cond(complete) > 10:
        raise ValueError(
            "The six marked faces do not define a well-conditioned positive frame"
        )
    diagonal = np.diag(complete)
    if np.any(diagonal <= 0):
        raise ValueError("Each positive face must have a larger own-axis reading")
    return {
        "uncalibrated": (np.zeros(3), np.eye(3)),
        "offset only": (bias, np.eye(3)),
        "offset and axis gains": (bias, np.diag(1 / diagonal)),
        "full affine": (bias, np.linalg.inv(complete)),
    }


def correct(rows, calibration):
    bias, inverse = calibration
    return (np.asarray(rows) - bias) @ inverse


def pose_medians(poses):
    if not len(poses):
        raise ValueError("At least one stationary pose is required")
    return np.array([np.median(anchor_rows(pose), axis=0) for pose in poses])


def fit_gravity_magnitude(poses):
    """Fit an ellipsoid to stationary readings, without orientation labels."""
    points = pose_medians(poses) / 1000
    x, y, z = points.T
    design = np.column_stack(
        (x * x, y * y, z * z, 2 * x * y, 2 * x * z, 2 * y * z, points)
    )
    coeff, _, rank, singular = np.linalg.lstsq(design, np.ones(len(points)), rcond=None)
    if rank < design.shape[1] or singular[0] > 100 * singular[-1]:
        raise ValueError("Stationary poses must spread across three axes")
    xx, yy, zz, xy, xz, yz, *linear = coeff
    form = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    if np.linalg.eigvalsh(form).min() <= 0:
        raise ValueError("Stationary readings do not define a positive ellipsoid")
    bias = -0.5 * np.linalg.solve(form, linear)
    scales, vectors = np.linalg.eigh(form / (1 + bias @ form @ bias))
    inverse = (vectors * np.sqrt(scales)) @ vectors.T
    return (1000 * bias, inverse), float(singular[0] / singular[-1])


def stationary_audit(poses, validation):
    fit, condition = fit_gravity_magnitude(poses)
    before = pose_medians(validation)
    after = correct(before, fit)
    return {
        "pose_design_condition": condition,
        "reserved_poses": len(before),
        "raw_worst_gravity_error_mg": float(
            np.max(abs(np.linalg.norm(before, axis=1) - 1000))
        ),
        "corrected_worst_gravity_error_mg": float(
            np.max(abs(np.linalg.norm(after, axis=1) - 1000))
        ),
        "bias_mg": fit[0].tolist(),
        "inverse_response": fit[1].tolist(),
    }


def check_faces(fits, validation):
    """Score reserved static directions without using them to fit the sensor."""
    if not validation:
        raise ValueError("At least one independent validation pose is required")
    expected = np.asarray([pose["direction_g"] for pose in validation], dtype=float)
    if expected.shape != (len(validation), 3) or not np.allclose(
        np.linalg.norm(expected, axis=1), 1, rtol=0, atol=1e-6
    ):
        raise ValueError("Validation directions must be unit XYZ vectors")
    measured = np.array(
        [np.median(anchor_rows(pose["samples_mg"]), axis=0) for pose in validation]
    )
    results = {}
    for name, fit in fits.items():
        corrected = correct(measured, fit)
        amplitude = np.linalg.norm(corrected, axis=1)
        if np.any(amplitude <= 1e-9):
            raise ValueError("Validation pose has no stationary gravity vector")
        alignment = np.sum(corrected * expected, axis=1) / amplitude
        degrees = np.rad2deg(np.arccos(np.clip(alignment, -1, 1)))
        results[name] = {
            "worst_direction_error_deg": float(degrees.max()),
            "worst_gravity_magnitude_error_mg": float(np.max(abs(amplitude - 1000))),
        }
    return results


def best_direction_match(validation):
    return min(
        validation, key=lambda mode: validation[mode]["worst_direction_error_deg"]
    )


def modeled_device(rng, expected):
    gravity_mg = 1000 * expected
    raw = gravity_mg @ AXIS_RESPONSE + BIAS_MG
    return np.rint(raw + rng.normal(0, NOISE_MG, raw.shape))


def perturb_poses(rng, directions, degrees):
    perturb = rng.normal(size=directions.shape)
    perturb -= np.sum(perturb * directions, axis=1)[:, None] * directions
    perturb /= np.linalg.norm(perturb, axis=1)[:, None]
    radians = np.deg2rad(degrees)
    return np.cos(radians) * directions + np.sin(radians) * perturb


def face_model(seed, jig_error_deg):
    rng = np.random.default_rng(seed)
    actual = perturb_poses(rng, FACE_DIRECTIONS, jig_error_deg)
    captures = {
        face: modeled_device(rng, np.repeat(axis[None, :], RATE, axis=0))
        for face, axis in zip(FACES, actual, strict=True)
    }
    validation = [
        {
            "direction_g": axis,
            "samples_mg": modeled_device(rng, np.repeat(axis[None, :], RATE, axis=0)),
        }
        for axis in OBLIQUE_DIRECTIONS
    ]
    fits = fit_faces(captures)
    extra = perturb_poses(rng, EDGE_DIRECTIONS, jig_error_deg)
    stationary = [*captures.values()] + [
        modeled_device(rng, np.repeat(axis[None, :], RATE, axis=0)) for axis in extra
    ]
    fits[GRAVITY_FIT], _ = fit_gravity_magnitude(stationary)
    return fits, check_faces(fits, validation)


def drum_replay(time, travel, fits, seed, *, varying_pitch):
    rng = np.random.default_rng(seed)
    frame, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    frame[:, -1] *= np.linalg.det(frame)
    pitch = 30 + 12 * np.sin(2 * np.pi * 0.17 * time) if varying_pitch else 30
    truth = gravity(travel, pitch) @ frame
    calibration_marks = gravity(SETUP_MM, 30) @ frame
    samples = modeled_device(rng, truth / 1000)
    anchors = [
        modeled_device(rng, np.repeat(mark[None, :], RATE, axis=0) / 1000)
        for mark in calibration_marks
    ]
    phase = (seed % 3) * PACKET_ROWS // 3
    ends = np.arange(phase + PACKET_ROWS - 1, len(time), PACKET_ROWS)
    sensor = ends * NS // RATE
    keep, receipt = delivery_clock(sensor, "jitter", None)
    packets = samples[ends[keep, None] + np.arange(1 - PACKET_ROWS, 1)]
    ticks = np.arange(round(len(time) * DISPLAY_HZ / RATE)) / DISPLAY_HZ
    outputs = {}
    for name, fit in fits.items():
        calibration = ThreeLevelCalibration.fit(
            *(correct(mark, fit) for mark in anchors), rotor_axis=True
        )
        level = replay_packets(
            calibration,
            RATE,
            sensor[keep] + NS,
            receipt,
            correct(packets, fit),
            ticks,
            modes=("last 30 ms",),
        )[:, 0]
        outputs[name] = level_to_mm(level, SETUP_MM)
    return ticks, outputs


def hold_benchmark():
    time = np.arange(PROFILE_S[-1] * RATE) / RATE
    results = {}
    for jig_error in (0, 1, 3, 8):
        rows = {}
        selected = Counter()
        for seed in range(REPEATS):
            fits, static = face_model(seed, jig_error)
            winner = best_direction_match(
                {name: scores for name, scores in static.items() if name != GRAVITY_FIT}
            )
            selected[winner] += 1
            for varying in (False, True):
                ticks, outputs = drum_replay(
                    time, positions(time), fits, seed, varying_pitch=varying
                )
                for name, output in outputs.items():
                    scored = {**static[name], **score(ticks, output)}
                    rows.setdefault((varying, name), []).append(scored)
                    if name == winner:
                        rows.setdefault(
                            (varying, "selected by independent pose"), []
                        ).append(scored)
        results[str(jig_error)] = {
            label: {
                name: {
                    key: float(np.median([item[key] for item in rows[varying, name]]))
                    for key in rows[varying, name][0]
                }
                for name in (*fits, "selected by independent pose")
            }
            for varying, label in (
                (False, "fixed inclination"),
                (True, "changing inclination"),
            )
        }
        results[str(jig_error)]["independent_pose_selections"] = dict(selected)
    return results


def pilot_drive(replay):
    """Use recorded Vernier traces as the known mechanical input to the simulated drum."""
    trials = [t for t in load_trials(replay) if t.repeat in (5, 6)]
    fits, _ = face_model(24, 1)
    scores = []
    for trial in trials:
        time = trial.elapsed_ms[trial.score_span] / 1000
        time -= time[0]
        reference = trial.references[trial.score_span, 1]
        native = np.arange(round(time[-1] * RATE) + 1) / RATE
        travel = np.interp(native, time, (reference - 0.5) * 8)
        display, outputs = drum_replay(
            native, travel, fits, trial.number, varying_pitch=True
        )
        ix = np.searchsorted(display, time + 1e-9, side="right") - 1
        take = time >= 1
        attempts = np.column_stack(list(outputs.values()))[ix[take]] / 8 + 0.5
        if not np.isfinite(attempts).all():
            raise ValueError(
                "One of the modeled waveforms has incomplete paired coverage"
            )
        scores.append(vernier_scores(reference[take], attempts))
    aggregate = balanced(np.asarray(scores), trials, range(len(trials)))
    return {
        "trials": len(trials),
        "methods": {
            name: {key: float(row[OUTCOMES.index(key)]) for key in METRICS}
            for name, row in zip(fits, aggregate, strict=True)
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    source = cli.add_mutually_exclusive_group()
    source.add_argument(
        "--captures",
        type=Path,
        help="Audit a real six-face capture instead of simulating.",
    )
    source.add_argument(
        "--stationary",
        type=Path,
        help="Audit stationary XYZ poses without orientation labels.",
    )
    args = cli.parse_args()
    with threadpool_limits(1):
        if args.captures:
            data = json.loads(args.captures.read_bytes())
            fits = fit_faces(data["faces"])
            validation = check_faces(fits, data["validation"])
            result = {
                "validation": validation,
                "best_oblique_direction_match": best_direction_match(validation),
                "fits": {
                    name: {
                        "bias_mg": bias.tolist(),
                        "inverse_response": inverse.tolist(),
                    }
                    for name, (bias, inverse) in fits.items()
                },
            }
        elif args.stationary:
            data = json.loads(args.stationary.read_bytes())
            result = stationary_audit(data["poses"], data["validation"])
        else:
            result = {
                "holds": hold_benchmark(),
                "vernier_driven": pilot_drive(args.replay),
            }
        print(json.dumps(result, indent=2, allow_nan=False))
