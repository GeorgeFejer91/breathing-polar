# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare H10 vibration features in device and gravity coordinates."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import (
    BASE,
    choose,
    read_pilots,
    summarize,
    uncued_pace,
)
from benchmark_marked_rest_offset import interval
from benchmark_packet_coupling import previous_contiguous, trailing_matrices
from benchmark_polar_only import packet_grid
from benchmark_quiet_levels import PRIMARY
from benchmark_vibration_bands import matrices
from polar_repeat_setup import HZ, MAX_AGE
from polar_vibration import (
    NOISE_G,
    VIBRATION_HZ,
    VIBRATION_PACKET_SAMPLES,
    describe,
    fit_tilt_lead,
)
from reconstruct_pilot_feedback import ROOT
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits
from verify_rest_gain_live import box_hold

FRAMES = ("device", "gravity", "rotation-invariant")
BANDS = ("5–30 Hz", "13–21 Hz")
COUNTS = (1, 3, 5)
RECIPES = tuple(product(FRAMES, BANDS, COUNTS, ("level", "change"), (0.1, 1.0)))
PUBLISHED = ("device", BANDS[0], 5, "level", 0.1)
MATCHED_GRAVITY = ("gravity", *PUBLISHED[1:])


def label(recipe):
    frame, band, count, mode, penalty = recipe
    return f"{frame}, {band}, {count} packets, {mode}, ridge {penalty:g}"


NAMES = (BASE, *(label(recipe) for recipe in RECIPES))


def gravity_frame(gravity, axle):
    """Keep vertical and the setup's transverse axis distinct from the breath direction."""
    norm = np.linalg.norm(gravity, axis=1, keepdims=True)
    if not np.all(np.isfinite(norm) & (norm > 0)):
        raise ValueError("A gravity frame requires a finite nonzero accelerometer mean")
    gravity = gravity / norm
    breath = np.cross(axle, gravity)
    transverse_span = np.linalg.norm(breath, axis=1, keepdims=True)
    if not np.all(transverse_span > 1e-6):
        raise ValueError("The setup axle is parallel to gravity")
    breath /= transverse_span
    return np.stack((breath, np.cross(gravity, breath), gravity), axis=-1)


def covariance_in_gravity_frame(covariance, gravity, axle):
    frame = gravity_frame(gravity, axle)
    return frame.transpose(0, 2, 1) @ covariance @ frame


def spectral_change(packet, values):
    """Compare successive complete packets and clear the difference after a gap."""
    return values - values[previous_contiguous(packet, 1)]


def descriptor_bank(packet, samples, axle):
    spectra = matrices(samples, VIBRATION_HZ)
    # Neither broad-band edge lands on a native 36-sample FFT bin.
    by_band = spectra[-1].real, spectra[1].real
    measured_gravity = np.mean(samples, axis=1)
    bank = {}
    for band, device in zip(BANDS, by_band, strict=True):
        body = covariance_in_gravity_frame(device, measured_gravity, axle)
        # Eigenvalues preserve vibration strengths under arbitrary rigid rotation.
        # Pool these per-packet strengths after rotation has been factored out.
        invariant = np.linalg.eigvalsh(device)
        diagonal = invariant[:, None, :] * np.eye(3)
        for frame, cov in zip(FRAMES, (device, body, diagonal), strict=True):
            for count in COUNTS:
                pooled = trailing_matrices(packet, cov, count)
                values = (
                    np.log(
                        np.maximum(pooled.diagonal(axis1=1, axis2=2), 0) + NOISE_G**2
                    )
                    if frame == "rotation-invariant"
                    else describe(pooled)
                )
                bank[frame, band, count, "level"] = values
                bank[frame, band, count, "change"] = spectral_change(packet, values)
    return bank


def estimate(packet, clock, bank, parent, setup, gain):
    waves, fits = [gain * parent], {}
    for recipe in RECIPES:
        design, fresh, _ = packet_grid(packet, bank[recipe[:4]], clock, max_age=MAX_AGE)
        center, coef = fit_tilt_lead(design[setup], parent[setup], recipe[-1])
        if recipe[3] == "change":
            center = np.zeros_like(center)
        correction = np.where(fresh, (design - center) @ coef, 0)
        correction[: setup.stop] = 0
        waves.append(gain * (parent + correction))
        fits[recipe] = center, coef
    return np.column_stack(waves), fits


def simulation(fits, gain, initial_frame, names):
    """Isolate correction errors due to changing the angle under constant vibration."""
    tick = np.arange(351) / HZ
    packet = np.arange(-2, 35.01, 0.36)
    sample_time = packet[:, None] - np.arange(35, -1, -1) / VIBRATION_HZ
    marks = [0, 4, 8, 12, 16, 20, 21, 25, 27, 31, 35]
    heights = [-1.4, -1.4, 2.2, 2.2, -1.4, -1.4, -1.28, -1.28, 0.6, 0.6, 0.6]
    position = np.interp(tick, marks, heights)
    angle = 0.12 * np.interp(sample_time, marks, heights)
    axial_rotation = angle[..., None] * [0, 1, 0]
    rotations = Rotation.from_rotvec(axial_rotation.reshape(-1, 3)).as_matrix()
    rotations = rotations.reshape(*angle.shape, 3, 3)
    phase = 2 * np.pi * np.arange(36) / 36
    lab_vibration = 0.0025 * np.sin(6 * phase)[:, None] * np.array(
        [1.0, -0.5, 0.4]
    ) + 0.0015 * np.cos(8 * phase)[:, None] * np.array([-0.25, 0.4, 1.0])
    neutral = ([0, 0, 1] + lab_vibration) @ initial_frame.T
    samples = (rotations @ ([0, 0, 1] + lab_vibration)[..., None])[
        ..., 0
    ] @ initial_frame.T
    axle = initial_frame[:, 1]
    bank = descriptor_bank(packet, samples, axle)
    steady = descriptor_bank(packet[:5], np.broadcast_to(neutral, (5, 36, 3)), axle)
    result = {}
    for recipe, (_, coef) in fits.items():
        name = label(recipe)
        if name in names:
            design = packet_grid(packet, bank[recipe[:4]], tick, max_age=MAX_AGE)[0]
            correction = gain * ((design - steady[recipe[:4]][-1]) @ coef)
            wave = position + correction
            result[name] = {
                hold: {
                    **box_hold(wave, target, round(start * HZ)),
                    "final_second_bias": float(
                        np.mean(
                            correction[
                                round((start + 3) * HZ) : round((start + 4) * HZ)
                            ]
                        )
                    ),
                }
                for hold, start, target in (
                    ("high", 8, 2.2),
                    ("low", 16, -1.4),
                    ("small rise", 21, -1.28),
                    ("middle", 27, 0.6),
                )
            }
    return result


def report(data, replay):
    calibrations = []

    def build(streams, timeline, parent, tracker, settings):
        stamps, raw, rate = streams["Accelerometer"]
        packet, clock = timeline.packet, timeline.clock
        width = VIBRATION_PACKET_SAMPLES
        if rate != VIBRATION_HZ or raw.shape != (len(packet) * width, 3):
            raise ValueError("Expected complete native H10 packets")
        np.testing.assert_array_equal(stamps[width - 1 :: width], packet)
        # The second setup tangent is transverse to the principal breath direction.
        samples = raw.reshape(-1, width, 3) / 1000
        axle = tracker.tangent[:, 1]
        bank = descriptor_bank(packet, samples, axle)
        start = timeline.windows[settings["gain_setup_trial"] - 1][-2]
        setup = interval(clock, start, start + 20)
        waves, fits = estimate(packet, clock, bank, parent, setup, settings["gain"])
        setup_packets = (packet >= start) & (packet < start + 20)
        neutral = np.mean(samples[setup_packets], axis=(0, 1), keepdims=False)
        calibrations.append(
            (fits, settings["gain"], gravity_frame(neutral[None], axle)[0])
        )
        return waves

    pilots = read_pilots(data, replay, build, chronological=True)
    development, _ = summarize(pilots, development=True, names=NAMES)
    published = label(PUBLISHED)
    hold_first, eligible = choose(
        {**development, BASE: development[published]}, names=NAMES[1:]
    )
    shape_first = max(eligible, key=lambda n: development[n]["paced"]["r"])
    reserved, rests = summarize(pilots, development=False, names=NAMES)
    retrospective = max(NAMES, key=lambda n: reserved[n]["paced"]["r"])
    quiet = np.concatenate([r["motion"] for r in rests]) <= PRIMARY
    close = np.concatenate([r["errors"] for r in rests]) <= PRIMARY
    leaders = tuple(
        dict.fromkeys(
            (
                BASE,
                published,
                label(MATCHED_GRAVITY),
                hold_first,
                shape_first,
                retrospective,
            )
        )
    )
    for name in leaders:
        col = NAMES.index(name)
        reserved[name]["uncued_pace"] = uncued_pace(rests, col)
        reserved[name]["quiet_and_close"] = int(np.sum((quiet & close)[:, col]))
    return {
        "selection_trials": sum(
            repeat < 5 for paced, _ in pilots for repeat, _ in paced
        ),
        "reserved_trials": sum(
            repeat >= 5 for paced, _ in pilots for repeat, _ in paced
        ),
        "hold_first": hold_first,
        "shape_first": shape_first,
        "retrospective_best_r": retrospective,
        "leaders": leaders,
        "development": development,
        "reserved": reserved,
        "simulated_box": [simulation(*setup, leaders) for setup in calibrations],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
