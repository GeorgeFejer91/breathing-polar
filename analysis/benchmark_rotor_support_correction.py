# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "pyxdf==1.17.5", "pandas==3.0.1"]
# ///
"""Test a locked-drum support correction with one virtual Polar H10."""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
from benchmark_circumference_linkage import ROTOR_RADIUS_MM
from benchmark_linkage_packets import NS, replay_packets
from benchmark_rotor_axis_setup import gravity
from benchmark_standing_chest_depth import (
    DATASET,
    DT,
    back_frame,
    clean,
    paired_trial,
    previous_sample,
    relative_seconds,
    sample,
)
from benchmark_straight_back_packets import (
    ANCHORS,
    PACKET_SAMPLES,
    UPDATE_HZ,
    delivery_clock,
    modeled_travel,
    reversals,
    summarize_standing,
)
from benchmark_straight_back_reversals import motion_blocks
from benchmark_straight_back_support import DRIVE, cohorts, read_tracks
from check_polar_linkage import level_to_mm
from polar_voluntary_tracker import ThreeLevelCalibration
from threadpoolctl import threadpool_limits

RATE = 200
NOISE_MG = 2.0
FRACTIONS = (0.25, 1.0)
CORRECTIONS = {"uncorrected": 0.0, "half correction": 0.5, "full correction": 1.0}


def rotor_frame(calibration):
    center, tangent = calibration.center, calibration.tangent
    return np.column_stack((center, tangent, np.cross(center, tangent)))


def inclination(local):
    return np.arctan2(local[..., 2], np.hypot(local[..., 0], local[..., 1]))


def learn_support(calibration, rows, ridge, *, neutral=None):
    """Fit the observed angular error during a deliberate fixed-drum capture."""
    local = rows[np.isfinite(rows).all(axis=1)] @ rotor_frame(calibration)
    if not len(local):
        return (0.0, 0.0)
    tilt = inclination(local)
    anchor = float(np.median(tilt)) if neutral is None else float(neutral)
    if np.ptp(tilt) < np.deg2rad(0.5):
        return (anchor, 0.0)
    offset = tilt - anchor
    error = np.arctan2(local[:, 1], local[:, 0])
    slope = (offset @ error) / (offset @ offset + len(local) * ridge**2)
    return anchor, float(np.clip(slope, -3, 3))


def remove_support(calibration, rows, fit):
    """Rotating the drum does not change the inclination used for correction."""
    neutral, slope = fit
    if slope == 0:
        return rows
    frame = rotor_frame(calibration)
    local = rows @ frame
    error = slope * (inclination(local) - neutral)
    cos, sin = np.cos(error), np.sin(error)
    x, y, z = np.moveaxis(local, -1, 0)
    rotated = np.stack((x * cos + y * sin, y * cos - x * sin, z), axis=-1)
    return rotated @ frame.T


def support_track(data, axes, *, axles, route):
    time, waves, raw, angle, sync = read_tracks(data, axes, axles=axles, route=route)
    _, forward = back_frame(data["xyz"])
    pitch = np.arcsin(np.clip(forward @ axes[0], -1, 1))
    stamps = relative_seconds(data["time_merged"])
    axial = sample(stamps - stamps[0], pitch, time)
    axial[~np.isfinite(angle[:, 0])] = np.nan
    return time, waves, raw, np.column_stack((angle, axial)), sync


def calibration_for(setup, transfer):
    neutral = float(np.nanmedian(setup[:, 1]))
    anchor_rows = np.rint(gravity(ANCHORS, np.rad2deg(neutral)))
    calibration = ThreeLevelCalibration.fit(
        *(np.repeat(row[None, :], 12, axis=0) for row in anchor_rows), rotor_axis=True
    )
    shift, pitch = setup.T
    locked = gravity(
        ROTOR_RADIUS_MM * transfer * shift,
        np.rad2deg(neutral + transfer * (pitch - neutral)),
    )
    rng = np.random.default_rng(42)
    locked = np.rint(locked + rng.normal(0, NOISE_MG, locked.shape))
    center = inclination(anchor_rows[1] @ rotor_frame(calibration))
    fit = learn_support(calibration, locked, np.deg2rad(0.5), neutral=center)
    return calibration, neutral, fit


def readout(
    displacement,
    support,
    rate,
    phase,
    schedule,
    transition,
    *,
    calibration_pack,
    transfer,
):
    calibration, neutral, fit = calibration_pack
    turn, tilt = support.T
    travel = modeled_travel(displacement, turn, tilt_transfer=transfer)
    xyz = gravity(travel, np.rad2deg(neutral + transfer * (tilt - neutral)))
    source_rate = round(1 / DT)
    native_indices = np.arange(len(xyz) * rate // source_rate) * source_rate // rate
    native = xyz[native_indices]
    native = np.rint(
        native + np.random.default_rng(42 + phase).normal(0, NOISE_MG, native.shape)
    )
    ends = np.arange(phase + PACKET_SAMPLES - 1, len(native), PACKET_SAMPLES)
    stamps = ends * NS // rate
    packets = native[ends[:, None] + np.arange(1 - PACKET_SAMPLES, 1)]
    keep, receipt = delivery_clock(stamps, schedule, transition)
    available = np.isfinite(packets[keep]).all(axis=(1, 2))
    packets, receipt, stamps = (
        packets[keep][available],
        receipt[available],
        stamps[keep][available],
    )
    time = np.arange(round(len(displacement) * DT * UPDATE_HZ)) / UPDATE_HZ
    levels = []
    for strength in CORRECTIONS.values():
        corrected = remove_support(calibration, packets, (fit[0], strength * fit[1]))
        levels.append(
            replay_packets(
                calibration,
                rate,
                stamps + NS,
                receipt,
                corrected,
                time,
                modes=("last 30 ms",),
            )[:, 0]
        )
    return time, DRIVE.distance(level_to_mm(np.column_stack(levels), ANCHORS))


def standing(people, transfer):
    by_wearer = {}
    for wearer, track in people.items():
        params = calibration_for(track["setup_angle"], transfer)
        waves_cal = dict.fromkeys(CORRECTIONS, (0.0, track["span"]))
        waves_cal["reference"] = track["reference_scale"]
        trials = {}
        for i, (time, displacement, support, sync, _, reference) in enumerate(
            track["trials"]
        ):
            ticks, estimates = readout(
                displacement,
                support,
                RATE,
                (i % 3) * PACKET_SAMPLES // 3,
                "jitter",
                None,
                calibration_pack=params,
                transfer=transfer,
            )
            waves = {
                name: previous_sample(ticks, values, np.round(time, 9))
                for name, values in zip(CORRECTIONS, estimates.T, strict=True)
            }
            if row := paired_trial(
                (time, waves, sync),
                reference,
                match_waveforms=True,
                step_signals=waves,
                phase_calibration=waves_cal,
            ):
                trials[i] = row
        if trials:
            by_wearer[wearer] = {
                "trials": trials,
                "scales": waves_cal,
                "setup_sign": {},
            }
    return summarize_standing(by_wearer, tuple(CORRECTIONS))


def measured_reversals(people, transfer):
    totals = {name: {} for name in CORRECTIONS}
    for track in people.values():
        blocks = list(motion_blocks(track, slice(None)))
        if not blocks:
            continue
        params = calibration_for(track["setup_angle"], transfer)
        observe = partial(readout, calibration_pack=params, transfer=transfer)
        scores = reversals(
            blocks,
            RATE,
            "jitter",
            observe=observe,
            names=CORRECTIONS,
            assess_full_hold=True,
        )
        for name, counts in scores.items():
            for key in (
                "reversals",
                "responses_by_1s",
                "pairs_passing",
                "false_steps_during_hold",
                "pairs_with_full_hold_coverage",
            ):
                totals[name][key] = totals[name].get(key, 0) + counts[key]
    return totals


def simulated_holds():
    clock = np.arange(0, 18, DT)
    path = np.interp(clock, [0, 2, 6, 10, 14, 18], [-12, -12, 12, 12, -12, -12])
    tilt = np.deg2rad(5 * np.sin(2 * np.pi * 0.25 * clock))
    setup = np.column_stack((1.2 * tilt, tilt))
    params = calibration_for(setup, 1)
    results = {}
    for label, support in (
        ("same oblique direction", setup),
        ("shaft-only rotation", np.column_stack((1.2 * tilt, 0 * tilt))),
        ("opposing oblique direction", np.column_stack((-1.2 * tilt, tilt))),
    ):
        ticks, values = readout(
            path, support, RATE, 0, "jitter", None, calibration_pack=params, transfer=1
        )
        result = {}
        for name, height in zip(CORRECTIONS, values.T, strict=True):
            hold_error = []
            for start, target in ((6, 12), (14, -12)):
                tail = height[(ticks >= start + 2) & (ticks < start + 4)]
                hold_error.append(float(np.max(abs(tail - target))))
            result[name] = {"worst_late_hold_error_mm": max(hold_error)}
        results[label] = result
    return results


def report(root):
    _, people = cohorts(root, axles=(0,), track_reader=support_track)
    return clean(
        {
            "source": DATASET,
            "reserved_people": len(people),
            "simulated_box": simulated_holds(),
            "recorded_support_reversals": {
                str(fraction): measured_reversals(people, fraction)
                for fraction in FRACTIONS
            },
            "standing_waveforms": {
                str(fraction): standing(people, fraction) for fraction in FRACTIONS
            },
        }
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    with threadpool_limits(limits=1):
        print(json.dumps(report(parser.parse_args().data), indent=2, allow_nan=False))
