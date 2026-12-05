# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Replay a virtual single-H10 expansion mount across orientations and packet delivery."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from benchmark_optical_linkage import path_lengths, relative_angle
from benchmark_optical_packet_lead import hold_scores
from benchmark_optical_placement import (
    HOLD_WEARERS,
    SOURCE_HZ,
    quiet_holds,
    shape_frame,
    unit,
    window,
)
from benchmark_polar_only import packet_grid
from polar_repeat_setup import MAX_AGE
from polar_signal_processing import ema
from scipy.io import loadmat
from scipy.spatial.transform import Rotation
from score_wearer_control import cycle_score, waveform
from threadpoolctl import threadpool_limits

ELEVATIONS = (0, 30, 60, 90)
AXIS_ANGLES = (0, 30, 60, 90)
PATHS = ("along_1", "along_2")
RADIUS_MM = 15
DISPLACEMENT_LIMIT_MM = 7.5
SOURCE_BLOCK = 36
MIN_VISIBLE_G = 0.20
MIN_SETUP_ANGLE = np.deg2rad(5)


def rotation_axes(angle_deg):
    """Rotor axis between chest lateral and negative chest normal."""
    angle = np.deg2rad(angle_deg)
    axle = np.array([np.cos(angle), 0.0, -np.sin(angle)])
    head = np.array([0.0, 1.0, 0.0])
    return head, np.cross(axle, head)


def raw_linkage(frame, gravity, travel, angle_deg):
    """Local gravity seen through the rotation of the ideal 15 mm rotor."""
    head, cross = rotation_axes(angle_deg)
    g = frame @ gravity
    along, across = g @ head, g @ cross
    theta = travel / RADIUS_MM
    c, s = np.cos(theta), np.sin(theta)
    return (
        g
        + (c * along - s * across - along)[:, None] * head
        + (s * along + c * across - across)[:, None] * cross
    )


def read_linkage(local, angle_deg):
    head, cross = rotation_axes(angle_deg)
    along, across = local @ head, local @ cross
    return np.arctan2(across, along), np.hypot(across, along)


def on_clock(raw, n, *, quantized, bundle=SOURCE_BLOCK, tail_samples=12):
    """Read the most recent samples available at each completed virtual packet."""
    end = np.arange(bundle - 1, len(raw), bundle)
    last = end / SOURCE_HZ
    tail = raw[np.maximum(0, end[:, None] - np.arange(tail_samples - 1, -1, -1))]
    if quantized:
        tail = np.rint(1000 * tail) / 1000
    packets = tail.mean(axis=1)
    clock = 0.35 + np.arange(n) / 10
    latest, fresh, _ = packet_grid(last, packets, clock, max_age=MAX_AGE)
    return np.where(fresh[:, None], latest, np.nan)


def virtual_gravity(grid, neutral, elevation):
    """Rotate the gravity direction without changing the source chest mechanics."""
    outer = shape_frame(grid[neutral][:, [0, 3]][:, :, [0, 3]])
    vertical = np.array([0.0, 0.0, 1.0])
    y = np.median(outer[:, 1], axis=0)
    y = unit(y - (y @ vertical) * vertical)
    lateral = np.cross(y, vertical)
    phi = np.deg2rad(elevation)
    gravity = vertical * np.cos(phi) + y * np.sin(phi)
    side = np.cross(gravity, lateral)
    perturbations = np.deg2rad(2) * np.array([lateral, -lateral, side, -side])
    return gravity, Rotation.from_rotvec(perturbations).apply(gravity)


def anchor(signal, low, high=None):
    """Fix the offset and gain in setup and apply the affine mapping across its range."""
    if high is None:
        a, b = np.quantile(signal[low], (0.1, 0.9))
    else:
        a, b = np.median(signal[low]), np.median(signal[high])
    return signal - a, float(b - a)


def read_assemblies(grid, pre, low, high, clock, quantized, bundle):
    frame = shape_frame(grid[:, 1:3, 1:3])
    paths = path_lengths(grid)
    for location in PATHS:
        length = paths[location]
        start = np.median(length[pre])
        travel = length - start
        excursion = float(np.max(np.abs(travel)))
        ideal, width = anchor(
            np.interp(clock, np.arange(len(travel)) / SOURCE_HZ, travel), low, high
        )
        if abs(width) > 0.25:
            yield (
                location + "/ideal length readout",
                ema(ideal / width, 0.25),
                None,
                excursion,
                None,
            )
        released_length = on_clock(
            travel[:, None],
            len(clock),
            quantized=False,
            bundle=bundle,
        )[:, 0]
        released, width = anchor(released_length, low, high)
        if abs(width) > 0.25:
            yield (
                location + "/packet length readout",
                ema(released / width, 0.25),
                None,
                excursion,
                None,
            )
        for elevation in ELEVATIONS:
            gravity, shifted = virtual_gravity(grid, pre, elevation)
            for axis in AXIS_ANGLES:
                raw = raw_linkage(frame, gravity, travel, axis)
                arrived = on_clock(raw, len(clock), quantized=quantized, bundle=bundle)
                angle, visible = read_linkage(arrived, axis)
                center = angle[np.flatnonzero(low)[0]]
                anchored, span = anchor(relative_angle(angle, center), low, high)
                visibility = float(np.quantile(visible[low], 0.05))
                if visibility < MIN_VISIBLE_G or abs(span) < MIN_SETUP_ANGLE:
                    continue
                trace = ema(anchored / span, 0.25)
                lean = []
                for g in shifted:
                    angle_moved, _ = read_linkage(
                        on_clock(
                            raw_linkage(frame, g, travel, axis),
                            len(clock),
                            quantized=quantized,
                            bundle=bundle,
                        ),
                        axis,
                    )
                    lean.append(abs(relative_angle(angle_moved, angle)) / abs(span))
                yield (
                    f"{location}/{elevation} deg elevation/{axis} deg rotor",
                    trace,
                    visibility,
                    excursion,
                    np.column_stack(lean),
                )


def optical_trials(archive):
    """Yield the published trial number, optical channels and aligned BIOPAC channels."""
    with ZipFile(archive) as source:
        for member in sorted(source.namelist()):
            if Path(member).suffix.lower() != ".mat":
                continue
            number = int(Path(member).stem.split("T")[-1])
            with source.open(member) as file:
                data = loadmat(file, variable_names=("vicon_s", "mp36_s"))
            xyz, biopac = data["vicon_s"], data["mp36_s"]
            if xyz.shape == (60, biopac.shape[1]):
                yield number, xyz, biopac


def records(archive, *, irregular, quantized, bundle):
    for number, xyz, biopac in optical_trials(archive):
        clock = 0.35 + np.arange(int((xyz.shape[1] / SOURCE_HZ - 1) * 10)) / 10
        native = np.arange(xyz.shape[1]) / SOURCE_HZ
        grid = xyz.T[:, :48].reshape(-1, 4, 4, 3)
        if irregular:
            pre, low, high = native < 30, clock < 30, None
            raw_ref = biopac[1]
            bouts = ()
        else:
            bouts = quiet_holds(biopac[0], biopac[3])
            if len(bouts) < 2:
                continue
            first, _ = bouts[0]
            pre = window(native, first - 6, first - 1.5)
            low = window(clock, first - 6, first - 1.5)
            high = window(clock, first + 1.5, first + 5.5)
            raw_ref = xyz[[56, 59]].mean(axis=0)
        ref, span = anchor(np.interp(clock, native, raw_ref), low, high)
        if abs(span) < 1e-8:
            continue
        ref = ema(ref / span, 0.25)
        for name, trace, visibility, excursion, lean in read_assemblies(
            grid, pre, low, high, clock, quantized, bundle
        ):
            if irregular:
                mask = clock >= 30
                check = {
                    **waveform(ref[mask], trace[mask]),
                    **cycle_score(clock[mask], ref[mask], trace[mask], 0.20),
                }
                yield name, number, excursion, visibility, check
            else:
                for start, end in bouts[1:]:
                    check = hold_scores(clock, ref, trace, start, end)
                    held = window(clock, start + 1.5, start + 5.5)
                    check["max_lean_error"] = (
                        float(np.max(lean[held])) if lean is not None else 0.0
                    )
                    yield (
                        name,
                        HOLD_WEARERS[number - 1],
                        excursion,
                        visibility,
                        check,
                    )


def summarize(rows, *, irregular):
    groups = {}
    for name, person, excursion, visible, result in rows:
        groups.setdefault(name, {}).setdefault(person, []).append(
            (excursion, visible, result)
        )
    report = {}
    metrics = (
        (
            "signed_r",
            "phase_locking",
            "phase_coverage",
            "level_rmse",
            "peak_mae",
            "trough_mae",
        )
        if irregular
        else (
            "r",
            "plateau_mae",
            "plateau_drift_error",
            "entry_gain",
            "release_gain",
            "max_lean_error",
        )
    )
    for name, people in groups.items():
        report[name] = {
            "wearers": len(people),
            "scored_windows": sum(map(len, people.values())),
            "wearers_beyond_bench_travel": sum(
                any(e > DISPLACEMENT_LIMIT_MM for e, _, _ in rows)
                for rows in people.values()
            ),
            "max_excursion_mm": max(e for rows in people.values() for e, _, _ in rows),
            "min_setup_visible_g": min(
                (v for rows in people.values() for _, v, _ in rows if v is not None),
                default=None,
            ),
        }
        for metric in metrics:
            estimates = []
            for trials in people.values():
                values = [entry.get(metric) for _, _, entry in trials]
                finite = [v for v in values if v is not None and np.isfinite(v)]
                if finite:
                    estimates.append(np.median(finite))
            if estimates:
                report[name][metric] = float(np.median(estimates))
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("holds", type=Path)
    cli.add_argument("irregular", type=Path)
    cli.add_argument("--unrounded", action="store_true")
    cli.add_argument("--packet-ms", type=int, choices=(100, 360), default=360)
    args = cli.parse_args()
    with threadpool_limits(1):
        result = {
            "holds": summarize(
                records(
                    args.holds,
                    irregular=False,
                    quantized=not args.unrounded,
                    bundle=args.packet_ms // 10,
                ),
                irregular=False,
            ),
            "irregular": summarize(
                records(
                    args.irregular,
                    irregular=True,
                    quantized=not args.unrounded,
                    bundle=args.packet_ms // 10,
                ),
                irregular=True,
            ),
        }
        print(json.dumps(result, indent=2, allow_nan=False))
