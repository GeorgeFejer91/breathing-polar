# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare respiratory-band calibration directions with a frozen tilt readout."""

import argparse
import json
import re
from functools import partial
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from benchmark_polar_only import packet_grid, spans, unit
from benchmark_volitional_feedback import ROOT, pilot_screen
from benchmark_volitional_posture import posture_bank, setup_tangent
from polar_signal_processing import HZ, ema
from scipy.linalg import eigh, null_space
from scipy.signal import butter, sosfiltfilt
from threadpoolctl import threadpool_limits

SMOOTHING = (0.12, 0.35, 0.65)


def gravity_grid(packet, xyz, time, smoothing):
    grid, fresh, _ = packet_grid(packet, xyz, time)
    gravity = np.full((len(time), 3), np.nan)
    for frame in spans(fresh):
        gravity[frame] = unit(ema(grid[frame], smoothing))
    return gravity, fresh


def calibration_axis(setup, artifact_penalty):
    """Learn a direction once from the completed setup. Output later stays unfiltered in band."""
    basis = null_space(unit(setup.mean(axis=0))[None, :])
    coordinates = setup @ basis
    sos = butter(2, (0.06, 0.55), btype="bandpass", fs=HZ, output="sos")
    breathing = sosfiltfilt(sos, coordinates, axis=0)
    signal = np.cov(breathing.T)
    if artifact_penalty is None:
        _, vectors = eigh(signal)
    else:
        residual = np.cov((coordinates - breathing).T)
        floor = max(1e-10, artifact_penalty * np.trace(residual) / 2)
        _, vectors = eigh(signal, residual + floor * np.eye(2))
    return unit(basis @ vectors[:, -1])


def fixed_readout(gravity, setup, axis, gain=1):
    lo, center, hi = np.quantile(setup @ axis, [0.05, 0.50, 0.95])
    scale = max(0.002, 1.4 * (hi - lo))
    return 0.5 + gain * ((gravity @ axis) - center) / scale


def polar_bank(packet, xyz, setup, windows, time, *, method):
    relative = time - windows[0][-2]
    output = {}
    for smoothing in SMOOTHING:
        samples, fresh = gravity_grid(packet, xyz, time, smoothing)
        calibration = unit(ema(setup[30], smoothing))
        cued = (relative >= 0) & (relative < 20) & fresh
        phase = np.sin(2 * np.pi * 0.1 * relative[cued])
        polarity = setup_tangent(calibration, samples[cued], phase)[:, 0]
        penalties = (0.10, 0.50, 1.50) if method == "motion_penalized" else (None,)
        for penalty in penalties:
            axis = (
                polarity
                if method == "cue_direction"
                else calibration_axis(calibration, penalty)
            )
            if axis @ polarity < 0:
                axis = -axis
            for gain in (0.8, 1.0, 1.4):
                output[smoothing, penalty, gain, "fixed"] = fixed_readout(
                    samples, calibration, axis, gain
                )
    return output


def load_wow_stream(archive, name, columns):
    with archive.open(name) as member:
        result = np.loadtxt(
            member,
            delimiter=",",
            usecols=range(columns + 1),
            encoding="utf-8-sig",
            converters={0: lambda value: np.datetime64(value, "us").astype("i8") / 1e6},
            ndmin=2,
        )
    result = result[np.argsort(result[:, 0], kind="stable")]
    time, start, count = np.unique(result[:, 0], return_index=True, return_counts=True)
    return time, np.add.reduceat(result[:, 1:], start, axis=0) / count[:, None]


def read_wow_session(archive, prefix, *, alternate=False):
    imu_time, xyz = load_wow_stream(archive, prefix + "_imu_out.csv", 3)
    ref_time, gauge = load_wow_stream(archive, prefix + "_rr_out.csv", 1)
    left = max(imu_time[0], ref_time[0])
    right = min(imu_time[-1], ref_time[-1])
    relative = np.arange(0, right - left, 1 / HZ)
    time = left + relative
    gravity, fresh = gravity_grid(imu_time, xyz, time, 0.35)
    ref, ref_fresh, _ = packet_grid(ref_time, gauge, time)
    valid = fresh & ref_fresh
    initial = relative < 60
    if np.count_nonzero(valid & initial) < 55 * HZ:
        raise ValueError(f"{prefix} has less than 55 s of shared setup")
    longest = max(spans(fresh & initial), key=lambda span: span.stop - span.start)
    if longest.stop - longest.start < 30 * HZ:
        raise ValueError(f"{prefix} lacks a continuous 30 s setup segment")
    setup = gravity[longest]
    ref = ref[:, 0]
    lo, median, hi = np.quantile(ref[valid & initial], (0.05, 0.50, 0.95))
    if hi <= lo:
        raise ValueError(f"{prefix} has a constant reference setup signal")
    alternative = (
        packet_grid(*load_wow_stream(archive, prefix + "_rr2_out.csv", 1), time)
        if alternate
        else None
    )
    second = (
        np.where(alternative[1], alternative[0][:, 0], np.nan) if alternative else None
    )
    return setup, gravity, valid, initial, (ref - median) / (hi - lo), second


def wow_scores(session, source, penalty):
    _, gravity, valid, initial, ref, second = session
    (
        calibration,
        source_gravity,
        source_valid,
        source_initial,
        source_ref,
        source_second,
    ) = source
    axis = calibration_axis(calibration, penalty)
    wave = fixed_readout(gravity, calibration, axis)
    score = valid & ~initial
    r = np.corrcoef(wave[score], ref[score])[0, 1]
    source_score = source_valid & source_initial
    source_wave = fixed_readout(source_gravity[source_score], calibration, axis)
    setup_r = np.corrcoef(source_wave, source_ref[source_score])[0, 1]
    span = np.ptp(np.quantile(wave[score], (0.05, 0.95)))
    ref_span = np.ptp(np.quantile(ref[score], (0.05, 0.95)))
    # This offline diagnostic discards level shifts between fixed 30 s windows.
    windows = []
    for window in range(60 * HZ, len(score) - 30 * HZ + 1, 30 * HZ):
        bounds = slice(window, window + 30 * HZ)
        paired = np.column_stack((wave[bounds], ref[bounds]))[score[bounds]]
        if len(paired) >= 24 * HZ:
            windows.append(paired - paired.mean(axis=0))
    shorter_r = np.corrcoef(np.concatenate(windows).T)[0, 1] if windows else None
    result = {
        "absolute_r": float(abs(r)),
        "first_gauge_setup_r_diagnostic": float(setup_r),
        "r_signed_using_source_setup_gauge_diagnostic": float(np.sign(setup_r) * r),
        "absolute_short_window_centered_r_diagnostic": float(abs(shorter_r))
        if shorter_r is not None
        else None,
        "excursion_ratio": float(span / ref_span),
        "absolute_output_center_displacement": float(abs(np.median(wave[score]) - 0.5)),
        "coverage": float(score.sum() / np.count_nonzero(~initial)),
    }
    if source_second is not None and second is not None:
        source_score &= np.isfinite(source_second)
        score &= np.isfinite(second)
        second_setup_r = np.corrcoef(
            fixed_readout(source_gravity[source_score], calibration, axis),
            source_second[source_score],
        )[0, 1]
        second_r = np.corrcoef(wave[score], second[score])[0, 1]
        result["second_gauge_signed_diagnostic"] = float(
            np.sign(second_setup_r) * second_r
        )
        result["second_gauge_setup_r_diagnostic"] = float(second_setup_r)
        result["two_gauges_r_in_source_setup"] = float(
            np.corrcoef(source_ref[source_score], source_second[source_score])[0, 1]
        )
        result["two_gauges_r_in_score_window"] = float(
            np.corrcoef(ref[score], second[score])[0, 1]
        )
    return result


def wow_report(path):
    report, skipped = [], []
    with ZipFile(path) as archive:
        names = set(archive.namelist())
        pattern = re.compile(
            r"DataSet_([A-Z0-9]+)/_Subject([0-9]+)_[A-Z0-9_]+/test[0-9]+_"
            r"(sitting|standing|fowler|fuller|moving)_imu_out[.]csv"
        )
        sessions = {}
        for name in sorted(names):
            match = pattern.fullmatch(name)
            if not match:
                continue
            patch, wearer, context = match.groups()
            prefix = name.removesuffix("_imu_out.csv")
            if prefix + "_rr_out.csv" not in names:
                skipped.append(
                    {"file": name, "reason": "primary strain channel missing"}
                )
                continue
            context = "fowler" if context == "fuller" else context
            try:
                sessions[patch, int(wearer), context] = read_wow_session(
                    archive, prefix, alternate=prefix + "_rr2_out.csv" in names
                )
            except ValueError as exc:
                skipped.append({"file": name, "reason": str(exc)})
        if not sessions:
            raise ValueError("No compatible WoW recordings were found in the archive")
        for (patch, wearer, context), session in sessions.items():
            sitting = sessions.get((patch, wearer, "sitting"))
            row = {
                "patch": patch,
                "wearer": wearer,
                "context": context,
                "axis": {},
            }
            for method, penalty in (("band_PCA", None), ("motion_penalized", 0.5)):
                own = wow_scores(session, session, penalty)
                transfer = wow_scores(session, sitting, penalty) if sitting else None
                row["axis"][method] = {"own_context": own, "seated_setup": transfer}
            report.append(row)
    return {"recordings": report, "skipped": skipped}


def engineering_check():
    time = np.arange(300) / HZ
    resp = 0.018 * np.sin(2 * np.pi * 0.21 * time)
    lean = 0.027 * np.sin(2 * np.pi * 0.018 * time)
    shake = 0.007 * np.sin(2 * np.pi * 1.4 * time)
    upright = np.ones(len(time))
    # Oblique torso drift and movement overlap the breathing channel.
    setup = unit(
        np.column_stack((resp + 0.7 * lean + 0.7 * shake, lean + shake, upright))
    )
    hold = unit(np.array([[0.05, 0, 1], [0.05 + 0.021, 0.03, 1], [-0.045, 0, 1]]))
    result = {}
    for label, penalty in (("band_PCA", None), ("motion_penalized", 0.5)):
        axis = calibration_axis(setup, penalty)
        axis = axis if axis[0] > 0 else -axis
        high, shifted, low = fixed_readout(hold, setup, axis)
        result[label] = {
            "high_level": float(high),
            "low_level": float(low),
            "false_change_from_lean_during_high_hold": float(shifted - high),
        }
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    cli.add_argument("--wow", type=Path)
    args = cli.parse_args()
    with threadpool_limits(1):
        report = {"simulation": engineering_check()}
        for method, bank in (
            ("existing_fixed_center", partial(posture_bank, fixed_only=True)),
            ("cue_direction", partial(polar_bank, method="cue_direction")),
            ("band_PCA", partial(polar_bank, method="band_PCA")),
            ("motion_penalized", partial(polar_bank, method="motion_penalized")),
        ):
            report[method] = pilot_screen(args.data, args.replay, bank)
        if args.wow is not None:
            report["external_WoW"] = wow_report(args.wow)
        print(json.dumps(report, indent=2, allow_nan=False))
