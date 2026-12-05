# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0", "pyxdf==1.17.5", "pandas==3.0.1"]
# ///
"""Estimate the Polar sensing element's position from an independent drum gauge."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_rotor_sensor_offset import G
from check_polar_timing_marker import CLOCK_DRIFT, NS, contact_uncertainty, inspect_xdf
from export_wearer_control import recorded_raw_acc, recorded_stream
from polar_acc_capture import RAW_ACC_TYPE
from pyxdf import load_xdf
from scipy.signal import savgol_filter
from stream_combiner_gauges import TRAVEL_LABELS, TRAVEL_TYPE

GAUGE_HZ = 100
GAUGE_WINDOW = 11
MAX_GAUGE_GAP_S = 0.025
TIMING_POSITIONS = 33
DRIFT_POSITIONS = 5


def design(angle, velocity, acceleration):
    # Complex coordinates capture rotation and zero bias in the fitted Polar plane.
    return np.column_stack(
        (
            np.exp(1j * angle),
            np.ones(len(angle)),
            -(velocity**2 + 1j * acceleration) / G,
        )
    )


def residual_rms(residual):
    return float(np.sqrt(np.mean(abs(residual) ** 2)))


def fit_motion(angle, velocity, acceleration, sensor):
    rows = design(angle, velocity, acceleration)
    coefficients, _, rank, _ = np.linalg.lstsq(rows, sensor, rcond=1e-8)
    if rank != 3:
        raise ValueError(
            "The sweep has too little independent acceleration to estimate an offset"
        )
    residual = sensor - rows @ coefficients
    return coefficients, residual_rms(residual)


def native_samples(decoded, rate, marker_ns):
    stamps = [
        packet.sensor_ns
        - marker_ns
        + np.arange(1 - len(packet.xyz_mg), 1) * (NS // rate)
        for _, packet in decoded
    ]
    relative = np.concatenate(stamps) / NS
    if np.any(np.diff(relative) <= 0):
        raise ValueError("Native acceleration samples overlap or go backward")
    return relative, np.concatenate([packet.xyz_mg for _, packet in decoded])


def sweep_mask(relative, window, rate):
    start, stop = window
    take = (relative >= start) & (relative < stop)
    available = relative[take]
    gaps = np.diff(np.r_[start, available, stop])
    if len(available) < rate or gaps.max() > 1.5 / rate:
        raise ValueError("A sweep has missing native Polar samples")
    return take


def gauge_motion(time, travel, first, last, radius_mm):
    pad = GAUGE_WINDOW // 2 / GAUGE_HZ + MAX_GAUGE_GAP_S
    low, high = np.searchsorted(time, (first - pad, last + pad))
    if low == 0 or high >= len(time):
        raise ValueError("The drum gauge needs data before and after each sweep")
    clock = time[low - 1 : high + 1]
    observed = travel[low - 1 : high + 1]
    if not np.isfinite(observed).all() or np.max(np.diff(clock)) > MAX_GAUGE_GAP_S:
        raise ValueError("A sweep has missing independent drum samples")
    grid = np.arange(clock[0], clock[-1], 1 / GAUGE_HZ)
    angle = np.interp(grid, clock, observed) / radius_mm
    components = tuple(
        savgol_filter(angle, GAUGE_WINDOW, 3, deriv=d, delta=1 / GAUGE_HZ)
        for d in range(3)
    )
    return grid, components


def clock_fit(relative, sensor, fit, check, gauges, bracket, max_residual_mg):
    def at_clock(samples, zero, drift, gauge):
        grid, motion = gauge
        stamps = zero + samples * (1 + drift)
        return tuple(np.interp(stamps, grid, series) for series in motion)

    candidates = []
    for zero, drift in product(
        np.linspace(*bracket, TIMING_POSITIONS),
        np.linspace(-CLOCK_DRIFT, CLOCK_DRIFT, DRIFT_POSITIONS),
    ):
        training = at_clock(relative[fit], zero, drift, gauges[0])
        coefficients, residual = fit_motion(*training, sensor[fit])
        candidates.append((residual, float(zero), float(drift), coefficients))
    residual, zero, drift, model = min(candidates, key=lambda row: row[0])
    training = at_clock(relative[fit], zero, drift, gauges[0])
    validation = at_clock(relative[check], zero, drift, gauges[1])
    repeat, _ = fit_motion(*validation, sensor[check])
    centered, _, _, _ = np.linalg.lstsq(
        design(*training)[:, :2], sensor[fit], rcond=1e-8
    )
    check_rows = design(*validation)
    offset = model[2]
    compatible = [row for row in candidates if row[0] <= max_residual_mg]
    return {
        "estimated_offset_mm": [float(offset.real), float(offset.imag)],
        "distance_to_axle_mm": float(abs(offset)),
        "validation_refitted_offset_mm": [float(repeat[2].real), float(repeat[2].imag)],
        "validation_offset_difference_mm": float(abs(offset - repeat[2])),
        "clock_offset_sensitivity_mm": float(
            max(abs(offset - row[3][2]) for row in compatible)
        )
        if compatible
        else None,
        "full_bracket_offset_sensitivity_mm": float(
            max(abs(offset - row[3][2]) for row in candidates)
        ),
        "swept_clock_models": len(candidates),
        "fitting_clock_models": len(compatible),
        "fitted_marker_host_s": zero,
        "fitted_device_drift_ppm": drift * 1e6,
        "fitting_residual_mg": residual,
        "validation_residual_mg": residual_rms(sensor[check] - check_rows @ model),
        "centered_validation_residual_mg": residual_rms(
            sensor[check] - check_rows[:, :2] @ centered
        ),
    }


def score_xdf(
    xdf,
    setup,
    source_id,
    *,
    radius_mm,
    fit_window,
    check_window,
    clock_tolerance_s,
    max_offset_uncertainty_mm,
    max_residual_mg,
):
    values = np.asarray(
        (radius_mm, max_offset_uncertainty_mm, max_residual_mg), dtype=float
    )
    windows = np.asarray((fit_window, check_window), dtype=float)
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("Expected positive radius and qualification tolerances")
    if (
        not np.isfinite(windows).all()
        or not 0 <= windows[0, 0] < windows[0, 1] <= windows[1, 0] < windows[1, 1]
    ):
        raise ValueError(
            "Provide ordered, disjoint fit and check windows after the timing mark"
        )
    if setup.get("calibration_geometry") != "rotor_axis":
        raise ValueError("Use a three-mark rotor-axis setup for this measurement")
    calibration = setup["calibration"]
    plane = np.column_stack((calibration["center"], calibration["tangent"]))
    if plane.shape != (3, 2) or not np.allclose(
        plane.T @ plane, np.eye(2), atol=1e-4, rtol=0
    ):
        raise ValueError("Expected an orthonormal rotor plane from the Polar setup")
    marker = inspect_xdf(xdf, setup, tolerance_s=clock_tolerance_s)
    if not marker["qualified"]:
        raise ValueError("The recording needs one qualified independent timing mark")
    streams, _ = load_xdf(
        str(xdf),
        synchronize_clocks=False,
        dejitter_timestamps=False,
        select_streams=[
            {"type": RAW_ACC_TYPE, "source_id": setup["raw_osc_source_id"]},
            {"type": TRAVEL_TYPE, "source_id": source_id},
        ],
    )
    _, decoded, _ = recorded_raw_acc(streams, setup, clock_tolerance_s)
    gauge_time, gauge, _, gauge_clock_error = recorded_stream(
        streams, TRAVEL_TYPE, TRAVEL_LABELS, clock_tolerance_s, source_id
    )
    gauge_info = next(s["info"] for s in streams if s["info"]["type"] == [TRAVEL_TYPE])
    gauge_uncertainty = contact_uncertainty(gauge_info)
    bracket = (
        np.asarray(marker["marker_host_bracket_s"])
        + np.array([-1, 1]) * gauge_uncertainty
    )
    rate = int(setup["sample_rate_hz"])
    relative, xyz = native_samples(decoded, rate, marker["device_marker_ns"])
    fit, check = (sweep_mask(relative, window, rate) for window in windows)
    used = fit | check
    fit, check = fit[used], check[used]
    sensor = xyz[used] @ plane @ np.array([1.0, 1.0j])
    elapsed = relative[used]
    gauges = [
        gauge_motion(
            gauge_time,
            gauge[:, 2],
            bracket[0] + elapsed[window][0] * (1 - CLOCK_DRIFT),
            bracket[1] + elapsed[window][-1] * (1 + CLOCK_DRIFT),
            radius_mm,
        )
        for window in (fit, check)
    ]
    estimate = clock_fit(elapsed, sensor, fit, check, gauges, bracket, max_residual_mg)
    sensitivity = estimate["clock_offset_sensitivity_mm"]
    qualified = (
        sensitivity is not None
        and sensitivity <= max_offset_uncertainty_mm
        and estimate["validation_offset_difference_mm"] <= max_offset_uncertainty_mm
        and estimate["validation_residual_mg"] <= max_residual_mg
    )
    return {
        "qualified": qualified,
        "drum_radius_mm": radius_mm,
        "fit_window_relative_to_mark_s": list(fit_window),
        "check_window_relative_to_mark_s": list(check_window),
        "fit_samples": int(fit.sum()),
        "validation_samples": int(check.sum()),
        "marker_host_bracket_with_gauge_uncertainty_s": bracket.tolist(),
        "gauge_clock_fit_residual_s": gauge_clock_error,
        "max_offset_uncertainty_mm": max_offset_uncertainty_mm,
        "max_residual_mg": max_residual_mg,
        **estimate,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("xdf", type=Path)
    cli.add_argument("setup", type=Path)
    cli.add_argument("--travel-source-id", required=True)
    cli.add_argument("--radius-mm", type=float, required=True)
    cli.add_argument("--fit-window", type=float, nargs=2, required=True)
    cli.add_argument("--check-window", type=float, nargs=2, required=True)
    cli.add_argument("--clock-tolerance-s", type=float, required=True)
    cli.add_argument("--max-offset-uncertainty-mm", type=float, required=True)
    cli.add_argument("--max-residual-mg", type=float, required=True)
    args = cli.parse_args()
    parameters = vars(args)
    xdf, setup, source = (
        parameters.pop(name) for name in ("xdf", "setup", "travel_source_id")
    )
    report = score_xdf(xdf, json.loads(setup.read_bytes()), source, **parameters)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["qualified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
