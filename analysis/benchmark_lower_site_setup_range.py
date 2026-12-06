# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5", "scipy==1.17.0", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare frozen Polar-only height scales on identical 30-second setup inputs."""

import argparse
import json
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
from benchmark_chest_array import (
    DEVELOPMENT,
    RESERVED,
    SOURCE_EXCLUSIONS,
    WINDOW,
    fixed_scale,
    load_recording,
    paired_depth_correlations,
    polar_rate_grid,
)
from benchmark_lower_site_pilot_replay import MARKED_LEAD_READOUT
from benchmark_lower_site_pilot_replay import report as pilot_report
from benchmark_lower_site_posture_budget import (
    TOLERANCE,
    fit_array_site_scale,
    waveform,
)
from benchmark_volitional_feedback import OUTCOMES, vernier_scores
from polar_signal_processing import HZ, ema
from polar_voluntary_tracker import ANGLE_SEPARATION, fit_lower_site_scale
from reconstruct_pilot_feedback import PACKET_SAMPLES, ROOT
from threadpoolctl import threadpool_limits

FITS = ("pooled time median", "pooled endpoint midpoint", "three repeated ranges")


class InsufficientRepeatRange(ValueError):
    """The setup has fewer than two measurable 10-second ranges."""


def fit_setup(rows, nominal_axis, low, high, recipe):
    baseline = fit_lower_site_scale(rows, nominal_axis, low, high)
    if recipe == FITS[0]:
        return baseline
    center, tangent = np.asarray(baseline.center), np.asarray(baseline.tangent)
    angles = np.arctan2(rows @ tangent, rows @ center)
    if recipe == FITS[1]:
        lower, upper = np.quantile(angles, (0.05, 0.95))
        midpoint, span = (lower + upper) / 2, upper - lower
    elif recipe == FITS[2]:
        edges = np.quantile(np.split(angles, 3), (0.05, 0.95), axis=1)
        widths = np.diff(edges, axis=0)[0]
        if np.count_nonzero(widths >= 2 * ANGLE_SEPARATION) < 2:
            raise InsufficientRepeatRange(
                "A repeated setup needs a clear range in at least two blocks"
            )
        midpoint, span = np.median(edges.mean(axis=0)), np.median(widths)
    else:
        raise ValueError(f"Unknown range recipe {recipe}")
    a, b = np.cos(midpoint), np.sin(midpoint)
    return replace(
        baseline,
        center=tuple(a * center + b * tangent),
        tangent=tuple(a * tangent - b * center),
        low_angle=float(-span / 2),
        high_angle=float(span / 2),
    )


def array_results(folder):
    records = {recipe: {} for recipe in FITS}
    for participant in (*DEVELOPMENT, *RESERVED, *SOURCE_EXCLUSIONS):
        time, held, reference, (stamps, packets) = load_recording(
            folder / f"sub{participant}.mat", terminal_only=True
        )[120]
        setup = (time >= WINDOW[0]) & (time < WINDOW[1])
        evaluation = (time >= WINDOW[1]) & (time < time[-1] - 1)
        scaled_reference, _ = fixed_scale(reference, setup)
        before = ema(held[:, 0], 0.12)[setup]
        for recipe in FITS:
            try:
                model = fit_array_site_scale(
                    before, fit_range=partial(fit_setup, recipe=recipe)
                )
            except InsufficientRepeatRange:
                continue
            estimate = waveform(model, time, stamps, packets[:, 0])[evaluation]
            records[recipe][participant] = scaled_reference[evaluation] + 0.5, estimate
    baseline = records[FITS[0]]
    sign = np.copysign(
        1, np.median([np.corrcoef(*baseline[p])[0, 1] for p in DEVELOPMENT])
    )
    result = {}
    for label, participants in (
        ("development", DEVELOPMENT),
        ("reserved", RESERVED),
        ("with_quality_exclusions_restored", (*RESERVED, *SOURCE_EXCLUSIONS)),
    ):
        result[label] = {}
        for recipe, recorded in records.items():
            scored = []
            depth = []
            for p in participants:
                if p in recorded:
                    reference, estimate = recorded[p]
                    estimate = 0.5 + sign * (estimate - 0.5)
                    scored.append(vernier_scores(reference, estimate[:, None])[0])
                    depth.append(paired_depth_correlations(reference, estimate))
            metrics = np.asarray(scored).reshape(-1, len(OUTCOMES))
            depth = np.asarray(depth, dtype=float).reshape(-1, 2)
            result[label][recipe] = {
                "usable_wearers": len(scored),
                "wearers": len(participants),
                "r_at_least_0p90": int(sum(metrics[:, 0] >= 0.90)),
                **(
                    dict(zip(OUTCOMES, np.median(metrics, axis=0), strict=True))
                    if len(scored)
                    else {}
                ),
                "depth_r_rise_fall": [
                    float(np.median(column[np.isfinite(column)]))
                    if np.isfinite(column).any()
                    else None
                    for column in depth.T
                ],
            }
    return {"fixed_development_polarity": sign, "results": result}


def gravity(angle):
    a = np.asarray(angle, dtype=float)
    return 1000 * np.stack((np.sin(a), np.zeros_like(a), np.cos(a)), axis=-1)


def challenge():
    axis = np.array([1.0, 0, 0])
    half_span = 0.02
    low, high = (gravity(np.full(20, value)) for value in (-half_span, half_span))
    setup_time = np.arange(30 * HZ) / HZ
    normal = np.sin(2 * np.pi * setup_time / 5)
    uneven = np.where(setup_time % 5 < 3.5, -1.0, 1.0)
    native = np.arange(27 * 200) / 200
    desired = np.interp(
        native,
        [0, 1, 2, 7, 8, 13, 14, 19, 20],
        [0.5, 0.5, 1.35, 1.35, 1.47, 1.47, -0.35, -0.35, -0.47],
    )
    time, _, (stamps, packets) = polar_rate_grid(
        gravity((desired - 0.5) * 2 * half_span),
        200,
        np.arange(270) / HZ,
        packet_samples=PACKET_SAMPLES,
        quantized=True,
        native_hz=200,
    )
    intervals = [(3, 1.35), (9, 1.47), (15, -0.35), (21, -0.47)]
    result = {}
    for name, setup in (
        ("clean", normal),
        ("unequal time at low and high", uneven),
        ("one unusually deep final block", normal * np.where(setup_time < 20, 1, 3)),
        ("offset started in middle block", normal + np.where(setup_time < 10, 0, 0.6)),
    ):
        result[name] = {}
        for recipe in FITS:
            model = fit_setup(gravity(setup * half_span), axis, low, high, recipe)
            output = waveform(model, time, stamps, packets)
            hold_errors, hold_widths, medians = [], [], []
            for start, expected in intervals:
                hold = output[(time >= start) & (time < start + 4)]
                hold_errors.append(float(np.mean(abs(hold - expected))))
                hold_widths.append(float(np.ptp(np.quantile(hold, (0.05, 0.95)))))
                medians.append(float(np.median(hold)))
            result[name][recipe] = {
                "worst_mae": max(hold_errors),
                "holds_with_correct_and_steady_height": sum(
                    max(error, width) <= TOLERANCE
                    for error, width in zip(hold_errors, hold_widths, strict=True)
                ),
                "small_adjustment_gain_high_low": [
                    (medians[1] - medians[0]) / 0.12,
                    (medians[2] - medians[3]) / 0.12,
                ],
            }
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "directory", type=Path, help="directory with the original Munck v2 MAT files"
    )
    cli.add_argument(
        "--pilots",
        action="store_true",
        help="also replay the original native H10 packets",
    )
    args = cli.parse_args()
    with threadpool_limits(1):
        result = {
            "chest_array": array_results(args.directory),
            "simulated_holds": challenge(),
        }
        if args.pilots:
            result["pilot"] = {}
            for recipe in FITS:
                replay = pilot_report(
                    ROOT / "data/xdf-csv",
                    ROOT / "docs/replay",
                    fit_range=partial(fit_setup, recipe=recipe),
                )
                result["pilot"][recipe] = replay["held_out_readouts"][
                    MARKED_LEAD_READOUT
                ]
    print(json.dumps(result, indent=2, allow_nan=False))
