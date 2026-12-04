# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8", "pandas==3.0.1"]
# ///
"""Compare fixed and movement-dependent smoothing of the Polar breathing level."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_polar_only import packet_grid, spans, unit
from benchmark_volitional_asymmetric import FIXED_CENTER_RECIPES
from benchmark_volitional_feedback import ROOT, level, pilot_screen
from benchmark_volitional_gravity import calibrate, corrected_inputs
from benchmark_volitional_posture import (
    DELAYS,
    SCALE_PADDING,
    corrections,
    lag_deltas,
    posture_bank,
    posture_weight,
    setup_tangent,
)
from polar_signal_processing import HZ, ema
from threadpoolctl import threadpool_limits

FIXED_TIMES = (0.08, 0.12, 0.25, 0.35, 0.50, 0.65, 0.85, 1.10)
FILTERS = (
    *(("fixed", seconds, 0.0) for seconds in FIXED_TIMES),
    *(("median", seconds, 0.0) for seconds in (0.12, 0.35, 0.65)),
    *product(("speed", "coherent speed"), (0.65, 1.1), (1.5, 4.0, 12.0)),
)
GAINS = (0.8, 1.1, 1.4)
PENALTIES = (None, 0.03, 0.15)
PUBLISHED = ("published gravity", 0.65, 0.03, 0.8, "fixed")
FAST_CORRECTED = ("fixed", 0.12, 0.0, 0.03, 0.8, "fixed")


def smooth_levels(values, method, seconds, sensitivity, *, driver=None):
    """Keep the original scale and move only toward a measured level."""
    if method == "fixed":
        return ema(values, seconds)
    if method == "median":
        history = np.maximum(0, np.arange(len(values))[:, None] - np.arange(3))
        return ema(np.median(values[history], axis=1), seconds)
    driver = values if driver is None else driver
    slope = HZ * np.diff(driver, prepend=driver[0])
    speed = ema(np.abs(slope), 0.25) if method == "speed" else np.abs(ema(slope, 0.25))
    tau = np.maximum(0.06, seconds / (1 + sensitivity * speed))
    alpha = -np.expm1(-1 / (HZ * tau))
    out = values.copy()
    for i in range(1, len(values)):
        out[i] = out[i - 1] + alpha[i] * (values[i] - out[i - 1])
    return out


def fixed_geometry(grid, fresh, segments, setup_xyz, windows, time):
    """Freeze the plane, scale and causal posture weights for every smoother."""
    reference = np.full_like(grid, np.nan)
    for part in segments:
        reference[part] = unit(ema(grid[part], 0.65))
    setup = unit(ema(setup_xyz, 0.65))
    elapsed = time - windows[0][-2]
    cued = (elapsed >= 0) & (elapsed < 20) & fresh
    phase = np.sin(2 * np.pi * 0.1 * elapsed[cued])
    tangent = setup_tangent(setup, reference[cued], phase)
    anchors = setup @ tangent
    center = np.median(anchors, axis=0)
    lower, upper = np.quantile(anchors[:, 0], (0.05, 0.95))
    scale = max(0.002, SCALE_PADDING * (upper - lower))
    reference = (reference @ tangent - center) / scale
    weights = np.zeros(len(time))
    target_windows = np.zeros(len(time), dtype=bool)
    posture = []
    for number, _, _, start, stop in windows:
        resting = (time < start) & (time >= start - 5) & fresh
        if resting.sum() >= HZ:
            posture.append(np.median(reference[resting], axis=0))
        if number != 1:
            trial = (time >= start) & (time < stop)
            weights[trial] = posture_weight(np.asarray(posture), 0.03)[1]
            target_windows |= trial
    return (
        (tangent, center, lower, upper, scale),
        (cued, phase),
        (weights, target_windows & fresh),
    )


def smoothing_candidates(
    packet, xyz, setup, windows, time, *, filters, penalties, gains
):
    grid, fresh, _ = packet_grid(packet, xyz, time)
    segments = tuple(spans(fresh))
    geometry, setup_cue, scoring = fixed_geometry(
        grid, fresh, segments, setup[30], windows, time
    )
    tangent, center, lower, upper, scale = geometry
    cued, phase = setup_cue
    weights, usable = scoring
    driver = (unit(grid) @ tangent[:, 0] - center[0]) / scale
    result = {}
    for method, seconds, sensitivity in filters:
        smoothed = np.full((len(time), 2), np.nan)
        features = np.full((len(time), 2 * len(DELAYS)), np.nan)
        for part in segments:
            vectors = smooth_levels(
                grid[part], method, seconds, sensitivity, driver=driver[part]
            )
            smoothed[part] = unit(vectors) @ tangent
            features[part] = lag_deltas(smoothed[part]) / scale
        setup_level = level(smoothed[cued, 0], lower, upper)
        point = (smoothed - center) / scale
        projection = point[:, 0] + point[:, 1] * weights
        for penalty in penalties:
            adjusted = projection
            if penalty is not None:
                coef = corrections(
                    features[cued], 0.5 + 0.25 * phase, setup_level, penalty
                )
                adjusted = projection + features @ coef
            for gain in gains:
                result[method, seconds, sensitivity, penalty, gain, "fixed"] = np.where(
                    usable, 0.5 + gain * adjusted, np.nan
                )
    return result


def bank(packet, xyz, setup, windows, time, _folder, acceleration):
    _, raw_mg, _ = acceleration
    radius, _, axes = calibrate(packet, xyz, raw_mg, windows[0][-2])
    xyz, setup = corrected_inputs(xyz, setup, axes["between packets"], radius, 1.0)
    incumbent = posture_bank(packet, xyz, setup, windows, time, fixed_only=True)
    return {
        PUBLISHED: incumbent[FIXED_CENTER_RECIPES[1]],
        **smoothing_candidates(
            packet,
            xyz,
            setup,
            windows,
            time,
            filters=FILTERS,
            penalties=PENALTIES,
            gains=GAINS,
        ),
    }


def plateau_challenge():
    time = np.arange(570) / HZ
    ramps = (
        (2, 3.2, 1.45),
        (8, 10.1, -0.5),
        (15, 15.7, 0.50),
        (20, 23.2, 1.65),
        (34, 34.8, -0.65),
        (42, 44.6, 0.7),
        (51, 52.3, 0.3),
    )
    points = [(0.0, 0.3)]
    for start, stop, target in ramps:
        points.extend(((start, points[-1][1]), (stop, target)))
    reference = np.interp(time, *np.asarray(points).T)
    rng = np.random.default_rng(42)
    packet = np.arange(0, time[-1], 0.36)
    held = np.maximum(0, np.searchsorted(packet, time, side="right") - 1)
    exact = np.interp(packet, time, reference)
    with_noise = exact + 0.07 * rng.standard_normal(len(packet))
    with_noise[::21] += 0.3 * rng.choice((-1, 1), len(packet[::21]))
    plateau = np.zeros(len(time), dtype=bool)
    for (_, stop, _), end in zip(
        ramps, [row[0] for row in ramps[1:]] + [time[-1]], strict=True
    ):
        plateau |= (time >= stop + 1.0) & (time < end)
    result = {}
    for setting in FILTERS:
        clean = smooth_levels(exact[held], *setting)
        noisy = smooth_levels(with_noise[held], *setting)
        error = noisy - reference
        result[str(setting)] = {
            "clean_rmse": float(np.sqrt(np.mean((clean - reference) ** 2))),
            "noisy_rmse": float(np.sqrt(np.mean(error**2))),
            "noisy_hold_rmse": float(np.sqrt(np.mean(error[plateau] ** 2))),
            "noisy_hold_peak_error": float(np.max(np.abs(error[plateau]))),
        }
    return result


def recorded_plateaus(directory):
    from audit_foster_holds import COHORT, evaluate, load_recording

    def readouts(values):
        return {str(setting): smooth_levels(values, *setting) for setting in FILTERS}

    samples = [load_recording(directory / f"sub{i:03}.csv") for i in COHORT]
    audit = evaluate(samples, readouts)
    rows = audit["recipients"]
    result = {}
    for setting in FILTERS:
        key = str(setting)
        fits = [row["comparison"][key] for row in rows]
        holds = [fit["plateaus"] for fit in fits if fit["plateaus"]]
        result[key] = {
            "recordings": len(fits),
            "hold_pairs": len(holds),
            "median_quiet_r": float(np.median([fit["quiet_signed_r"] for fit in fits])),
            "median_gain": float(
                np.median([hold["high_to_low_gain"] for hold in holds])
            ),
            "median_absolute_high_error": float(
                np.median([abs(hold["high_level_error"]) for hold in holds])
            ),
            "median_absolute_low_error": float(
                np.median([abs(hold["low_level_error"]) for hold in holds])
            ),
            "median_absolute_drift": float(
                np.median(
                    [
                        abs(hold[field])
                        for hold in holds
                        for field in ("high_drift", "low_drift")
                    ]
                )
            ),
        }
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    cli.add_argument(
        "--foster", type=Path, help="directory with the original FOSTER CSVs"
    )
    args = cli.parse_args()
    comparisons = {"Published directional correction": PUBLISHED}
    for setting, penalty, gain in product(FILTERS, PENALTIES, GAINS):
        recipe = (*setting, penalty, gain)
        comparisons[str(recipe)] = (*recipe, "fixed")
    families = {
        "Fixed smoothing": lambda recipe: recipe[0] == "fixed",
        "Adaptive smoothing": lambda recipe: recipe[0] in ("speed", "coherent speed"),
        "Smoothing without timing correction": lambda recipe: recipe[3] is None,
    }
    with threadpool_limits(1):
        pilots = pilot_screen(
            args.data, args.replay, bank, comparisons, with_raw=True, families=families
        )
    report = {"pilots": pilots, "engineering": plateau_challenge()}
    if args.foster is not None:
        report["foster"] = recorded_plateaus(args.foster)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
