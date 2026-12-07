# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5", "scipy==1.17.1",
#     "matplotlib==3.10.8", "scikit-learn==1.8.0",
# ]
# ///
"""Compare lower-site calibration axes learned from high and low Polar marks."""

import argparse
import json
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
from benchmark_lower_site_pilot_replay import MARKED_LEAD_READOUT, NOMINAL_LEAD_READOUT
from benchmark_lower_site_pilot_replay import report as pilot_report
from benchmark_lower_site_posture_budget import (
    TOLERANCE,
    fit_array_site_scale,
    waveform,
)
from benchmark_volitional_feedback import OUTCOMES, vernier_scores
from polar_packet_readout import SMOOTHING_S
from polar_repeat_setup import posture_weight, unit
from polar_signal_processing import HZ, ema
from polar_voluntary_tracker import fit_lower_site_scale
from reconstruct_pilot_feedback import PACKET_SAMPLES, ROOT
from threadpoolctl import threadpool_limits

REGULARIZATION = {"mark chord": None, "noise weighted": 0.25}
METHODS = ("nominal axis", *REGULARIZATION)


def stable_axis(center, low, high, ridge):
    """Keep the marked rise while reducing sensitivity to endpoint variation."""
    low, high = (
        rows / np.linalg.norm(rows, axis=1, keepdims=True) for rows in (low, high)
    )
    start, stop = (np.median(rows, axis=0) for rows in (low, high))
    chord = stop - start
    along = unit(chord - (chord @ center) * center)
    if ridge is None:
        return along
    basis = np.column_stack((along, np.cross(center, along)))
    residuals = np.concatenate(((low - start) @ basis, (high - stop) @ basis))
    return unit(basis @ posture_weight(residuals, ridge))


def fit_axis(rows, nominal_axis, low, high, *, method):
    if method == METHODS[0]:
        return fit_lower_site_scale(rows, nominal_axis, low, high)
    normalized = rows / np.linalg.norm(rows, axis=1, keepdims=True)
    center = unit(np.median(normalized, axis=0))
    axis = stable_axis(center, low, high, REGULARIZATION[method])
    return fit_lower_site_scale(rows, axis, low, high)


def array_results(folder):
    waves = {}
    for participant in (*DEVELOPMENT, *RESERVED, *SOURCE_EXCLUSIONS):
        time, held, belt, (stamps, packets) = load_recording(
            folder / f"sub{participant}.mat", terminal_only=True
        )[120]
        setup = (time >= WINDOW[0]) & (time < WINDOW[1])
        evaluation = (time >= WINDOW[1]) & (time < time[-1] - 1)
        reference, _ = fixed_scale(belt, setup)
        rows = ema(held[:, 0], SMOOTHING_S)[setup]
        models = [
            fit_array_site_scale(rows, fit_range=partial(fit_axis, method=m))
            for m in METHODS
        ]
        estimates = np.column_stack(
            [waveform(m, time, stamps, packets[:, 0]) for m in models]
        )
        waves[participant] = reference[evaluation] + 0.5, estimates[evaluation]
    sign = np.copysign(
        1,
        np.median(
            [np.corrcoef(waves[i][0], waves[i][1][:, 0])[0, 1] for i in DEVELOPMENT]
        ),
    )
    result = {}
    for label, participants in (
        ("development", DEVELOPMENT),
        ("reserved", RESERVED),
        ("source_exclusions_restored", (*RESERVED, *SOURCE_EXCLUSIONS)),
    ):
        records = [
            (waves[p][0], 0.5 + sign * (waves[p][1] - 0.5)) for p in participants
        ]
        metrics = np.stack(
            [vernier_scores(reference, wave) for reference, wave in records]
        )
        result[label] = {}
        for i, method in enumerate(METHODS):
            scores = metrics[:, i]
            depth = np.array(
                [
                    paired_depth_correlations(reference, wave[:, i])
                    for reference, wave in records
                ],
                dtype=float,
            )
            result[label][method] = {
                **dict(zip(OUTCOMES, np.median(scores, axis=0), strict=True)),
                "depth_r_rise_fall": np.nanmedian(depth, axis=0).tolist(),
                "wearers_with_r_at_least_0p90": int(
                    np.count_nonzero(scores[:, 0] >= 0.90)
                ),
            }
    return result


def generated_holds():
    axis = np.array([1.0, 0, 0])
    span = 0.04

    def gravity(level, noise, direction):
        vector = np.column_stack((span * (level - 0.5), 0 * level, 1 + 0 * level))
        observed = vector + noise[:, None] * direction
        return 1000 * observed / np.linalg.norm(observed, axis=1, keepdims=True)

    rng = np.random.default_rng(42)
    nuisance = unit(np.array([1.0, 3.0, 0.0]))
    mark_noise = rng.normal(0, 0.006, 300)
    low, high = [
        gravity(np.full(300, level), mark_noise, nuisance) for level in (0.0, 1.0)
    ]
    practice = np.sin(np.arange(300) / 10)
    normal = 0.5 + practice / np.ptp(np.quantile(practice, (0.05, 0.95)))
    rows = gravity(normal, rng.normal(0, 0.00025, 300), nuisance)
    models = [fit_axis(rows, axis, low, high, method=m) for m in METHODS]

    native = np.arange(27 * 200) / 200
    ticks = np.arange(27 * HZ) / HZ
    levels = (0.5, 0.5, 1.33, 1.33, 1.45, 1.45, -0.33, -0.33, -0.45, -0.45)
    edges = [0, 1, 2, 7, 8, 13, 14, 19, 20, 27]
    desired = np.interp(native, edges, levels)
    drift = np.interp(native, [0, 1, 2, 13, 14, 27], [0, 0, 0.01, 0.01, -0.01, -0.01])

    result = {}
    for label, direction in (
        ("same direction as setup", nuisance),
        ("different direction from setup", unit(np.array([1.0, -3.0, 0.0]))),
        ("breathing direction", axis),
    ):
        time, _, (stamps, packets) = polar_rate_grid(
            gravity(desired, drift, direction),
            200,
            ticks,
            packet_samples=PACKET_SAMPLES,
            quantized=True,
            native_hz=200,
            average_ms=120,
        )
        windows = [(time >= t) & (time < t + 4) for t in (2, 8, 14, 20)]
        reference = np.interp(time, edges, levels)
        result[label] = {}
        for method, model in zip(METHODS, models, strict=True):
            wave = waveform(model, time, stamps, packets)
            settled = [float(np.median(wave[window])) for window in windows]
            error = [
                float(np.mean(abs(wave[window] - reference[window])))
                for window in windows
            ]
            width = [
                float(np.ptp(np.quantile(wave[window], (0.05, 0.95))))
                for window in windows
            ]
            result[label][method] = {
                "joint_passes": sum(
                    max(e, w) <= TOLERANCE for e, w in zip(error, width, strict=True)
                ),
                "worst_mae": max(error),
                "high_low_adjustment_gain": [
                    (settled[1] - settled[0]) / 0.12,
                    (settled[2] - settled[3]) / 0.12,
                ],
            }
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path, help="Munck v2 data folder")
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        result = {
            "lower_chest_array": array_results(args.directory),
            "original_pilots": {
                method: pilot_report(
                    args.data, args.replay, fit_range=partial(fit_axis, method=method)
                )["held_out_readouts"][
                    NOMINAL_LEAD_READOUT
                    if method == METHODS[0]
                    else MARKED_LEAD_READOUT
                ]
                for method in METHODS
            },
            "generated_holds": generated_holds(),
        }
    print(json.dumps(result, indent=2, allow_nan=False))
