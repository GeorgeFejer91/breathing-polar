# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "matplotlib==3.10.8", "numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5",
#     "scikit-learn==1.8.0", "scipy==1.17.1", "threadpoolctl==3.6.0",
# ]
# ///
"""Partition Polar–Vernier error by time scale and bound corrections within it."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import read_pilots
from benchmark_breath_error_components import readout
from benchmark_quiet_levels import PRIMARY, TICKS
from polar_repeat_setup import HZ
from reconstruct_pilot_feedback import ROOT
from score_wearer_control import waveform
from threadpoolctl import threadpool_limits

WIDTHS = (1, 2, 10, 20, TICKS)
PHASES = (0, 10, 20, 30)
SCALES = ("0.1-0.2 s", "0.2-1 s", "1-2 s", "2-4 s", "4 s block means")


def block_average(values, width):
    """Orthogonally project onto constants within disjoint blocks of width ticks."""
    return np.repeat(values.reshape(-1, width).mean(axis=1), width)


def block_selection(time, reference, polar, offset):
    count = max(0, (len(time) - offset) // TICKS)
    blocks = offset + np.arange(count * TICKS).reshape(-1, TICKS)
    valid = np.isfinite(reference[blocks]).all(axis=1) & np.isfinite(polar[blocks]).all(
        axis=1
    )
    valid &= np.isclose(np.diff(time[blocks], axis=1), 1 / HZ, rtol=0, atol=1e-6).all(
        axis=1
    )
    return blocks[valid].ravel()


def error_power(error):
    """A squared-error decomposition using nested averaging on the same ticks."""
    coarse = [block_average(error, width) for width in WIDTHS]
    bands = [np.mean((fine - slow) ** 2) for fine, slow in pairwise(coarse)]
    return np.r_[bands, np.mean(coarse[-1] ** 2)]


def correlation_bound(polar, reference, width, *, preserve_means):
    """Upper bound signed r while leaving the chosen component of Polar unchanged."""
    # After global centering and positive normalization, the fixed component
    # lies on one nonnegative ray. The other component spans its orthogonal
    # complement. The length of the projection of Vernier onto that cone,
    # divided by Vernier's length, bounds the maximum positive correlation.
    x, y = polar - polar[0], reference - reference[0]
    x, y = x - x.mean(), y - y.mean()
    var_y = y @ y
    if not var_y:
        return None
    x_slow, y_slow = block_average(x, width), block_average(y, width)
    if preserve_means:
        fixed_x, fixed_y, free_y = x_slow, y_slow, y - y_slow
    else:
        fixed_x, fixed_y, free_y = x - x_slow, y - y_slow, y_slow
    fixed_energy = fixed_x @ fixed_x
    aligned_energy = (
        max(0.0, fixed_x @ fixed_y) ** 2 / fixed_energy if fixed_energy else 0.0
    )
    return float(np.sqrt(np.clip((aligned_energy + free_y @ free_y) / var_y, 0, 1)))


def height_error_floor(error, width):
    """Minimum MAE when the observed error's mean per block cannot change."""
    return float(np.mean(abs(block_average(error, width))))


def by_time_scale(reference, polar):
    r = waveform(reference, polar)["signed_r"]
    if r is None:
        raise ValueError("A paced scoring segment needs varying paired signals")
    bounds = np.array(
        [
            [
                correlation_bound(polar, reference, width, preserve_means=keep)
                for keep in (True, False)
            ]
            for width in WIDTHS[1:]
        ]
    )
    error = polar - reference
    fixed_scale_offset_r = np.array(
        [
            waveform(reference, polar - block_average(error, width))["signed_r"]
            for width in WIDTHS[1:]
        ]
    )
    return r, error_power(error), bounds, fixed_scale_offset_r


def score_paced(groups, phase):
    per_wearer, ticks, powers, all_bounds, offset_results = [], [], [], [], []
    for trials in groups:
        rows = []
        count = 0
        for time, reference, polar in trials:
            take = block_selection(time, reference, polar, phase)
            if not len(take):
                raise ValueError(
                    "A reserved paced trial has no complete four-second block"
                )
            rows.append(by_time_scale(reference[take], polar[take]))
            count += len(take)
        r, power, bounds, offset_r = zip(*rows, strict=True)
        per_wearer.append(np.mean(r))
        powers.append(np.mean(power, axis=0))
        all_bounds.append(np.mean(bounds, axis=0))
        offset_results.append(np.mean(offset_r, axis=0))
        ticks.append(count)
    power = np.mean(powers, axis=0)
    return {
        "trial_count": sum(map(len, groups)),
        "original_paired_ticks": sum(len(y) for trials in groups for _, y, _ in trials),
        "retained_ticks": sum(ticks),
        "recorded_mean_r": float(np.mean(per_wearer)),
        "squared_error_fraction": dict(zip(SCALES, power / power.sum(), strict=True)),
        "bounds": {
            f"{width / HZ:g} s": {
                "fast_only_mean_r_upper": float(fast),
                "block_offset_only_mean_r_upper": float(slow),
                "match_mean_with_fixed_scale_r": float(offset_r),
            }
            for width, (fast, slow), offset_r in zip(
                WIDTHS[1:],
                np.mean(all_bounds, axis=0),
                np.mean(offset_results, axis=0),
                strict=True,
            )
        },
    }


def score_quiet(rests):
    errors = [
        wave[:, 1] - reference
        for block in rests
        for wave, reference in zip(
            block["quiet_samples"], block["quiet_reference"], strict=True
        )
    ]
    power = np.mean([error_power(error) for error in errors], axis=0)
    floors = np.array(
        [[height_error_floor(error, w) for w in WIDTHS] for error in errors]
    )
    return {
        "windows": len(errors),
        "squared_error_fraction": dict(zip(SCALES, power / power.sum(), strict=True)),
        "fixed_mean_height_error": {
            f"{width / HZ:g} s": {
                "median_mae_floor": float(np.median(floors[:, i])),
                "within_height_tolerance": int((floors[:, i] <= PRIMARY).sum()),
            }
            for i, width in enumerate(WIDTHS)
        },
    }


def simulation():
    """A steady reference with independently imposed constant, slow, and fast errors."""
    bias = np.full(TICKS, 0.20)
    drift = np.repeat([0.10, -0.10], TICKS // 2)
    ripple = np.tile([0.04, -0.04], TICKS // 2)
    error = bias + drift + ripple
    return {
        "components": dict(zip(SCALES, error_power(error), strict=True)),
        "observed_mae": height_error_floor(error, 1),
        "mae_floor_at_fixed_one_second_means": height_error_floor(error, HZ),
        "mae_floor_at_fixed_four_second_mean": height_error_floor(error, TICKS),
    }


def report(data, replay):
    paced = [[], []]

    def observe(trial, _ticks, reference, bank):
        if trial.repeat >= 5:
            time = trial.elapsed_ms[trial.score_span] / 1000
            paced[trial.pilot - 1].append((time, reference, bank[:, 1]))

    pilots = read_pilots(
        data, replay, readout, chronological=True, observe_trial=observe
    )
    rests = [block for _, blocks in pilots for block in blocks if block["name"] != "9"]
    return {
        "paced": {
            f"{phase / HZ:g} s offset": score_paced(paced, phase) for phase in PHASES
        },
        "quiet": score_quiet(rests),
        "synthetic_steady_level": simulation(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
