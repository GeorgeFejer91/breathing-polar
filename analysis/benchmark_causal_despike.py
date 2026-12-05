# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8", "pandas==3.0.1", "pyxdf==1.17.5"]
# ///
"""Compare brief spike rejection and robust local trends for Polar feedback."""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import BASE, read_pilots, summarize, trailing_median
from benchmark_packet_coupling import levels, pace_in_pilot_rests
from benchmark_polar_only import spans
from benchmark_rotor_axis_setup import (
    ADJUSTED_HOLDS_S,
    FULL_HOLDS_S,
    PROFILE_S,
    positions,
)
from numpy.lib.stride_tricks import sliding_window_view
from polar_repeat_setup import HZ
from polar_vibration import REPLAY_RECIPE
from reconstruct_pilot_feedback import ROOT
from threadpoolctl import threadpool_limits


def switch_isolated(values, *, replace_spikes=True):
    """Emit the previous tick, replacing a large excursion if the flanks agree."""
    result = values.copy()
    for part in spans(np.isfinite(values)):
        samples = values[part]
        filtered = result[part]
        filtered[1:] = samples[:-1]
        if not replace_spikes:
            continue
        first, middle, last = samples[:-2], samples[1:-1], samples[2:]
        departure = np.maximum(
            middle - np.maximum(first, last), np.minimum(first, last) - middle
        )
        replace = (departure >= 0.10) & (abs(last - first) <= 0.05)
        filtered[2:] = np.where(replace, (first + last) / 2, middle)
    return result


def robust_endpoint(values, points):
    """Evaluate a median-slope line at the newest tick, within observed motion."""
    result = values.copy()
    left, right = np.triu_indices(points, k=1)
    age = np.arange(points - 1, -1, -1)
    for part in spans(np.isfinite(values)):
        samples = values[part]
        if len(samples) < points:
            continue
        history = sliding_window_view(samples, points)
        slope = np.median(
            (history[:, right] - history[:, left]) / (right - left), axis=1
        )
        endpoint = np.median(history + slope[:, None] * age, axis=1)
        filtered = result[part]
        filtered[points - 1 :] = np.clip(
            endpoint, history.min(axis=1), history.max(axis=1)
        )
    return result


SOURCES = BASE, "vibration-corrected tilt"
FILTERS = {
    "original": np.copy,
    "trailing median 5": partial(trailing_median, points=5),
    "one tick delay": partial(switch_isolated, replace_spikes=False),
    "isolated spike switch": switch_isolated,
    **{f"robust line {n}": partial(robust_endpoint, points=n) for n in (5, 7, 9)},
}
NAMES = tuple(
    source if method == "original" else f"{source} with {method}"
    for source in SOURCES
    for method in FILTERS
)


def simulated_holds():
    time = np.arange(PROFILE_S[-1] * HZ) / HZ
    clean = 0.5 + positions(time) / 8
    disturbed = {}
    for length in (1, 3, 6):
        wave = disturbed[length] = clean.copy()
        for start, sign in ((83, 1), (124, -1), (201, -1), (255, 1)):
            wave[start : start + length] += sign * 0.25
    late = [
        (time >= end - 1) & (time < end)
        for _, end in (*FULL_HOLDS_S, *ADJUSTED_HOLDS_S)
    ]
    steady = np.logical_or.reduce(
        [
            (time >= start + 1) & (time < end)
            for start, end in (*FULL_HOLDS_S, *ADJUSTED_HOLDS_S)
        ]
    )
    results = {}
    for name, operation in FILTERS.items():
        exact = operation(clean)
        filtered = {length: operation(wave) for length, wave in disturbed.items()}
        levels = np.array([np.median(exact[mask]) for mask in late])
        step = (levels[2:] - levels[:2]) * [-1, 1]
        results[name] = {
            "clean_waveform_r": float(np.corrcoef(exact, clean)[0, 1]),
            "max_settled_error_by_disturbance_ticks": {
                str(length): float(np.max(abs(wave[steady] - clean[steady])))
                for length, wave in filtered.items()
            },
            "hold_tail_median_error": float(np.max(abs(levels - [3, -2, 2.94, -1.94]))),
            "high_and_low_adjustment_gain": (step / 0.06).tolist(),
        }
    return results


def report(data, replay):
    def build(streams, timeline, parent, _tracker, settings):
        originals = levels(
            timeline,
            streams,
            parent,
            settings,
            tilt_training=True,
            recipe=REPLAY_RECIPE,
        )
        return np.column_stack(
            [
                operation(column)
                for column in originals.T
                for operation in FILTERS.values()
            ]
        )

    pilots = read_pilots(data, replay, build, chronological=True)
    result = {
        "reserved_trials": sum(
            repeat >= 5 for paced, _ in pilots for repeat, _ in paced
        ),
        "nominal_output_hz": HZ,
        "simulation": simulated_holds(),
    }
    for stage, early in (("development", True), ("reserved", False)):
        scores, rests = summarize(pilots, development=early, names=NAMES)
        for column, name in enumerate(NAMES):
            scores[name]["uncued_pace"] = pace_in_pilot_rests(rests, column)
        for source in SOURCES:
            delay = NAMES.index(f"{source} with one tick delay")
            name = f"{source} with isolated spike switch"
            spike_filter = NAMES.index(name)
            pairs = np.concatenate(
                [rest["wave"][:, [delay, spike_filter]] for rest in rests]
            )
            finite = np.isfinite(pairs).all(axis=1)
            scores[name]["uncued_replaced_ticks"] = int(
                np.sum(pairs[finite, 0] != pairs[finite, 1])
            )
            scores[name]["uncued_ticks"] = int(finite.sum())
        result[stage] = scores
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
