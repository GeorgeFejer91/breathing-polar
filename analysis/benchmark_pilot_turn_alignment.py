# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Diagnose timing error by aligning complete, independently detected pilot breaths."""

import argparse
import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_polar_correlation import ROOT, load_trials
from benchmark_reserved_level_agreement import MIN_EXCURSION, readouts, trial_levels
from respiratory_turns import ordered_pairs
from score_wearer_control import (
    PACE_TURN_TOLERANCE_S,
    REFERENCE_GAP_S,
    cycle_intervals,
    waveform,
)
from threadpoolctl import threadpool_limits

TOLERANCES = (0.5, PACE_TURN_TOLERANCE_S, 2.0)


def align_turns(time, polar, reference_cycles, polar_cycles, tolerance):
    reference_troughs = np.unique(reference_cycles[:, (0, 2)])
    polar_troughs = np.unique(polar_cycles[:, (0, 2)])
    troughs = ordered_pairs(reference_troughs, polar_troughs, time, tolerance)
    peaks = ordered_pairs(reference_cycles[:, 1], polar_cycles[:, 1], time, tolerance)
    complete = set(map(tuple, polar_cycles))
    accepted_reference, accepted_polar = [], []
    retimed = np.full(len(time), np.nan)
    for left, peak, right in reference_cycles:
        match = troughs.get(left), peaks.get(peak), troughs.get(right)
        take = slice(left, right + 1)
        if match in complete and np.isfinite(polar[take]).all():
            start, _, stop = match
            source = slice(start, stop + 1)
            source_times = np.interp(
                time[take], time[[left, peak, right]], time[list(match)]
            )
            retimed[take] = np.interp(source_times, time[source], polar[source])
            accepted_reference.append((left, peak, right))
            accepted_polar.append(match)
    return (
        retimed,
        np.asarray(accepted_reference, dtype=int).reshape(-1, 3),
        np.asarray(accepted_polar, dtype=int).reshape(-1, 3),
    )


@dataclass
class TrialComparison:
    reference: np.ndarray
    original: np.ndarray
    retimed: np.ndarray
    turn_errors_s: np.ndarray
    matched_amplitude_bias: np.ndarray
    depth_gain: np.ndarray
    output_cycles: int


def compare_trial(time, reference, polar, reference_cycles, polar_cycles, tolerance):
    retimed, reference_turns, polar_turns = align_turns(
        time, polar, reference_cycles, polar_cycles, tolerance
    )
    keep = np.isfinite(retimed)
    ref_turn_heights, polar_turn_heights = (
        reference[reference_turns],
        polar[polar_turns],
    )
    return TrialComparison(
        reference[keep],
        polar[keep],
        retimed[keep],
        time[polar_turns] - time[reference_turns],
        polar_turn_heights - ref_turn_heights,
        np.diff(polar_turn_heights, axis=1) / np.diff(ref_turn_heights, axis=1),
        len(polar_cycles),
    )


def summarize(trials):
    def joined(field):
        return np.concatenate([getattr(trial, field) for trial in trials])

    reference = joined("reference")
    turn_errors = joined("turn_errors_s")
    amplitude = joined("matched_amplitude_bias")
    depth_gain = joined("depth_gain")
    return {
        "detected_polar_cycles": sum(trial.output_cycles for trial in trials),
        "matched_cycles": len(turn_errors),
        "trials_with_matches": sum(bool(len(trial.turn_errors_s)) for trial in trials),
        "paired_ticks": len(reference),
        "original": waveform(reference, joined("original")),
        "retimed": waveform(reference, joined("retimed")),
        "median_peak_lag_s": float(np.median(turn_errors[:, 1]))
        if len(turn_errors)
        else None,
        "median_absolute_peak_lag_s": float(np.median(np.abs(turn_errors[:, 1])))
        if len(turn_errors)
        else None,
        "median_rise_fall_duration_error_s": np.median(
            np.diff(turn_errors, axis=1), axis=0
        ).tolist()
        if len(turn_errors)
        else None,
        "aligned_peak_bias": float(amplitude[:, 1].mean()) if len(amplitude) else None,
        "aligned_mean_trough_bias": float(amplitude[:, (0, 2)].mean())
        if len(amplitude)
        else None,
        "aligned_rise_fall_gain": np.median(depth_gain, axis=0).tolist()
        if len(depth_gain)
        else None,
    }


def eligible_cycles(time, values):
    cycles = cycle_intervals(time, values, MIN_EXCURSION, REFERENCE_GAP_S)
    left, peak, right = cycles.T
    larger_than_floor = (
        values[peak] - np.maximum(values[left], values[right]) >= MIN_EXCURSION
    )
    return cycles[larger_than_floor]


def report(replay):
    recordings = load_trials(replay, include_setup=True)
    reserved = [trial for trial in recordings if trial.repeat in (5, 6)]
    candidates, waveforms = readouts(replay, recordings)
    methods = [*candidates, *waveforms]
    results = {key: [] for key in product(methods, TOLERANCES)}
    reference_count = 0
    for trial in reserved:
        span = trial.score_span
        time = trial.elapsed_ms[span] / 1000
        reference = trial.references[span, 1]
        reference_cycles = eligible_cycles(time, reference)
        reference_count += len(reference_cycles)
        for method, polar in zip(
            methods, trial_levels(trial, candidates, waveforms).T, strict=True
        ):
            polar_cycles = eligible_cycles(time, polar)
            for tolerance in TOLERANCES:
                results[method, tolerance].append(
                    compare_trial(
                        time,
                        reference,
                        polar,
                        reference_cycles,
                        polar_cycles,
                        tolerance,
                    )
                )
    return {
        "reserved_trials": len(reserved),
        "reference_cycles": reference_count,
        "methods": [
            {"method": method, "tolerance_s": tolerance, **summarize(trials)}
            for (method, tolerance), trials in results.items()
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = parser.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.replay), indent=2, allow_nan=False))
