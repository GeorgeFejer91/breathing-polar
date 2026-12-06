# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Score agreement in waveform height on the reserved published Polar trials."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_polar_correlation import ROOT, balanced, load_trials
from export_reserved_leaderboard import control_waveforms, harmonic_waveforms
from score_wearer_control import (
    REFERENCE_GAP_S,
    cycle_depth_agreement,
    cycle_intervals,
    waveform,
)
from threadpoolctl import threadpool_limits

MIN_EXCURSION = 0.10


def metrics(reference, estimate, cycles):
    summary = waveform(reference, estimate)
    depth = cycle_depth_agreement(reference, estimate, cycles, MIN_EXCURSION)
    return {
        **{
            key: summary[key] for key in ("signed_r", "ccc", "level_bias", "level_rmse")
        },
        "peak_mae": depth["peak_levels"]["mean_absolute_error"],
        "trough_mae": depth["trough_levels"]["mean_absolute_error"],
        "peak_bias": depth["peak_levels"]["mean_signed_error"],
        "trough_bias": depth["trough_levels"]["mean_signed_error"],
        "rise_gain": depth["median_rise_gain"],
        "fall_gain": depth["median_fall_gain"],
    }


def readouts(replay, recordings):
    catalog = json.loads((replay / "pilot-winners.json").read_bytes())["entries"]
    candidates = {tuple(entry["method"]): entry["id"] for entry in catalog}
    waveforms = {
        **harmonic_waveforms(recordings),
        **control_waveforms(replay, recordings),
    }
    return candidates, waveforms


def trial_levels(trial, candidates, waveforms):
    span = trial.score_span
    key = trial.pilot, trial.number
    return np.column_stack(
        (
            *(trial.replay[name][span] for name in candidates.values()),
            *(series[key][span] for series in waveforms.values()),
        )
    )


def report(replay):
    recordings = load_trials(replay, include_setup=True)
    reserved = [trial for trial in recordings if trial.repeat in (5, 6)]
    candidates, waveforms = readouts(replay, recordings)
    methods = [*candidates, *waveforms]
    outcomes, cycle_counts = [], []
    for trial in reserved:
        span = trial.score_span
        reference = trial.references[span, 1]
        attempts = trial_levels(trial, candidates, waveforms)
        if not np.isfinite(attempts).all() or not np.isfinite(reference).all():
            raise ValueError(
                f"Incomplete paired waveform at pilot {trial.pilot}, trial {trial.number}"
            )
        cycles = cycle_intervals(
            trial.elapsed_ms[span] / 1000, reference, MIN_EXCURSION, REFERENCE_GAP_S
        )
        cycle_counts.append(len(cycles))
        rows = [metrics(reference, estimate, cycles) for estimate in attempts.T]
        outcomes.append([list(row.values()) for row in rows])
    scores = np.asarray(outcomes, dtype=float)
    aggregate = balanced(scores, reserved, range(len(reserved)))
    return {
        "reserved_trials": len(reserved),
        "reference_cycles": sum(cycle_counts),
        "trials_with_reference_cycles": sum(count > 0 for count in cycle_counts),
        "minimum_excursion_spans": MIN_EXCURSION,
        "methods": [
            {
                "method": method,
                **{
                    key: float(value) if np.isfinite(value) else None
                    for key, value in zip(rows[0], row, strict=True)
                },
            }
            for method, row in zip(methods, aggregate, strict=True)
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = parser.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.replay), indent=2, allow_nan=False))
