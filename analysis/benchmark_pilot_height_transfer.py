# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Diagnose transfer of fixed height adjustments fit with earlier Vernier data."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from benchmark_polar_correlation import ROOT, balanced, load_trials
from benchmark_reserved_level_agreement import (
    MIN_EXCURSION,
    metrics,
    readouts,
    trial_levels,
)
from score_wearer_control import REFERENCE_GAP_S, cycle_intervals
from threadpoolctl import threadpool_limits


def fixed_maps(reference, estimates):
    reference_mean, estimates_mean = reference.mean(), estimates.mean(axis=0)
    ref_delta, estimate_delta = reference - reference_mean, estimates - estimates_mean
    spread = np.std(estimates, axis=0)
    covariance = np.mean(ref_delta[:, None] * estimate_delta, axis=0)
    if np.any(spread <= 0) or np.any(covariance <= 0):
        raise ValueError(
            "Fixed gain diagnostics need non-flat, positively signed training waveforms"
        )
    gains = {
        "offset": np.ones_like(spread),
        "least_squares": covariance / spread**2,
        "variance_match": np.std(reference) / spread,
    }
    return {
        name: (gain, reference_mean - gain * estimates_mean)
        for name, gain in gains.items()
    }


def earlier_recording(pilot, recordings, reserved, candidates, waveforms):
    first_reserved = min(t.number for t in reserved if t.pilot == pilot)
    coverage = Counter()
    estimates, references = [], []
    for t in recordings:
        if t.pilot != pilot or not 1 < t.number < first_reserved:
            continue
        values = trial_levels(t, candidates, waveforms)
        reference = t.references[t.score_span, 1]
        common = np.isfinite(reference) & np.isfinite(values).all(axis=1)
        if common.any():
            coverage[t.condition] += 1
            estimates.append(values[common])
            references.append(reference[common])
    if not estimates:
        raise ValueError(
            f"No common training ticks before pilot {pilot}'s reserved trials"
        )
    x, y = np.vstack(estimates), np.concatenate(references)
    return fixed_maps(y, x), {"trials_by_condition": dict(coverage), "samples": len(y)}


def report(replay):
    recordings = load_trials(replay, include_setup=True)
    reserved = [trial for trial in recordings if trial.repeat in (5, 6)]
    candidates, waveforms = readouts(replay, recordings)
    methods = [*candidates, *waveforms]
    pilots = sorted({trial.pilot for trial in reserved})
    if len(pilots) != 2:
        raise ValueError("Expected the two pilot recordings")
    maps, coverage = {}, {}
    for pilot in pilots:
        maps[pilot], coverage[pilot] = earlier_recording(
            pilot, recordings, reserved, candidates, waveforms
        )
    outcomes = {}
    for trial in reserved:
        values = trial_levels(trial, candidates, waveforms)
        reference = trial.references[trial.score_span, 1]
        if not np.isfinite(values).all() or not np.isfinite(reference).all():
            raise ValueError(
                f"Incomplete reserved waveform at pilot {trial.pilot}, trial {trial.number}"
            )
        cycles = cycle_intervals(
            trial.elapsed_ms[trial.score_span] / 1000,
            reference,
            MIN_EXCURSION,
            REFERENCE_GAP_S,
        )
        diagnostics = {"uncorrected": values}
        other = next(pilot for pilot in pilots if pilot != trial.pilot)
        for label, fitter in (("same_pilot", trial.pilot), ("other_pilot", other)):
            for name, (gain, offset) in maps[fitter].items():
                diagnostics[f"{label}_{name}"] = values * gain + offset
        for name, prediction in diagnostics.items():
            rows = [metrics(reference, estimate, cycles) for estimate in prediction.T]
            outcomes.setdefault(name, []).append([list(row.values()) for row in rows])
    scores = {
        name: balanced(np.asarray(series, dtype=float), reserved, range(len(reserved)))
        for name, series in outcomes.items()
    }
    for key, series in scores.items():
        if not np.allclose(
            scores["uncorrected"][:, 0], series[:, 0], rtol=0, atol=1e-12
        ):
            raise ValueError(
                f"Fixed height adjustment changed signed correlation for {key}"
            )
    names = list(rows[0])
    return {
        "reserved_trials": len(reserved),
        "training_coverage_by_pilot": coverage,
        "methods": [
            {
                "method": method,
                "diagnostics": {
                    name: {
                        key: float(value) if np.isfinite(value) else None
                        for key, value in zip(names, series[i], strict=True)
                    }
                    for name, series in scores.items()
                },
            }
            for i, method in enumerate(methods)
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = parser.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.replay), indent=2, allow_nan=False))
