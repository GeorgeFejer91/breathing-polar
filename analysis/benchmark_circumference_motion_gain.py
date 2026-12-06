# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pandas==3.0.1", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare steady-level-preserving gains for the equal-weight virtual Polar mount."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_circumference_baselines import (
    HZ,
    PACKET_ROWS,
    aligned_channels,
    compare,
    complete_cycles,
    first_acquisition,
    pressure_windows,
    setup_levels,
    summarize,
    virtual_polar,
)
from benchmark_circumference_linkage import median_or_none
from benchmark_circumference_transfer import SETUP_END, SETUP_START, source_recordings
from benchmark_feedback_gain_curve import monotone_ceiling
from benchmark_optical_linkage import transmitted_travel
from scipy.optimize import nnls
from score_wearer_control import waveform
from threadpoolctl import threadpool_limits

MOUNT = "50% chest"
BASELINE = "fixed 1.00"
RECIPES = {
    **{f"fixed {gain:.2f}": ("fixed", gain, gain, 0) for gain in (0.75, 1, 1.25, 1.50)},
    **{
        f"{mode} · inner {inner:.2f} · outer {outer:.2f} · radius {radius:.2f}": (
            mode,
            inner,
            outer,
            radius,
        )
        for mode, inner, outer, radius in product(
            ("fixed center", "moving center"),
            (1.25, 1.50, 1.75),
            (0.60, 0.80, 1.00),
            (0.25, 0.50, 1.00),
        )
    },
}
GAIN_METRICS = ("rise_gain", "fall_gain", "settled_change_gain")
MATCH_TOLERANCE = 0.10
PACKET_LENGTHS = (PACKET_ROWS, 10, 3, 1)


def map_level(level, mode, inner, outer, radius):
    """Apply positive inner and outer slopes without moving a constant reading."""
    if mode == "fixed":
        return outer * level
    if mode == "fixed center":
        deviation = np.clip(level, -radius, radius)
    else:
        # With missing input, retain the last center until another sample arrives.
        valid = np.isfinite(level)
        deviation = np.full_like(level, np.nan)
        readings = level[valid]
        if len(readings):
            center = transmitted_travel(readings, 2 * radius, relaxation=0)
            deviation[valid] = readings - center
    return outer * level + (inner - outer) * deviation


def opposing_approach_gap(recipe):
    """Greatest difference between two held outputs at the same measured input."""
    mode, inner, outer, radius = recipe
    return 2 * radius * abs(inner - outer) if mode == "moving center" else 0.0


def candidate_waveforms(time, level):
    early = (time >= SETUP_START) & (time < SETUP_END)
    candidates = {}
    for name, recipe in RECIPES.items():
        if name == BASELINE:
            candidates[name] = level
            continue
        mapped = map_level(level, *recipe)
        candidates[name] = mapped - np.nanmedian(mapped[early])
    return candidates


def common_readouts(raw, time, tape, aeration):
    """Match the existing 2:1 pressure comparison before changing gain."""
    setup = setup_levels(time, tape, aeration)
    if setup is None:
        return None
    preset = virtual_polar(time, raw)
    equal = virtual_polar(time, raw, ratios=(2,), modes=(MOUNT,))
    if preset is None or equal is None:
        return None
    bare, reference = setup
    matched = np.isfinite(np.stack(list(preset.values()))).all(axis=0) & np.isfinite(
        np.stack([bare[name] for name in preset])
    ).all(axis=0)
    return equal[MOUNT], reference, matched, bare


def level_samples(reference, windows, present):
    """Use complete accepted pressure windows on a common absolute-level scale."""
    baseline, raised, returned = windows
    parts = [
        np.arange(section.start, section.stop)
        for section in (baseline, *raised, *returned)
        if complete_cycles(reference, [section], present)
    ]
    return np.concatenate(parts)


def add_level_metrics(row, candidates, reference, windows, matched, *, hindsight=False):
    present = (
        matched
        & np.isfinite(reference)
        & np.isfinite(np.stack(list(candidates.values()))).all(axis=0)
    )
    take = level_samples(reference, windows, present)
    row["level_samples"] = len(take)
    for name, value in candidates.items():
        score = row["scores"][name]
        score["level_waveform_r"] = waveform(reference[take], value[take])["signed_r"]
        if hindsight:
            score["level_monotone_bound"] = monotone_ceiling(
                value[take], reference[take]
            )
        score["all_gains_qualified"] = all(
            score[metric] is not None and 0.8 <= score[metric] <= 1.2
            for metric in GAIN_METRICS
        )
    return take


def independent_tape_fit(chest, waist, reference):
    """Fit positive weights to separately observed tapes, in hindsight only."""
    design = np.column_stack((chest, waist))
    design -= design.mean(axis=0)
    weights, _ = nnls(design, reference - reference.mean())
    return waveform(reference, design @ weights)["signed_r"]


def summarize_candidates(rows, modes=RECIPES):
    result = summarize(rows, modes)
    result["level_samples"] = sum(row["level_samples"] for row in rows)
    for name, score in result["methods"].items():
        individual = [row["scores"][name] for row in rows]
        score["level_waveform_r"] = float(
            np.median([s["level_waveform_r"] for s in individual])
        )
        score["people_with_all_gains_qualified"] = sum(
            s["all_gains_qualified"] for s in individual
        )
        score["opposing_approach_gap"] = (
            opposing_approach_gap(RECIPES[name]) if name in RECIPES else 0.0
        )
        if "level_monotone_bound" in individual[0]:
            bounds = [s["level_monotone_bound"] for s in individual]
            score["level_monotone_bound"] = float(np.median(bounds))
            score["people_with_level_bound_at_least_0_90"] = sum(
                x >= 0.90 for x in bounds
            )
    return result


def select_development(scores):
    baseline = scores[BASELINE]

    def eligible(score):
        return all(
            score[metric] >= baseline[metric] - 0.02
            for metric in ("waveform_r", "peak_phase_locking", "level_waveform_r")
        )

    def rank(name):
        row = scores[name]
        return (
            max(
                abs(np.log(row[metric])) if row[metric] > 0 else np.inf
                for metric in GAIN_METRICS
            ),
            row["settled_change_mae"],
            row["peak_mae"] + row["trough_mae"],
            -row["level_waveform_r"],
        )

    candidates = [name for name, score in scores.items() if eligible(score)]
    return {
        "fixed": min(
            (name for name in candidates if RECIPES[name][0] == "fixed"), key=rank
        ),
        "fixed center": min(
            (name for name in candidates if RECIPES[name][0] == "fixed center"),
            key=rank,
            default=None,
        ),
        "moving center": min(
            (name for name in candidates if RECIPES[name][0] == "moving center"),
            key=rank,
            default=None,
        ),
        "repeatable held level": min(
            (
                name
                for name in candidates
                if scores[name]["opposing_approach_gap"] <= MATCH_TOLERANCE
            ),
            key=rank,
        ),
    }


def simulation(recipe):
    """Check four-second holds, a small reversal, and a repeated terminal level."""
    levels = np.array([0.0, -0.35, -0.29, 1.40, 1.34])
    trace = np.repeat(levels, 4 * HZ)
    output = map_level(trace, *recipe).reshape(-1, 4 * HZ)
    common = np.full(4 * HZ, 0.60)
    from_low = map_level(np.r_[-1.40, common], *recipe)[-1]
    from_high = map_level(np.r_[2.60, common], *recipe)[-1]
    return {
        "largest_held_drift": float(np.max(np.ptp(output, axis=1))),
        "high_level": float(output[3, -1]),
        "low_level": float(output[1, -1]),
        "high_reversal_gain": float((output[3, -1] - output[4, -1]) / 0.06),
        "low_reversal_gain": float((output[2, -1] - output[1, -1]) / 0.06),
        "same_level_approach_gap": float(abs(from_low - from_high)),
    }


def report(archive):
    groups = {"development": [], "reserved": []}
    packet_comparisons = []
    tape_diagnostic = []
    for person, raw, processed in source_recordings(archive, rows=None):
        raw = first_acquisition(raw)
        channels = aligned_channels(raw, processed)
        if channels is None:
            continue
        time, pressure, tape, aeration = channels
        windows = pressure_windows(pressure)
        if windows is None:
            continue
        data = common_readouts(raw, time, tape, aeration)
        if data is None:
            continue
        level, reference, matched, bare = data
        candidates = candidate_waveforms(time, level)
        row = compare(time, candidates, reference, windows, matched=matched)
        if row is None:
            continue
        take = add_level_metrics(row, candidates, reference, windows, matched)
        groups["development" if person % 3 == 0 else "reserved"].append(row)
        if person % 3 == 0:
            continue
        tape_diagnostic.append(
            (
                waveform(reference[take], bare[MOUNT][take])["signed_r"],
                independent_tape_fit(
                    bare["100% chest"][take], bare["0% chest"][take], reference[take]
                ),
            )
        )
        packet_levels = {f"{PACKET_ROWS * 10} ms": level}
        for count in PACKET_LENGTHS[1:]:
            output = virtual_polar(
                time, raw, ratios=(2,), modes=(MOUNT,), packet_rows=count
            )
            if output is not None:
                packet_levels[f"{count * 10} ms"] = output[MOUNT]
        if len(packet_levels) == len(PACKET_LENGTHS):
            timing = compare(time, packet_levels, reference, windows, matched=matched)
            if timing is not None:
                add_level_metrics(
                    timing, packet_levels, reference, windows, matched, hindsight=True
                )
                packet_comparisons.append(timing)
    result = {key: summarize_candidates(rows) for key, rows in groups.items()}
    selected = select_development(result["development"]["methods"])
    result["development_selection"] = selected
    result["matched_packet_comparison"] = summarize_candidates(
        packet_comparisons, tuple(f"{count * 10} ms" for count in PACKET_LENGTHS)
    )
    raw_r, fitted_r = zip(*tape_diagnostic, strict=True)
    result["independent_tape_diagnostic"] = {
        "people": len(raw_r),
        "raw_equal_weight_level_r": median_or_none(raw_r),
        "fitted_nonnegative_level_r": median_or_none(
            [x for x in fitted_r if x is not None]
        ),
        "people_with_fitted_r_at_least_0_90": int(
            sum(x is not None and x >= 0.90 for x in fitted_r)
        ),
    }
    result["simulated_holds"] = {
        name: simulation(RECIPES[name])
        for name in dict.fromkeys((BASELINE, *selected.values()))
        if name is not None
    }
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.archive), indent=2, allow_nan=False))
