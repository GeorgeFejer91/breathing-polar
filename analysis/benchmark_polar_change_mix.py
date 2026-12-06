# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "matplotlib==3.10.8", "numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5",
#     "scikit-learn==1.8.0", "scipy==1.17.1", "threadpoolctl==3.6.0",
# ]
# ///
"""Test causal level and change mixing within the contemporaneous Polar readouts."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import METRICS
from benchmark_packet_band import band_fit
from benchmark_pilot_turn_alignment import align_turns, eligible_cycles
from benchmark_polar_correlation import balanced, load_trials
from benchmark_polar_only import spans
from benchmark_polar_waveform_mix import BASE, load_bank, quiet_banks
from benchmark_quiet_levels import PRIMARY
from benchmark_rotor_axis_setup import (
    ADJUSTED_HOLDS_S,
    FULL_HOLDS_S,
    PROFILE_S,
    positions,
)
from benchmark_state_blend import steady_at_reference
from benchmark_volitional_feedback import OUTCOMES, vernier_scores
from polar_repeat_setup import HZ
from reconstruct_pilot_feedback import ROOT
from score_wearer_control import PACE_TURN_TOLERANCE_S, waveform
from threadpoolctl import threadpool_limits

MEDIAN = "current median"
SETTINGS = {
    f"{travel or 'no'} travel anchor · {trim:g} level trim": (travel, trim)
    for travel, trim in product((None, 0.05, 0.15, 0.4), (0.0, 0.1))
}
PRIMARY_SETTINGS = {
    f"baseline · {travel or 'no'} travel anchor · {trim:g} step trim": (travel, trim)
    for travel, trim in product((None, 0.15, 0.4), (0.1, 0.25))
}
LIVE = (BASE, MEDIAN, *SETTINGS, *PRIMARY_SETTINGS)
ENVELOPE = (
    "best shape, 26 tracks",
    "best shape, 28 tracks",
    "closest height, 28 tracks",
)


def blend_changes(bank, anchoring_travel, trim, *, primary=None, step_trim=0.0):
    """Change the output only within the measured level and increment intervals."""
    out = np.full(len(bank), np.nan)
    for section in spans(np.isfinite(bank).all(axis=1)):
        levels = bank[section]
        anchor = np.median(levels, axis=1) if primary is None else levels[:, primary]
        low, high = np.quantile(levels, (trim, 1 - trim), axis=1)
        steps = np.diff(levels, axis=0)
        if primary is None or not len(steps):
            usual = np.median(steps, axis=1)
        else:
            lower_step, upper_step = np.quantile(
                steps, (step_trim, 1 - step_trim), axis=1
            )
            usual = np.clip(steps[:, primary], lower_step, upper_step)
        total = np.median(abs(steps), axis=1)
        weight = (
            np.zeros_like(usual)
            if anchoring_travel is None
            else -np.expm1(-total / anchoring_travel)
        )
        previous = float(np.clip(anchor[0], low[0], high[0]))
        out[section.start] = previous
        for offset, (move, small, large, mix) in enumerate(
            zip(usual, steps.min(axis=1), steps.max(axis=1), weight, strict=True), 1
        ):
            proposed = previous + move
            proposed += mix * (anchor[offset] - proposed)
            lower = max(low[offset], previous + small)
            upper = min(high[offset], previous + large)
            previous = min(upper, max(lower, proposed))
            out[section.start + offset] = previous
    return out


def live_bank(bank, baseline):
    return np.column_stack(
        (
            bank[:, baseline],
            np.median(bank, axis=1),
            *(blend_changes(bank, *recipe) for recipe in SETTINGS.values()),
            *(
                blend_changes(bank, travel, 0, primary=baseline, step_trim=trim)
                for travel, trim in PRIMARY_SETTINGS.values()
            ),
        )
    )


def oracle(reference, bank):
    lo, hi = bank.min(axis=1), bank.max(axis=1)
    correlation, witness, _ = band_fit((lo + hi) / 2, reference, (hi - lo) / 2)
    if correlation is None or np.any((witness < lo - 1e-10) | (witness > hi + 1e-10)):
        raise ValueError("Invalid envelope witness")
    return witness


def score_trial(trial, reference, bank):
    if not np.isfinite(bank).all():
        raise ValueError("Scored ticks must be available for every trace")
    time = trial.elapsed_ms[trial.score_span] / 1000
    ref_cycles = eligible_cycles(time, reference)
    matches = []
    for output in bank.T:
        cycles = eligible_cycles(time, output)
        _, close, _ = align_turns(
            time, output, ref_cycles, cycles, PACE_TURN_TOLERANCE_S
        )
        matches.append((len(cycles), len(close)))
    return vernier_scores(reference, bank), matches, len(ref_cycles)


def summarize_rows(rows, trials, names, *, balanced_trials):
    scores, cycles, references = zip(*rows, strict=True)
    if balanced_trials:
        aggregate = balanced(np.asarray(scores), trials, range(len(trials)))
    else:
        aggregate = np.mean(
            [
                np.mean(
                    [s for t, s in zip(trials, scores, strict=True) if t.pilot == p],
                    axis=0,
                )
                for p in (1, 2)
            ],
            axis=0,
        )
    amounts = np.asarray(cycles).sum(axis=0)
    return {
        name: {
            **{metric: float(row[OUTCOMES.index(metric)]) for metric in METRICS},
            "complete_polar_cycles": int(amounts[i, 0]),
            "matched_cycles_within_one_second": int(amounts[i, 1]),
            "complete_vernier_cycles": sum(references),
        }
        for i, (name, row) in enumerate(zip(names, aggregate, strict=True))
    }


def quiet_scores(windows, baseline, count):
    rows = {name: [] for name in LIVE}
    closest, strict = [], []
    for _, bank, reference in windows:
        for name, output in zip(
            LIVE, live_bank(bank[:, :count], baseline).T, strict=True
        ):
            rows[name].append(
                (
                    float(np.mean(abs(output - reference))),
                    float(np.ptp(np.quantile(output, (0.05, 0.95)))),
                )
            )
        lo, hi = bank.min(axis=1), bank.max(axis=1)
        closest.append(float(np.mean(abs(reference - np.clip(reference, lo, hi)))))
        strict.append(steady_at_reference(lo, hi, reference, PRIMARY))
    return {
        "windows": len(windows),
        "reset_at_first_tick": {
            name: {
                "median_height_mae": float(np.median(rows, axis=0)[0]),
                "median_movement": float(np.median(rows, axis=0)[1]),
                "joint_pass": sum(a <= PRIMARY and b <= PRIMARY for a, b in rows),
            }
            for name, rows in rows.items()
        },
        "tickwise_height_at_most_0_10": sum(v <= PRIMARY for v in closest),
        "tickwise_pointwise_height_and_steadiness_pass": sum(strict),
    }


def simulation(selected):
    periods = [9.5, 7.3, 5, 3.1, 4, 2.4, 1.8, 2.1]
    ends = PROFILE_S[-1] + np.r_[0, np.cumsum(periods)]
    time = np.arange(0, ends[-1], 1 / HZ)
    phase = np.interp(time, ends, np.arange(len(ends)))
    reference = 0.5 + positions(time) / 8 + 0.24 * (1 - np.cos(2 * np.pi * phase))
    movement = 0.18 * np.sin(2.4 * time)
    offsets = np.array([-0.07, -0.02, 0.0, 0.02, 0.07])
    patterns = {
        "stable": (0, 0, 0, 0, 0),
        "one distorted": (0, 0, 1, 0, 0),
        "shared distortion": (0, 1, 1, 1, 0),
    }
    held = (*FULL_HOLDS_S, *ADJUSTED_HOLDS_S)
    late = [(time >= end - 1) & (time < end) for _, end in held]
    heights = np.array([np.median(reference[w]) for w in late])
    moving = time >= ends[0]
    report = {}
    for name, mask in patterns.items():
        bank = reference[:, None] + offsets + movement[:, None] * np.array(mask)
        report[name] = {}
        readings = live_bank(bank, 2)
        for key in dict.fromkeys((BASE, MEDIAN, *selected)):
            estimate = readings[:, LIVE.index(key)]
            holding = np.array([np.median(estimate[w]) for w in late])
            report[name][key] = {
                "worst_fourth_second_mae": max(
                    float(np.mean(abs(estimate[w] - reference[w]))) for w in late
                ),
                "worst_fourth_second_motion": max(
                    float(np.ptp(estimate[w])) for w in late
                ),
                "adjustment_gain": (
                    (holding[2:] - holding[:2]) / (heights[2:] - heights[:2])
                ).tolist(),
                "varying_pace_r": waveform(reference[moving], estimate[moving])[
                    "signed_r"
                ],
            }
    return report


def report(data, replay):
    trials = load_trials(replay, include_setup=True)
    columns, banks, native = load_bank(data, replay, trials)
    earlier, reserved, development, test = [], [], [], []
    count = len(columns)
    baseline = columns.index(BASE)
    first = {
        p: min(t.number for t in trials if t.pilot == p and t.repeat >= 5)
        for p in (1, 2)
    }
    near = []
    for t in trials:
        span = t.score_span
        bank = banks[t.pilot, t.number]
        y = t.references[span, 1]
        if t.repeat >= 5:
            adaptive = live_bank(bank[:, :count], baseline)[span]
            sample = bank[span]
            close = np.clip(y, sample.min(axis=1), sample.max(axis=1))
            envelope = np.column_stack(
                (oracle(y, sample[:, :count]), oracle(y, sample), close)
            )
            reserved.append(t)
            test.append(score_trial(t, y, np.column_stack((adaptive, envelope))))
            near.append(float(np.mean(abs(y - close))))
        elif 1 < t.number < first[t.pilot] and np.isfinite(bank[span, :count]).all():
            earlier.append(t)
            development.append(
                score_trial(t, y, live_bank(bank[:, :count], baseline)[span])
            )
    if len(reserved) != 24:
        raise ValueError("Expected all 24 reserved comparisons")
    dev = summarize_rows(development, earlier, LIVE, balanced_trials=False)
    choice = {
        "median_step": max(SETTINGS, key=lambda name: dev[name]["r"]),
        "baseline_step": max(PRIMARY_SETTINGS, key=lambda name: dev[name]["r"]),
    }
    return {
        "published_readouts": count,
        "envelope_readouts": banks[reserved[0].pilot, reserved[0].number].shape[1],
        "development_trials": len(earlier),
        "reserved_trials": len(reserved),
        "change_mix_selected_on_earlier_trials": choice,
        "development": dev,
        "reserved": summarize_rows(
            test, reserved, (*LIVE, *ENVELOPE), balanced_trials=True
        ),
        "tickwise_best_height_median_trial_mae": float(np.median(near)),
        "low_quiet": quiet_scores(
            list(quiet_banks(replay, columns, native)), baseline, count
        ),
        "simulation": simulation(choice.values()),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
