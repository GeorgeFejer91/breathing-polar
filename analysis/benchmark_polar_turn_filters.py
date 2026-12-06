# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "matplotlib==3.10.8", "numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5",
#     "scikit-learn==1.8.0", "scipy==1.17.1", "threadpoolctl==3.6.0",
# ]
# ///
"""Test causal level filters for false turns in the fixed-scale Polar trace."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import read_pilots, trailing_median
from benchmark_feedback_agreement import score_block
from benchmark_packet_coupling import pace_in_pilot_rests
from benchmark_pilot_turn_alignment import align_turns, eligible_cycles
from benchmark_polar_correlation import balanced, correlations
from benchmark_polar_only import spans
from benchmark_polar_pose_steps import HALF_STEP_METHOD, NAMES, pilot_readout
from benchmark_quiet_levels import PRIMARY
from benchmark_reserved_level_agreement import metrics
from benchmark_rotor_axis_setup import (
    ADJUSTED_HOLDS_S,
    FULL_HOLDS_S,
    PROFILE_S,
    positions,
)
from numpy.lib.stride_tricks import sliding_window_view
from polar_repeat_setup import HZ
from reconstruct_pilot_feedback import ROOT, previous_indices
from score_wearer_control import PACE_TURN_TOLERANCE_S
from threadpoolctl import threadpool_limits

SETTINGS = (
    *(("median", count, 0) for count in (3, 5, 7, 9, 13, 17)),
    *(("extrema", count, 0) for count in (2, 3, 4, 5, 7, 9)),
    *product(("bilateral",), (5, 9, 13, 17), (0.04, 0.08, 0.16, 0.32)),
)
BASELINE = ("unfiltered", 1, 0)
METHODS = (BASELINE, *SETTINGS)
OFFSETS = tuple(range(-8, 9))


def trailing_windows(values, count):
    return sliding_window_view(np.pad(values, (count - 1, 0), mode="edge"), count)


def causal_filter(values, setting):
    """Use a fixed trailing history and start over at missing ticks."""
    method, count, width = setting
    if method == "median":
        return trailing_median(values, count)
    result = values.copy()
    for section in spans(np.isfinite(values)):
        window = trailing_windows(values[section], count)
        if method == "extrema":
            low = np.max(trailing_windows(window.min(axis=1), count), axis=1)
            high = np.min(trailing_windows(window.max(axis=1), count), axis=1)
            result[section] = low + (high - low) / 2
        else:
            anchor = np.median(window[:, -3:], axis=1)
            delta = window - anchor[:, None]
            age = np.arange(count - 1, -1, -1) / (count - 1)
            weight = np.exp(-0.5 * (delta / width) ** 2) * np.exp2(-2 * age)
            result[section] = anchor + (weight * delta).sum(axis=1) / weight.sum(axis=1)
    return result


def filter_bank(values):
    return np.column_stack((values, *(causal_filter(values, s) for s in SETTINGS)))


def shift_correlations(reference, output):
    """Use the same reference ticks for every retrospective shift."""
    edge = max(OFFSETS)
    return np.column_stack(
        [
            correlations(
                output[edge + shift : len(reference) - edge + shift],
                reference[edge:-edge, None],
            )[:, 0]
            for shift in OFFSETS
        ]
    )


def score_trial(trial, reference, traces):
    time = trial.elapsed_ms[trial.score_span] / 1000
    reference_cycles = eligible_cycles(time, reference)
    plv = score_block(np.column_stack((reference, reference, traces)), 6)[4][1:]
    scores = []
    for output, locking in zip(traces.T, plv, strict=True):
        output_cycles = eligible_cycles(time, output)
        _, matches, _ = align_turns(
            time, output, reference_cycles, output_cycles, PACE_TURN_TOLERANCE_S
        )
        result = metrics(reference, output, reference_cycles)
        scores.append((result, locking, len(output_cycles), len(matches)))
    return trial, len(reference_cycles), scores, shift_correlations(reference, traces)


def summarize_trials(records, *, reserved):
    trials, cycle_counts, score_rows, shifts = zip(*records, strict=True)
    scores = zip(*score_rows, strict=True)
    cells = {}
    for index, trial in enumerate(trials):
        cells.setdefault(trial.pilot, {}).setdefault(trial.condition, []).append(index)
    results = {}
    for column, (setting, rows) in enumerate(zip(METHODS, scores, strict=True)):
        outcomes, plv, detected, matched = zip(*rows, strict=True)
        names = (*outcomes[0], "plv")
        values = np.asarray(
            [
                (*m.values(), p, *s[column])
                for m, p, s in zip(outcomes, plv, shifts, strict=True)
            ],
            dtype=float,
        )
        if reserved:
            aggregate = balanced(values, trials, range(len(trials)))
        else:
            # Pilot 1 lacks an earlier deep trial after the fixed gain has been set.
            by_pilot = [
                np.mean(
                    [np.median(values[ix], axis=0) for ix in conditions.values()],
                    axis=0,
                )
                for conditions in cells.values()
            ]
            aggregate = np.mean(by_pilot, axis=0)
        results[setting] = {
            **dict(zip(names, map(float, aggregate[: len(names)]), strict=True)),
            "complete_polar_cycles": sum(detected),
            "matched_cycles": sum(matched),
            "reference_cycles": sum(cycle_counts),
            "signed_r_by_shift": aggregate[len(names) :].tolist(),
        }
    return results


def shortlist(development):
    def rank(setting):
        row = development[setting]
        return (
            row["matched_cycles"],
            row["signed_r"],
            -row["peak_mae"] - row["trough_mae"],
        )

    baseline = development[BASELINE]
    eligible = [
        setting
        for setting, measures in development.items()
        if measures["signed_r"] >= baseline["signed_r"]
        and measures["plv"] >= baseline["plv"]
        and all(measures[key] <= baseline[key] for key in ("peak_mae", "trough_mae"))
        and all(
            abs(1 - measures[key]) <= abs(1 - baseline[key])
            for key in ("rise_gain", "fall_gain")
        )
    ]
    return {
        "baseline": BASELINE,
        "preserves_earlier_scores": max(eligible, key=rank),
        **{
            family: max((s for s in SETTINGS if s[0] == family), key=rank)
            for family in ("median", "extrema", "bilateral")
        },
    }


def fixed_alignment(earlier, reserved):
    scores = earlier["signed_r_by_shift"]
    chosen = max(range(len(OFFSETS)), key=lambda i: (scores[i], -abs(OFFSETS[i])))
    later = reserved["signed_r_by_shift"]
    return {
        "shift_s": OFFSETS[chosen] / HZ,
        "reserved_r_unshifted": later[OFFSETS.index(0)],
        "reserved_r_shifted": later[chosen],
    }


def score_rests(rests, column):
    count = np.concatenate([rest["motion"][:, column] for rest in rests])
    error = np.concatenate([rest["errors"][:, column] for rest in rests])
    return {
        "low_quiet_windows": len(count),
        "quiet_and_close": int(((count <= PRIMARY) & (error <= PRIMARY)).sum()),
        "median_quiet_width": float(np.median(count)),
        "median_quiet_mae": float(np.median(error)),
        "pace": pace_in_pilot_rests(rests, column),
    }


def simulation(selected, noisy):
    periods = [9.5, 10.5, 9.2, 10.1, 4.2, 3.8, 2.2, 1.65, 1.8, 2.1]
    ends = PROFILE_S[-1] + np.r_[0, np.cumsum(periods)]

    def profile(time):
        phase = np.interp(time, ends, np.arange(len(ends)))
        return 0.5 + positions(time) / 8 + 0.24 * (1 - np.cos(2 * np.pi * phase))

    time = np.arange(0, ends[-1], 1 / HZ)
    reference = profile(time)
    signal = reference.copy()
    if noisy:
        capture = np.arange(-0.36, ends[-1], 0.36)
        delay = np.resize([0.02, 0.07, 0.16, 0.06, 0.03], len(capture))
        packets = profile(capture - 0.03)
        packets[8::11] += np.resize([0.18, -0.18], len(packets[8::11]))
        signal = packets[previous_indices(capture + delay, time)]
    results = {}
    windows = (*FULL_HOLDS_S, *ADJUSTED_HOLDS_S)
    entry = [(time >= start) & (time < start + 1) for start, _ in windows]
    late = [(time >= end - 1) & (time < end) for _, end in windows]
    heights = np.array([np.median(reference[w]) for w in late])
    breaths = time >= ends[0]
    for label, setting in selected.items():
        output = signal if setting == BASELINE else causal_filter(signal, setting)
        held = np.array([np.median(output[w]) for w in late])
        r, plv = score_block(
            np.column_stack((reference[breaths], reference[breaths], output[breaths])),
            6,
        )[3:5]
        results[label] = {
            "worst_entry_mae": max(
                float(np.mean(abs(output[w] - reference[w]))) for w in entry
            ),
            "worst_late_mae": max(
                float(np.mean(abs(output[w] - reference[w]))) for w in late
            ),
            "worst_late_movement": max(float(np.ptp(output[w])) for w in late),
            "high_and_low_adjustment_gain": (
                (held[2:] - held[:2]) / (heights[2:] - heights[:2])
            ).tolist(),
            "varying_pace_r": float(r[1]),
            "varying_pace_plv": float(plv[1]),
        }
    return results


def report(data, replay):
    earlier, reserved = [], []

    def build(streams, timeline, parent, tracker, settings):
        levels = pilot_readout(streams, timeline, parent, tracker, settings, [])
        return filter_bank(levels[:, NAMES.index(HALF_STEP_METHOD)])

    def observe(trial, _ticks, reference, traces):
        (reserved if trial.repeat >= 5 else earlier).append(
            score_trial(trial, reference, traces)
        )

    pilots = read_pilots(
        data,
        replay,
        build,
        chronological=True,
        observe_trial=observe,
        fixed_columns=range(len(METHODS)),
    )
    if len(reserved) != 24:
        raise ValueError("Expected the 24 reserved comparisons")
    development = summarize_trials(earlier, reserved=False)
    selected = shortlist(development)
    paced = summarize_trials(reserved, reserved=True)
    later_rests = [
        block for _, rests in pilots for block in rests if block["name"] != "9"
    ]
    return {
        "development_trials": len(earlier),
        "reserved_trials": len(reserved),
        "offline_shift_grid_s": [offset / HZ for offset in OFFSETS],
        "selected": {
            label: {
                "setting": setting,
                "development": development[setting],
                "reserved": paced[setting],
                "offline_alignment": fixed_alignment(
                    development[setting], paced[setting]
                ),
                "uncued": score_rests(later_rests, METHODS.index(setting)),
            }
            for label, setting in selected.items()
        },
        "sweep": [
            {
                "setting": setting,
                "development": development[setting],
                "reserved": paced[setting],
            }
            for setting in METHODS
        ],
        "simulation_clean": simulation(selected, False),
        "simulation_delayed_with_spikes": simulation(selected, True),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
