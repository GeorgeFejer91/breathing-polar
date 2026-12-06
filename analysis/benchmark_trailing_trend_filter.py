# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "matplotlib==3.10.8", "numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5",
#     "scikit-learn==1.8.0", "scipy==1.17.1", "threadpoolctl==3.6.0",
# ]
# ///
"""Evaluate trailing total-variation and L1 trend filters on Polar feedback."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import BASE, choose, read_pilots, summarize
from benchmark_packet_band import band_fit
from benchmark_packet_coupling import levels, pace_in_pilot_rests
from benchmark_polar_only import spans
from benchmark_quiet_levels import PRIMARY
from benchmark_quiet_packet_band import minimum_width_trace, quantile_width
from benchmark_rotor_axis_setup import (
    ADJUSTED_HOLDS_S,
    FULL_HOLDS_S,
    PROFILE_S,
    positions,
)
from benchmark_state_blend import expansion_for_target
from numpy.lib.stride_tricks import sliding_window_view
from polar_repeat_setup import HZ
from polar_vibration import REPLAY_RECIPE
from reconstruct_pilot_feedback import ROOT, previous_indices
from scipy.optimize import lsq_linear
from score_wearer_control import cycle_score, waveform
from threadpoolctl import threadpool_limits

VIBRATION = "vibration-corrected tilt"
SETTINGS = tuple(product((1, 2), (7, 13), (0.02, 0.08)))
METHODS = {1: "total variation", 2: "L1 trend"}
LABELS = tuple(
    f"{METHODS[order]} · {count} ticks · λ {strength:g}"
    for order, count, strength in SETTINGS
)
NAMES = (BASE, VIBRATION, *LABELS)


def fitted_endpoint(window, design, penalty):
    """Solve the bounded dual and emit only the newest fitted observation."""
    centered = window - window[-1]
    solution = lsq_linear(
        design,
        centered,
        bounds=(-penalty, penalty),
        method="bvls",
        max_iter=10 * design.shape[1],
    )
    if not solution.success:
        raise ValueError(f"Trend fit failed: {solution.message}")
    return window[-1] - solution.x[-1]


def trailing_filter(values, order, count, penalty):
    """Restart the trailing window after a missing emission."""
    design = np.diff(np.eye(count), n=order, axis=0).T
    result = values.copy()
    for run in spans(np.isfinite(values)):
        source = values[run]
        if len(source) < count:
            continue
        latest = np.fromiter(
            (
                fitted_endpoint(window, design, penalty)
                for window in sliding_window_view(source, count)
            ),
            dtype=float,
            count=len(source) - count + 1,
        )
        result[run.start + count - 1 : run.stop] = latest
    return result


def filtered_bank(values):
    return np.column_stack(
        (values, *(trailing_filter(values, *setting) for setting in SETTINGS))
    )


def simulation(noise):
    """Replay box holds, shallow adjustments, and a changing pace with packet delays."""
    periods = [9.5, 10.5, 9.2, 10.1, 4.2, 3.8, 2.2, 1.65, 1.8, 2.1]
    ends = PROFILE_S[-1] + np.r_[0, np.cumsum(periods)]

    def profile(time):
        phase = np.interp(time, ends, np.arange(len(ends)))
        return 0.5 + positions(time) / 8 + 0.24 * (1 - np.cos(2 * np.pi * phase))

    ticks = np.arange(0, ends[-1], 1 / HZ)
    capture = np.arange(-0.36, ends[-1], 0.36)
    delay = np.resize([0.02, 0.07, 0.16, 0.06, 0.03], len(capture))
    signal = profile(capture - 0.03)
    if noise:
        signal += np.random.default_rng(42).normal(0, 0.025, len(capture))
        signal[8::11] += np.resize([0.18, -0.18], len(signal[8::11]))
    truth = profile(ticks)
    bank = filtered_bank(signal[previous_indices(capture + delay, ticks)])
    hold_windows = (*FULL_HOLDS_S, *ADJUSTED_HOLDS_S)
    entry = [(ticks >= start) & (ticks < start + 1) for start, _ in hold_windows]
    settled = [(ticks >= end - 1) & (ticks < end) for _, end in hold_windows]
    target = np.array([np.median(truth[w]) for w in settled])
    bands = {
        "slow": (ticks >= ends[0]) & (ticks < ends[4]),
        "fast": (ticks >= ends[6]) & (ticks < ends[-1]),
    }
    results = {}
    for name, estimate in zip(("uncorrected", *LABELS), bank.T, strict=True):
        levels_held = np.array([np.median(estimate[w]) for w in settled])
        gain = (levels_held[2:] - levels_held[:2]) / (target[2:] - target[:2])
        measured = results[name] = {
            "worst_first_second_mae": max(
                float(np.mean(abs(estimate[w] - truth[w]))) for w in entry
            ),
            "worst_fourth_second_error": max(
                float(np.max(abs(estimate[w] - truth[w]))) for w in settled
            ),
            "worst_fourth_second_motion": max(
                float(np.ptp(estimate[w])) for w in settled
            ),
            "small_adjustment_gain": gain.tolist(),
        }
        for band, keep in bands.items():
            measured[f"{band}_r"] = waveform(truth[keep], estimate[keep])["signed_r"]
            phase = cycle_score(ticks[keep], truth[keep], estimate[keep], 0.10)
            measured[f"{band}_plv"] = phase["phase_locking"]
    return results


def correction_bounds(cases, quiet):
    """Use Vernier in hindsight to bound what any correction of this size can do."""
    bounds = {}
    for penalty in sorted({setting[-1] for setting in SETTINGS}):
        correlations = [
            band_fit(parent[:, 0], reference, penalty)[0] or 0.0
            for reference, parent in cases
        ]
        possible_height, possible_motion = [], []
        for parent, reference in quiet:
            errors = np.maximum(abs(parent - reference) - penalty, 0)
            best, _ = minimum_width_trace(parent - penalty, parent + penalty)
            possible_height.append(float(np.mean(errors)) <= PRIMARY)
            possible_motion.append(float(quantile_width(best)) <= PRIMARY)
        bounds[str(penalty)] = {
            "upper_mean_paced_r": float(np.mean(correlations)),
            "quiet_windows": len(quiet),
            "quiet_height_possible": sum(possible_height),
            "quiet_motion_possible": sum(possible_motion),
            "quiet_neither_limit_rules_out": sum(
                height and motion
                for height, motion in zip(possible_height, possible_motion, strict=True)
            ),
        }
    return {
        "by_correction_size": bounds,
        "minimum_correction_size_for_mean_r_0_90": expansion_for_target(cases),
    }


def report(data, replay, *, bounds_only=False):
    cases = []

    def build(streams, timeline, parent, _tracker, settings):
        base, vibration = levels(
            timeline,
            streams,
            parent,
            settings,
            tilt_training=True,
            recipe=REPLAY_RECIPE,
        ).T
        bank = vibration if bounds_only else filtered_bank(vibration)
        return np.column_stack((base, bank))

    def observe(trial, _ticks, reference, wave):
        if trial.repeat >= 5:
            cases.append((reference, wave[:, 1:2]))

    pilots = read_pilots(data, replay, build, chronological=True, observe_trial=observe)
    names = NAMES[:2] if bounds_only else NAMES
    reserved, rests = summarize(pilots, False, names=names)
    quiet = [
        (output[:, 1], reference)
        for block in rests
        for output, reference in zip(
            block["quiet_samples"], block["quiet_reference"], strict=True
        )
    ]
    bounds = correction_bounds(cases, quiet)
    if bounds_only:
        return bounds
    development, _ = summarize(pilots, True, names=NAMES)
    selection = {
        BASE: development[VIBRATION],
        **{name: development[name] for name in LABELS},
    }
    choice, eligible = choose(selection, names=tuple(selection))
    width = np.concatenate([r["motion"] for r in rests])
    error = np.concatenate([r["errors"] for r in rests])
    for index, name in enumerate(NAMES):
        reserved[name]["quiet_height_and_motion_pass"] = int(
            ((width[:, index] <= PRIMARY) & (error[:, index] <= PRIMARY)).sum()
        )
        reserved[name]["pace"] = pace_in_pilot_rests(rests, index)
    return {
        "development_trials": sum(
            repeat < 5 for paced, _ in pilots for repeat, _ in paced
        ),
        "reserved_trials": sum(
            repeat >= 5 for paced, _ in pilots for repeat, _ in paced
        ),
        "selected": VIBRATION if choice == BASE else choice,
        "eligible": [VIBRATION if name == BASE else name for name in eligible],
        "reserved": reserved,
        "hindsight_bounds": bounds,
        "simulation_clean": simulation(False),
        "simulation_noise": simulation(True),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    cli.add_argument(
        "--bounds-only", action="store_true", help="skip fitting the trailing filters"
    )
    args = cli.parse_args()
    with threadpool_limits(1):
        result = report(args.data, args.replay, bounds_only=args.bounds_only)
        print(json.dumps(result, indent=2, allow_nan=False))
