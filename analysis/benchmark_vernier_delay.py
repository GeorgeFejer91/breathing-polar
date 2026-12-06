# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8", "pandas==3.0.1", "threadpoolctl==3.6.0"]
# ///
"""Separate available-packet timing from waveform errors in the recorded Polar pilots."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_pilot_baselines import prepare_baselines, scaled_belt
from benchmark_polar_correlation import balanced, load_trials
from benchmark_polar_only import spans
from benchmark_polar_pose_steps import HALF_STEP_METHOD, NAMES, pilot_readout
from benchmark_quiet_levels import PRIMARY
from benchmark_volitional_feedback import OUTCOMES, vernier_scores
from polar_repeat_setup import HZ, MAX_AGE
from reconstruct_pilot_feedback import (
    PACKET_SAMPLES,
    ROOT,
    belt_calibration,
    parse_markers,
    previous_indices,
    read_recording,
)
from threadpoolctl import threadpool_limits
from verify_rest_gain_live import incremental_parent

DELAY_TICKS = np.arange(16)
ADVANCE_TICKS = np.arange(-15, 16)
DELIVERY_S = (0, 0.10, 0.20, 0.25)
METRICS = (
    "r",
    "plv",
    "depth_ratio_at_vernier_turns",
    "return_ratio_at_vernier_turns",
    "upper_mae_at_vernier_peak",
    "lower_mae_at_vernier_trough",
    "level_rmse",
)


def replay_packets(clock, capture, levels, delay_s):
    """Keep the latest completed packet and blank when its captured sample is stale."""
    earlier = previous_indices(capture + delay_s, clock)
    chosen = np.maximum(0, earlier)
    age = clock - capture[chosen]
    fresh = (earlier >= 0) & (age <= MAX_AGE)
    return np.where(fresh, levels[chosen], np.nan)


def known_packet_inputs(streams):
    """Give each ideal packet the true belt level at its original sample times."""
    meta = parse_markers(*streams["markers"][:2])
    start, end, center, width = meta[1:5]
    stamps, force, _ = streams["Respiration"]
    calibration = belt_calibration(stamps, force[:, 0], start, end, center, width)
    native, _, rate = streams["Accelerometer"]
    time = native.reshape(-1, PACKET_SAMPLES)
    terminal = time[:, -1]
    mean_times = time[:, -round(0.12 * rate) :]
    last = scaled_belt(terminal, stamps, force[:, 0], calibration)
    average = scaled_belt(mean_times, stamps, force[:, 0], calibration).mean(axis=1)
    return terminal, last, average


def packet_bank(clock, inputs):
    times, last, average = inputs
    names = [
        (label, delay)
        for label in ("last sample", "mean 120 ms")
        for delay in DELIVERY_S
    ]
    values = np.column_stack(
        [
            replay_packets(
                clock, times, last if label == "last sample" else average, delay
            )
            for label, delay in names
        ]
    )
    return names, values


def common_trial(take, trial_limits, belt, polar, packets):
    """Compare every latency arm on the same contiguous ticks inside this trial."""
    start, stop = trial_limits
    take = take[(take + ADVANCE_TICKS[0] >= start) & (take + ADVANCE_TICKS[-1] < stop)]
    source = np.column_stack(
        (
            belt[take[:, None] - DELAY_TICKS],
            packets[take],
            polar[take[:, None] + ADVANCE_TICKS],
        )
    )
    available = np.isfinite(source).all(axis=1) & np.isfinite(belt[take])
    section = max(spans(available), key=lambda s: s.stop - s.start, default=slice(0, 0))
    if section.stop - section.start < 30 * HZ:
        raise ValueError(
            f"Only {section.stop - section.start} common comparison ticks in a trial"
        )
    take = take[section]
    return belt[take], source[section]


def metrics(scores):
    return {name: float(scores[OUTCOMES.index(name)]) for name in METRICS}


def describe_packets(labels, rows):
    return {
        f"{label} + {delay:g} s": metrics(row)
        for (label, delay), row in zip(labels, rows, strict=True)
    }


def delay_limits(pure):
    """Report consecutive tested delays starting at the exact-reference comparison."""
    earlier = next((i for i, row in enumerate(pure) if row[0] < 0.90), len(pure))
    height_fail = next(
        (i for i, row in enumerate(pure) if max(row[6], row[7]) > PRIMARY), len(pure)
    )
    return {
        "last_consecutive_delay_at_r_090_s": float(DELAY_TICKS[earlier - 1] / HZ),
        "last_consecutive_delay_with_turn_mae_at_most_010_s": float(
            DELAY_TICKS[height_fail - 1] / HZ
        ),
    }


def uncued_summary(rows, labels):
    scores = np.asarray([wave for _, wave in rows])
    pure, packet, shifted = np.split(
        scores.mean(axis=0), (len(DELAY_TICKS), len(DELAY_TICKS) + len(labels))
    )
    return {
        "common_ticks_by_pilot": [count for count, _ in rows],
        **delay_limits(pure),
        "ideal_packets": describe_packets(labels, packet),
        "recorded_unshifted": metrics(shifted[len(ADVANCE_TICKS) // 2]),
        "recorded_most_favorable_per_pilot_r": float(
            scores[:, -len(ADVANCE_TICKS) :, 0].max(axis=1).mean()
        ),
    }


def modeled_holds():
    time = np.arange(-20, 194) / HZ
    edges = [-2, 0, 1.3, 5.3, 6.6, 10.6, 11.1, 15.1, 15.3, 19.3]
    levels = [0.2, 0.2, 1.35, 1.35, -0.30, -0.30, -0.24, -0.24, 0.60, 0.60]
    target = np.interp(time, edges, levels)

    def worst_second(errors, second):
        return max(
            float(np.mean(errors[(time >= at + second) & (time < at + second + 1)]))
            for at in (1.3, 6.6, 11.1, 15.3)
        )

    result = {}
    for delay_s in DELAY_TICKS / HZ:
        output = np.interp(time - delay_s, edges, levels)
        errors = abs(output - target)

        midpoint = np.median(output[(time >= 9.6) & (time < 10.6)])
        changed = np.median(output[(time >= 14.1) & (time < 15.1)])
        result[f"{delay_s:.1f}"] = {
            "worst_first_second_mae": worst_second(errors, 0),
            "worst_fourth_second_mae": worst_second(errors, 3),
            "small_low_change_gain": float((changed - midpoint) / 0.06),
        }
    return result


def report(data, replay):
    trials = [trial for trial in load_trials(replay) if trial.repeat in (5, 6)]
    folders = sorted(data.glob("*/metadata.json"))
    if len(folders) != 2 or len(trials) != 24:
        raise ValueError("Expected both recordings and their 24 reserved trials")
    setup = json.loads((replay / "pilot-rest-gain.json").read_bytes())["pilots"]
    included, counts, scores, uncued = [], [], [], []
    for pilot, folder in enumerate(folders, 1):
        streams = read_recording(folder.parent)
        timeline, reference = prepare_baselines(streams)
        parent, tracker = incremental_parent(timeline)
        estimate = pilot_readout(
            streams, timeline, parent, tracker, setup[str(pilot)], [], audit=True
        )[:, NAMES.index(HALF_STEP_METHOD)]
        labels, packets = packet_bank(timeline.clock, known_packet_inputs(streams))
        reserved = [t for t in trials if t.pilot == pilot]
        indices = timeline.trial_indices(reserved)
        limits = {
            number: np.searchsorted(timeline.clock, (start, stop))
            for number, _, _, start, stop in timeline.windows
        }
        for trial in reserved:
            target, attempts = common_trial(
                indices[trial.number][trial.score_span],
                limits[trial.number],
                reference,
                estimate,
                packets,
            )
            included.append(trial)
            counts.append(len(target))
            scores.append(vernier_scores(target, attempts))
        rest_start, rest_end = timeline.periods["post_baseline"]
        start, stop = np.searchsorted(timeline.clock, (rest_start + 10, rest_end))
        target, attempts = common_trial(
            np.arange(start, stop), (start, stop), reference, estimate, packets
        )
        uncued.append((len(target), vernier_scores(target, attempts)))
    score_rows = np.asarray(scores)
    trial_indices = range(len(included))
    pooled = balanced(score_rows, included, trial_indices)
    pure, packet, shifted = np.split(
        pooled, (len(DELAY_TICKS), len(DELAY_TICKS) + len(labels))
    )
    best = int(shifted[:, 0].argmax())
    per_trial = score_rows[:, -len(ADVANCE_TICKS) :, 0].max(axis=1)
    return {
        "trials": len(included),
        "common_ticks": int(sum(counts)),
        "delay_profiles": {
            f"{delay / HZ:.1f}": metrics(row)
            for delay, row in zip(DELAY_TICKS, pure, strict=True)
        },
        **delay_limits(pure),
        "ideal_packets": describe_packets(labels, packet),
        "recorded_unshifted": metrics(shifted[len(ADVANCE_TICKS) // 2]),
        "recorded_best_global_shift_s": float(ADVANCE_TICKS[best] / HZ),
        "recorded_best_global": metrics(shifted[best]),
        "recorded_most_favorable_per_trial_r": float(
            balanced(per_trial, included, trial_indices)
        ),
        "recorded_trials_at_r_090_if_each_shifted": int((per_trial >= 0.90).sum()),
        "final_uncued": uncued_summary(uncued, labels),
        "simulated_holds": modeled_holds(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
