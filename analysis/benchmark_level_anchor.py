# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare fixed Polar-only height anchors without changing timing or gain."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import read_pilots, recorded_rest_blocks, summarize
from benchmark_marked_rest_offset import anchor_samples, interval
from benchmark_packet_coupling import levels as vibration_levels
from benchmark_quiet_levels import PRIMARY
from polar_repeat_setup import HZ
from polar_vibration import REPLAY_RECIPE
from reconstruct_pilot_feedback import ROOT
from threadpoolctl import threadpool_limits

NAMES = ("marked median", "fixed first rest", "fixed normal midpoint", "marked P20")
LOW_QUANTILE = 0.20


def frozen_offsets(first_rest, setup, gain):
    """Use a completed rest and two completed normal setup breaths."""
    initial = (1 - gain) * np.median(first_rest)
    normal_center = np.quantile(setup.reshape(2, 10 * HZ), (0.1, 0.9), axis=1).mean()
    target_low = gain * np.quantile(first_rest, LOW_QUANTILE) + initial
    return initial, 0.5 - gain * normal_center, target_low


def lower_rest_offset(rest, gain, target_low):
    return target_low - gain * np.quantile(rest, LOW_QUANTILE)


def build_levels(streams, timeline, parent, _tracker, settings):
    _, vibration = vibration_levels(
        timeline, streams, parent, settings, tilt_training=True, recipe=REPLAY_RECIPE
    ).T
    clock = timeline.clock
    times, labels, _ = streams["markers"]
    labels = np.asarray(labels)
    markers = tuple(
        zip(
            timeline.windows,
            times[labels == "baseline_start"],
            times[labels == "baseline_end"],
            strict=True,
        )
    )
    normal_end = next(w[-1] for w in timeline.windows if w[1] == "normal")
    window, start, stop = next(row for row in markers if row[1] >= normal_end)
    first_rest = anchor_samples(parent, clock, start, stop, window[-2])
    np.testing.assert_allclose(
        np.median(first_rest), settings["first_rest"], atol=1e-10
    )

    _, _, _, gain_start, gain_end = timeline.windows[settings["gain_setup_trial"] - 1]
    setup_end = gain_start + 20
    if not window[-2] <= gain_start or setup_end > gain_end:
        raise ValueError("The first rest and the normal breaths must precede scoring")
    gain = settings["gain"]
    setup = parent[interval(clock, gain_start, setup_end)]
    initial, normal, target_low = frozen_offsets(first_rest, setup, gain)
    ready = clock >= gain_end
    low = np.full_like(vibration, np.nan)
    for window, start, stop in markers:
        begin, end = window[-2:]
        if start >= gain_end:
            rest = anchor_samples(parent, clock, start, stop, begin)
            low[interval(clock, begin, end)] = lower_rest_offset(rest, gain, target_low)
    for _, start, stop in recorded_rest_blocks(streams, timeline):
        mark_end = start + 10
        rest = anchor_samples(parent, clock, start, mark_end, mark_end)
        low[interval(clock, mark_end, stop)] = lower_rest_offset(rest, gain, target_low)
    return np.column_stack(
        (
            vibration,
            np.where(ready, vibration + initial, np.nan),
            np.where(ready, vibration + normal, np.nan),
            vibration + low,
        )
    )


def reference_floor(errors):
    """Optimistic residual floor after allowing offsets fitted using Vernier."""
    by_wearer = [
        np.concatenate([error for pilot, error in errors if pilot == wearer])
        for wearer in sorted({pilot for pilot, _ in errors})
    ]
    by_trial = [error for _, error in errors]
    return {
        name: float(
            np.sqrt(np.mean(np.concatenate([x - x.mean() for x in groups]) ** 2))
        )
        for name, groups in (
            ("one_offset_per_wearer", by_wearer),
            ("one_offset_per_trial", by_trial),
        )
    }


def simulations():
    # All heights are already on the fixed setup scale. Quantify only the anchor.
    rest = np.repeat([0.1, 0.5], [30, 70])
    setup = np.tile(np.linspace(0.1, 0.9, 100), 2)
    fixed, _, low_target = frozen_offsets(rest, setup, 1.0)
    later = np.repeat([0.1, 0.8], [25, 75])
    shift = 0.3
    holds = np.repeat([-0.25, 1.30, 0.32, 0.44], 4 * HZ) + fixed
    return {
        "fixed_minimum_and_maximum": [
            float(holds.min()),
            float(holds.max()),
        ],
        "fixed_maximum_four_second_drift": float(
            np.ptp(holds.reshape(-1, 4 * HZ), axis=1).max()
        ),
        "fixed_shallow_rise": float(holds[-1] - holds[-4 * HZ - 1]),
        "mark_offset_when_rest_upper_level_changes": {
            "median": float(np.median(rest) - np.median(later)),
            "P20": float(lower_rest_offset(later, 1.0, low_target)),
        },
        "residual_after_repositioning_and_a_lower_mark": float(
            shift + lower_rest_offset(later + shift, 1.0, low_target)
        ),
        "lost_true_height_if_the_wearer_raises_the_whole_mark": float(
            -lower_rest_offset(rest + shift, 1.0, low_target)
        ),
    }


def report(data, replay):
    errors = []

    def observe(trial, _indices, reference, levels):
        if trial.repeat >= 5:
            errors.append((trial.pilot, levels - reference[:, None]))

    pilots = read_pilots(
        data,
        replay,
        build_levels,
        chronological=True,
        observe_trial=observe,
        fixed_columns=(1, 2, 3),
    )
    results, rests = summarize(pilots, False, names=NAMES)
    pooled = np.concatenate([error for _, error in errors])
    for j, scores in enumerate(results.values()):
        error = np.concatenate([r["errors"][:, j] for r in rests])
        width = np.concatenate([r["motion"][:, j] for r in rests])
        scores["pooled_paced_rmse"] = float(np.sqrt(np.mean(pooled[:, j] ** 2)))
        scores["quiet_height_pass"] = int((error <= PRIMARY).sum())
        scores["quiet_joint_pass"] = int(
            ((error <= PRIMARY) & (width <= PRIMARY)).sum()
        )

    return {
        "reserved_trials": len(errors),
        "reserved": results,
        "vernier_assisted_offset_rmse_floor": reference_floor(
            [(pilot, error[:, 1]) for pilot, error in errors]
        ),
        "simulations": simulations(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    parser.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        serialized = json.dumps(report(args.data, args.replay), indent=2) + "\n"
    if args.out:
        args.out.write_text(serialized, encoding="utf-8")
    else:
        print(serialized, end="")
