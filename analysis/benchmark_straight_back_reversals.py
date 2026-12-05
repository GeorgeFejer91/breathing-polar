# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Measure small strap reversals with simultaneous modeled play and torso motion."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_standing_chest_depth import DATASET, DT, clean
from benchmark_straight_back_drive import LINEAR, REVERSAL_MM
from benchmark_straight_back_support import (
    AXLES,
    HOLD_TICKS,
    cohorts,
    estimate,
    select_axis,
)
from threadpoolctl import threadpool_limits

PREPARE_TICKS = round(1 / DT)
RAMP_TICKS = round(0.5 / DT)
REPORT_TICKS = round(1 / DT)
CHANGE_THRESHOLD_MM = REVERSAL_MM / 2
HEIGHTS_MM = (-12.0, 0.0, 12.0)
CONFIGURATIONS = (
    ("1.5:1", 0.10, 0.0),
    ("1.5:1", 0.10, 1.0),
    ("1.5:1", 0.10, 0.5),
    ("1.5:1", 0.10, 0.25),
    ("1.5:1", 0.10, 0.125),
    ("1.5:1", 0.05, 0.25),
    ("1.5:1", 0.15, 0.25),
    ("2:1", 0.10, 0.25),
)


def trial_profiles():
    """Same approach and posture history for a reversal and its no-change control."""
    for level in HEIGHTS_MM:
        for direction in (-1, 1):
            before = np.r_[
                np.full(PREPARE_TICKS, level + direction * 0.75),
                np.full(HOLD_TICKS, level),
            ]
            ramp = np.minimum(np.arange(1, HOLD_TICKS + 1) / RAMP_TICKS, 1)
            moved = np.r_[before, level + direction * REVERSAL_MM * ramp]
            held = np.r_[before, np.full(HOLD_TICKS, level)]
            yield level, direction, moved, held


def motion_blocks(track, axis):
    length = 2 * HOLD_TICKS
    for _, _, angles, _, end, _ in track["trials"]:
        for start in range(0, end - length + 1, length):
            support = angles[start : start + length, axis]
            if np.isfinite(support).all():
                yield np.concatenate(
                    (np.repeat(support[:1], PREPARE_TICKS, axis=0), support)
                )


def score_pair(moved, held, direction):
    # Compare settled one-second medians on either side of the intervention.
    transition = PREPARE_TICKS + HOLD_TICKS
    before = slice(transition - REPORT_TICKS, transition)
    after = slice(-REPORT_TICKS, None)
    moved_delta = float(np.median(moved[after]) - np.median(moved[before]))
    held_delta = float(np.median(held[after]) - np.median(held[before]))
    signed_change = direction * moved_delta
    return {
        "gain": signed_change / REVERSAL_MM,
        "seen": signed_change >= CHANGE_THRESHOLD_MM,
        "wrong_direction": signed_change < 0,
        "false_step": abs(held_delta) >= CHANGE_THRESHOLD_MM,
        "held_change_mm": abs(held_delta),
    }


def evaluate(configuration, replays):
    ratio, play, coupling = configuration
    drive = LINEAR[ratio]
    profiles = list(trial_profiles())
    rows = []
    for wearer, span, support in replays:
        angle = coupling * support
        for level, direction, moved, held in profiles:
            row = score_pair(
                estimate(moved, angle, span, drive=drive, play=play),
                estimate(held, angle, span, drive=drive, play=play),
                direction,
            )
            rows.append((wearer, level, row))
    if not rows:
        raise ValueError("No complete eight-second standing motion blocks")

    def summary(examples):
        return {
            "reversals": len(examples),
            "seen": sum(r["seen"] for r in examples),
            "wrong_direction": sum(r["wrong_direction"] for r in examples),
            "false_steps_in_matched_controls": sum(r["false_step"] for r in examples),
            "both_correct": sum(r["seen"] and not r["false_step"] for r in examples),
            "median_gain": float(np.median([r["gain"] for r in examples])),
            "p10_gain": float(np.quantile([r["gain"] for r in examples], 0.10)),
            "p90_held_change_mm": float(
                np.quantile([r["held_change_mm"] for r in examples], 0.90)
            ),
        }

    return {
        "ratio": ratio,
        "play_mm": play,
        "support_angle_transfer": coupling,
        "all": summary([row for _, _, row in rows]),
        "by_height_mm": {
            str(level): summary([row for _, height, row in rows if height == level])
            for level in HEIGHTS_MM
        },
        "wearers_with_every_pair_correct": sum(
            all(
                r["seen"] and not r["false_step"]
                for name, _, r in rows
                if name == wearer
            )
            for wearer in {name for name, _, _ in rows}
        ),
    }


def report(root):
    development, held_out = cohorts(root)
    axis = select_axis(development)
    replays = [
        (wearer, track["span"], support)
        for wearer, track in held_out.items()
        for support in motion_blocks(track, axis)
    ]
    return clean(
        {
            "source": DATASET,
            "selected_axle_degrees_from_front_to_back": AXLES[axis],
            "held_out_people": len({wearer for wearer, _, _ in replays}),
            "motion_blocks": len(replays),
            "reversal_mm": REVERSAL_MM,
            "change_threshold_mm": CHANGE_THRESHOLD_MM,
            "configurations": [evaluate(c, replays) for c in CONFIGURATIONS],
        }
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        print(json.dumps(report(args.data), indent=2, allow_nan=False))
