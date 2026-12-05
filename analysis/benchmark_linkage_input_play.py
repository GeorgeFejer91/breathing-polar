# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0"]
# ///
"""Measure play in each tape feed before their motion is combined."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_circumference_linkage import (
    SETUP_S,
    STYLES,
    load_trials,
    median_or_none,
    rotor_readout,
)
from benchmark_linkage_headroom import (
    CHEST_WEIGHT,
    Drive,
    feedback_scores,
    motion_limits,
    range_result,
    setup_drive,
)
from benchmark_optical_linkage import transmitted_travel

WEIGHTS = np.array([CHEST_WEIGHT, 1 - CHEST_WEIGHT])
RATIOS = (2, 3, 4)
CASES = (
    (0, 0, 0),
    (0, 0, 0.10),
    (0.10, 0.10, 0.10),
    (0.10, 0.10, 0.05),
    (0.25, 0.10, 0.05),
    (0.10, 0.25, 0.05),
    (0.05, 0.05, 0.04),
    (0.05, 0.05, 0.03),
)
PACKET_ROWS = 18  # 100 Hz source, read at the end of each 180 ms packet.
REVERSAL_MM = 0.48
CHANGE_MM = REVERSAL_MM / 2
WARMUP = 4
PATHS = {
    "both": (1, 1),
    "chest only": (4, 0),
    "waist only": (0, 4 / 3),
    "exchange": (3, -1),
}


def feed(tapes, play):
    measured = [
        transmitted_travel(axis, gap, relaxation=0)
        for axis, gap in zip(np.asarray(tapes).T, play, strict=True)
    ]
    return WEIGHTS @ measured


def reversal_loss_bound(ratio, input_play, carriage_play):
    """Maximum loss in weighted tape mm across two endpoints of a linear drive."""
    return float(WEIGHTS @ input_play + ratio * carriage_play)


def bench_case(drive, input_play, carriage_play, height, direction, path, *, phase=0):
    time = np.arange(840) / 100
    prepared = np.interp(
        time, [0, 1, 2], [height - direction * 2, height - direction * 2, height]
    )
    step = np.interp(time, [0, WARMUP, WARMUP + 0.4], [0, 0, -direction * REVERSAL_MM])
    tapes = prepared[:, None] + step[:, None] * path
    travel = transmitted_travel(
        drive.position(feed(tapes, input_play)), carriage_play, relaxation=0
    )
    readout = rotor_readout(travel[phase:], 0, PACKET_ROWS, 0)
    display = drive.distance(np.pad(readout, (phase, 0), constant_values=np.nan))
    start = np.median(display[(time >= WARMUP - 1) & (time < WARMUP)])
    after = direction * (start - display[time >= WARMUP])
    # Require at least 0.20 s of continuously detectable movement.
    crossings = np.flatnonzero(
        np.lib.stride_tricks.sliding_window_view(after >= CHANGE_MM, 21).all(axis=1)
    )
    final = display[time >= 7.4]
    desired = float(tapes[-1] @ WEIGHTS)
    return {
        "signed_step_mm": float(direction * (start - np.median(final))),
        "response_s": float((crossings[0] + 20) / 100) if len(crossings) else None,
        "final_hold_drift_mm": float(np.ptp(final)),
        "final_hold_error_mm": float(np.max(abs(final - desired))),
    }


def bench(play):
    *inputs, carriage = play
    result = {}
    for ratio in RATIOS:
        drive = Drive(ratio, ratio, 0, -2.5, 20)
        heights = drive.distance(np.array([-18.5, drive.neutral_mm, 18.5]))
        by_path = {}
        for key, path in PATHS.items():
            rows = [
                bench_case(drive, inputs, carriage, height, sign, path, phase=phase)
                for height, sign, phase in product(heights, (-1, 1), (0, 6, 12))
            ]
            arrivals = [
                row["response_s"] for row in rows if row["response_s"] is not None
            ]
            by_path[key] = {
                "minimum_signed_step_mm": min(row["signed_step_mm"] for row in rows),
                "maximum_absolute_step_mm": max(
                    abs(row["signed_step_mm"]) for row in rows
                ),
                "responses_by_1_s": sum(value <= 1 for value in arrivals),
                "median_response_s": median_or_none(arrivals),
                "maximum_final_hold_drift_mm": max(
                    row["final_hold_drift_mm"] for row in rows
                ),
                "maximum_final_hold_error_mm": max(
                    row["final_hold_error_mm"] for row in rows
                ),
            }
        result[ratio] = {
            "maximum_reversal_loss_bound_mm": reversal_loss_bound(
                ratio, inputs, carriage
            ),
            "paths": by_path,
        }
    return result


def archived_scores(directory):
    groups = {play: [] for play in CASES}
    gears = dict.fromkeys(RATIOS, 0)
    for participant, trials in load_trials(directory):
        if participant % 3 == 0:
            continue  # Keep the original weight-selection participants out of the replay.
        early = trials["norm"][0] < SETUP_S
        tapes = {
            style: np.column_stack((c, w)) for style, (_, c, w, _) in trials.items()
        }
        center = np.median(feed(tapes["norm"], (0, 0))[early])
        raw = {style: rows @ WEIGHTS - center for style, rows in tapes.items()}
        drive = setup_drive(raw["norm"][early], RATIOS, 20, -2.5)
        if drive is None:
            continue
        coverage = range_result(drive, motion_limits(raw["norm"][early], raw.values()))
        if not (coverage["visible_setup"] and coverage["full_range"]):
            continue
        gears[drive.near_reduction] += 1
        for play in CASES:
            *inputs, carriage = play
            measured = {
                style: feed(rows, inputs) - center for style, rows in tapes.items()
            }
            groups[play].append(
                feedback_scores(
                    drive, trials, measured, carriage, packet_samples=PACKET_ROWS
                )
            )
    return gears, groups


def report(directory):
    gears, groups = archived_scores(directory)
    metrics = (
        "median_r",
        "rise_gain",
        "fall_gain",
        "peak_phase_locking",
        "median_peak_delay_s",
    )
    cases = []
    for play, scores in groups.items():
        breathing = {}
        for style in STYLES:
            rows = [
                row[style]
                for row in scores
                if row is not None and row[style]["median_r"] is not None
            ]
            breathing[style] = {
                "people": len(rows),
                **{
                    name: median_or_none(
                        [row[name] for row in rows if row[name] is not None]
                    )
                    for name in metrics
                },
            }
        cases.append(
            {
                "play_mm_chest_waist_carriage": play,
                "breathing": breathing,
                "fixture": bench(play),
            }
        )
    return {"modeled_gear_counts": gears, "cases": cases}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    print(json.dumps(report(cli.parse_args().archive), indent=2, allow_nan=False))
