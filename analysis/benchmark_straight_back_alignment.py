# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Measure combined axle alignment, tilt transfer and play in the straight back strap model."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_circumference_linkage import ROTOR_RADIUS_MM
from benchmark_linkage_packets import NS, simulated_packets
from benchmark_optical_linkage import transmitted_travel
from benchmark_standing_chest_depth import DATASET, DT, clean
from benchmark_straight_back_packets import (
    ANCHORS,
    PACKET_SAMPLES,
    TRANSITION,
    UPDATE_HZ,
    delivery_clock,
)
from benchmark_straight_back_reversals import (
    CHANGE_THRESHOLD_MM,
    REVERSAL_MM,
    motion_blocks,
    trial_profiles,
)
from benchmark_straight_back_support import DRIVE, TOLERANCE, cohorts
from check_polar_linkage import level_to_mm
from polar_packet_readout import SHORT_AVERAGE_S
from threadpoolctl import threadpool_limits

RATE = 200
BEARINGS = (0, -7.5, 7.5, -15, 15, -30, 30)
PLAY = (0.05, 0.10, 0.15)
TRANSFER = (*tuple(np.arange(9) / 16), 0.625, 0.75, 0.875, 1.0)
OFFSETS = (0, 7.5, 15, 30)


def direct_readout(apparent_travel, phase):
    """Batch the live last-30-ms readout for uninterrupted 200 Hz packets."""
    per_frame = round(RATE * DT)
    calibration, _, _ = simulated_packets(
        np.zeros(PACKET_SAMPLES), ANCHORS, RATE, PACKET_SAMPLES, 0
    )
    endpoint = np.arange(
        phase + PACKET_SAMPLES - 1,
        apparent_travel.shape[-1] * per_frame,
        PACKET_SAMPLES,
    )
    block_size = round(SHORT_AVERAGE_S * RATE)
    batch = (endpoint[:, None] + np.arange(1 - block_size, 1)) // per_frame
    angle = apparent_travel[..., batch] / ROTOR_RADIUS_MM
    x = np.rint(1000 * np.cos(angle)).mean(axis=-1)
    y = np.rint(1000 * np.sin(angle)).mean(axis=-1)
    level = calibration.levels(np.stack((x, y, np.zeros_like(x)), axis=-1))
    position = DRIVE.distance(level_to_mm(level, ANCHORS))
    _, receipts = delivery_clock(endpoint * NS // RATE, "jitter", None)
    clock = np.arange(round(apparent_travel.shape[-1] * DT * UPDATE_HZ)) / UPDATE_HZ
    latest = np.searchsorted(receipts, clock, side="right") - 1
    return clock, np.where(latest >= 1, position[..., np.maximum(latest, 0)], np.nan)


def score_perturbation(angles, spans, play, coupling):
    profiles = list(trial_profiles())
    levels, sign = (np.array(values) for values in zip(*(row[:2] for row in profiles)))
    movement, control = (
        np.stack(
            [
                transmitted_travel(DRIVE.position(row[column]), play, relaxation=0)
                for row in profiles
            ]
        )
        for column in (2, 3)
    )
    moved_delta, held_delta, hold_error, hold_range = [], [], [], []
    disturbance = (ROTOR_RADIUS_MM * coupling * angles)[:, None, :]
    for phase in (0, PACKET_SAMPLES // 3, 2 * PACKET_SAMPLES // 3):
        clock, moved = direct_readout(movement[None] + disturbance, phase)
        _, held = direct_readout(control[None] + disturbance, phase)
        before = (clock >= TRANSITION - 1) & (clock < TRANSITION)
        late = clock >= clock[-1] - (1 - 1 / UPDATE_HZ) - 1e-8
        dwell = clock >= TRANSITION
        moved_delta.append(
            sign
            * (
                np.median(moved[..., late], axis=-1)
                - np.median(moved[..., before], axis=-1)
            )
        )
        held_delta.append(
            abs(
                np.median(held[..., late], axis=-1)
                - np.median(held[..., before], axis=-1)
            )
        )
        hold_error.append(
            np.mean(abs(held[..., dwell] - levels[:, None]), axis=-1) / spans[:, None]
        )
        hold_range.append(
            np.ptp(np.quantile(held[..., dwell], [0.05, 0.95], axis=-1), axis=0)
            / spans[:, None]
        )
    intended, false_shift, error, width = (
        np.concatenate(part)
        for part in (moved_delta, held_delta, hold_error, hold_range)
    )
    seen = intended >= CHANGE_THRESHOLD_MM
    false = false_shift >= CHANGE_THRESHOLD_MM
    stable = (error <= TOLERANCE) & (width <= TOLERANCE)
    return {
        "pair_count": intended.size,
        "detected_reversals": int(seen.sum()),
        "false_shifts": int(false.sum()),
        "steady_and_accurate_holds": int(stable.sum()),
        "median_reversal_gain": float(np.median(intended) / REVERSAL_MM),
        "all_passed": bool(np.all(seen & ~false & stable)),
    }


def largest_passing_transfer(rows, bearings):
    largest = None
    for factor in sorted({row["transfer"] for row in rows}):
        passing = {
            row["bearing_deg"]
            for row in rows
            if row["transfer"] == factor and row["all_passed"]
        }
        if not set(bearings) <= passing:
            break
        largest = factor
    return largest


def report(root):
    _, held_out = cohorts(root, axles=BEARINGS)
    spans, blocks = zip(
        *(
            (track["span"], block)
            for track in held_out.values()
            for block in motion_blocks(track, slice(None))
        ),
        strict=True,
    )
    by_bearing = np.asarray(blocks)
    result = {}
    for play in PLAY:
        rows = [
            {
                "bearing_deg": angle,
                "transfer": factor,
                **score_perturbation(
                    by_bearing[:, :, index], np.asarray(spans), play, factor
                ),
            }
            for index, angle in enumerate(BEARINGS)
            for factor in TRANSFER
        ]
        result[str(play)] = {
            "maximum_passing_transfer_by_alignment_deg": {
                str(offset): largest_passing_transfer(
                    rows, [a for a in BEARINGS if abs(a) <= offset]
                )
                for offset in OFFSETS
            },
            "conditions": rows,
        }
    return clean(
        {
            "source": DATASET,
            "held_out_people": len(held_out),
            "motion_blocks": len(blocks),
            "play_mm": result,
        }
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data), indent=2, allow_nan=False))
