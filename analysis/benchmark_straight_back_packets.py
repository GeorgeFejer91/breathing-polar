# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Replay the straight back strap through live Polar readouts during packet delays and loss."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_circumference_linkage import ROTOR_RADIUS_MM
from benchmark_linkage_packets import NS, READOUTS, replay_packets, simulated_packets
from benchmark_optical_linkage import transmitted_travel
from benchmark_standing_chest_depth import DATASET, DT, clean
from benchmark_straight_back_reversals import (
    CHANGE_THRESHOLD_MM,
    HOLD_TICKS,
    PREPARE_TICKS,
    motion_blocks,
    trial_profiles,
)
from benchmark_straight_back_support import AXLES, DRIVE, cohorts, select_axis
from check_polar_linkage import level_to_mm
from threadpoolctl import threadpool_limits

ARRIVAL = ("regular", "jitter", "loss")
RATES = (100, 200)
PACKET_SAMPLES = 36
UPDATE_HZ = 10
TRANSITION = (PREPARE_TICKS + HOLD_TICKS) * DT
ANCHORS = DRIVE.position(np.array([-4.0, 0, 4.0]))
PLAY_MM = 0.10
SUPPORT_TRANSFER = 0.25


def delivery_clock(endpoints, schedule, transition):
    clock = endpoints / NS
    kept = np.ones(len(clock), dtype=bool)
    if schedule == "regular":
        return kept, clock
    # Repeat delays shorter than the minimum interval so arrivals remain ordered.
    delays = np.resize([0.02, 0.07, 0.16, 0.06, 0.03], len(clock))
    if schedule == "loss":
        kept = (clock < transition - 0.1) | (clock >= transition + 0.85)
    return kept, (clock + delays)[kept]


def measure(displacement, support, rate, phase, schedule, transition):
    travel = transmitted_travel(DRIVE.position(displacement), PLAY_MM, relaxation=0)
    apparent_travel = travel + ROTOR_RADIUS_MM * SUPPORT_TRANSFER * support
    # Reuse the most recent 50 Hz input to construct the 100 Hz model source.
    calibration, t, packets = simulated_packets(
        np.repeat(apparent_travel, 2), ANCHORS, rate, PACKET_SAMPLES, phase
    )
    clock = np.arange(round(len(displacement) * DT * UPDATE_HZ)) / UPDATE_HZ
    keep, receipts = delivery_clock(t, schedule, transition)
    levels = replay_packets(
        calibration, rate, t[keep] + NS, receipts, packets[keep], clock
    )
    return clock, DRIVE.distance(level_to_mm(levels, ANCHORS))


def score_transport(clock, moved, held, direction):
    before = (clock >= TRANSITION - 1) & (clock < TRANSITION)
    after = clock >= clock[-1] - (1 - 1 / UPDATE_HZ) - 1e-8
    first_two = (clock >= TRANSITION) & (clock < TRANSITION + 2)
    # No interpolation over missing values. Report the first three consecutive
    # display updates on the correct side of the change threshold.
    moved_delta = direction * (moved - np.median(moved[before]))
    held_delta = held - np.median(held[before])
    crosses = (clock >= TRANSITION) & (moved_delta >= CHANGE_THRESHOLD_MM)
    stable = np.flatnonzero(crosses[:-2] & crosses[1:-1] & crosses[2:])
    response = float(clock[stable[0] + 2] - TRANSITION) if stable.size else None
    false_early = False
    first_second = (clock >= TRANSITION) & (clock <= TRANSITION + 1)
    for sign in (-1, 1):
        false_crosses = sign * held_delta[first_second] >= CHANGE_THRESHOLD_MM
        false_early |= bool(
            np.any(false_crosses[:-2] & false_crosses[1:-1] & false_crosses[2:])
        )
    return {
        "response_s": response,
        "available_first_2s": float(np.isfinite(moved[first_two]).mean()),
        "seen": np.median(moved_delta[after]) >= CHANGE_THRESHOLD_MM,
        "early": response is not None and response <= 1,
        "false_early": false_early,
        "false_step": abs(np.median(held_delta[after])) >= CHANGE_THRESHOLD_MM,
    }


def reversals(blocks, rate, schedule):
    rows = {name: [] for name in READOUTS}
    for index, support in enumerate(blocks):
        phase = index % 3 * (PACKET_SAMPLES // 3)
        for _, direction, moved, held in trial_profiles():
            clock, moved_output = measure(
                moved, support, rate, phase, schedule, TRANSITION
            )
            _, held_output = measure(held, support, rate, phase, schedule, TRANSITION)
            for name, a, b in zip(READOUTS, moved_output.T, held_output.T, strict=True):
                rows[name].append(score_transport(clock, a, b, direction))
    summary = {}
    for name, scores in rows.items():
        responses = [r["response_s"] for r in scores if r["response_s"] is not None]
        summary[name] = {
            "reversals": len(scores),
            "settled_steps": sum(r["seen"] for r in scores),
            "responses_by_1s": sum(r["early"] for r in scores),
            "false_responses_by_1s": sum(r["false_early"] for r in scores),
            "false_settled_steps": sum(r["false_step"] for r in scores),
            "median_response_s": float(np.median(responses)) if responses else None,
            "mean_availability_first_2s": float(
                np.mean([r["available_first_2s"] for r in scores])
            ),
        }
    return summary


def box(rate, schedule):
    clock = np.arange(0, 18, DT)
    # A two-second lead-in followed by a four-second rise, hold, fall and hold.
    path = np.interp(clock, [0, 2, 6, 10, 14, 18], [-12, -12, 12, 12, -12, -12])
    holds = []
    for begin, height in ((6, 12), (14, -12)):
        counts = {name: [] for name in READOUTS}
        for phase in (0, PACKET_SAMPLES // 3, 2 * PACKET_SAMPLES // 3):
            t, outputs = measure(
                path, np.zeros_like(path), rate, phase, schedule, begin
            )
            for name, output in zip(READOUTS, outputs.T, strict=True):
                entry = output[(t >= begin) & (t < begin + 2)]
                tail = output[(t >= begin + 2) & (t < begin + 4)]
                counts[name].append(
                    (
                        int(np.count_nonzero(~np.isfinite(entry))),
                        np.max(abs(tail - height)),
                        np.ptp(tail),
                    )
                )
        readouts = {}
        for name, scores in counts.items():
            missing, error, movement = np.asarray(scores).T
            readouts[name] = {
                "missing_first_2s_ticks": [int(min(missing)), int(max(missing))],
                "worst_last_2s_error_mm": float(max(error)),
                "worst_last_2s_range_mm": float(max(movement)),
            }
        holds.append({"command_mm": height, "readouts": readouts})
    return holds


def report(root):
    development, held_out = cohorts(root)
    axis = select_axis(development)
    blocks = [
        block for track in held_out.values() for block in motion_blocks(track, axis)
    ]
    if not blocks:
        raise ValueError("No complete eight-second standing motion blocks")
    return clean(
        {
            "source": DATASET,
            "motion_blocks": len(blocks),
            "held_out_people": len(held_out),
            "axle_degrees_from_front_to_back": AXLES[axis],
            "packets": {
                str(rate): {
                    schedule: {
                        "reversals": reversals(blocks, rate, schedule),
                        "box": box(rate, schedule),
                    }
                    for schedule in ARRIVAL
                }
                for rate in RATES
            },
        }
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        print(json.dumps(report(args.data), indent=2, allow_nan=False))
