# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Test a fixed correction using agreement within and between completed notifications."""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import BASE, read_pilots, summarize, uncued_pace
from benchmark_linkage_packets import NS, READOUTS, replay_packets
from benchmark_packet_coupling import levels as vibration_levels
from benchmark_pilot_packet_updates import VIBRATION, native_packets
from benchmark_standing_chest_depth import DATASET, clean, previous_sample
from benchmark_straight_back_packets import (
    ARRIVAL,
    STANDING_ARRIVAL,
    box,
    measure,
    measure_travel,
    reversals,
    standing_scores,
    standing_waves,
)
from benchmark_straight_back_reversals import motion_blocks
from benchmark_straight_back_support import AXLES, cohorts, select_axis
from polar_packet_readout import SHORT_AVERAGE_S
from polar_vibration import REPLAY_RECIPE
from reconstruct_pilot_feedback import ROOT
from threadpoolctl import threadpool_limits

RATE = 200
LOOKBACK_MS = 90
LEADS_MS = (60, 100, 150)
LIMIT = 0.125
METHODS = (*READOUTS, *(f"confirmed {ms} ms" for ms in LEADS_MS))
COMPARISONS = (
    "optical width",
    *(f"{RATE} Hz {s} {m}" for s in STANDING_ARRIVAL for m in METHODS),
)


def packet_speeds(calibration, rate, sensor_ns, packets, lookback_ms):
    """Use the smaller speed only when two estimates of movement agree."""
    speeds = np.zeros(len(packets))
    if len(packets) < 2:
        return speeds
    recent = max(1, round(SHORT_AVERAGE_S * rate))
    lookback = round(lookback_ms * rate / 1000)
    last = calibration.levels(packets[:, -recent:].mean(axis=1))
    earlier = calibration.levels(
        packets[:, -lookback : -lookback + recent].mean(axis=1)
    )
    local = (last[1:] - earlier[1:]) / ((lookback - recent) / rate)
    elapsed = np.diff(sensor_ns) / NS
    expected = packets.shape[1] / rate
    with np.errstate(divide="ignore", invalid="ignore"):
        between = np.diff(last) / elapsed
    adjacent = (elapsed > 0) & (
        abs(elapsed - expected) <= max(2 / rate, expected * 0.1)
    )
    same_direction = (np.sign(local) == np.sign(between)) & np.isfinite(between)
    speeds[1:] = np.where(
        adjacent & same_direction,
        np.copysign(np.minimum(abs(local), abs(between)), local),
        0,
    )
    return speeds


def replay_confirmed_motion(calibration, rate, sensor_ns, receipts, packets, ticks):
    live = replay_packets(calibration, rate, sensor_ns, receipts, packets, ticks)
    speeds = packet_speeds(calibration, rate, sensor_ns, packets, LOOKBACK_MS)
    # The native readout owns validity, including cadence resets and the stale timeout.
    applied = (
        previous_sample(receipts, speeds, ticks)
        if len(speeds)
        else np.full(len(ticks), np.nan)
    )
    short = live[:, READOUTS.index("last 30 ms")]
    return np.column_stack(
        (
            live,
            *(short + np.clip(applied * (ms / 1000), -LIMIT, LIMIT) for ms in LEADS_MS),
        )
    )


def compare_standing(people, axis):
    build = partial(
        standing_waves,
        observe=partial(measure_travel, replay=replay_confirmed_motion),
        label_outputs=lambda outputs: dict(zip(METHODS, outputs.T, strict=True)),
        rates=(RATE,),
    )
    return standing_scores(people, axis, build_waves=build, modes=COMPARISONS)


def select_development_method(readouts):
    return max(
        METHODS,
        key=lambda method: min(
            readouts[f"{RATE} Hz {schedule} {method}"]["control_score"]
            for schedule in STANDING_ARRIVAL
        ),
    )


def pilot_scores(data, replay):
    names = (BASE, VIBRATION, *METHODS)

    def build(streams, timeline, parent, tracker, settings):
        calibration, rate, sensor, receipts, packets = native_packets(
            streams, timeline, tracker
        )
        clock = timeline.clock
        ticks = clock[0] + np.arange(0.05, 0.1 * len(clock), 0.1)
        emitted = replay_confirmed_motion(
            calibration, rate, sensor, receipts, packets, ticks
        )
        last_index = np.searchsorted(ticks, clock, side="right") - 1
        output = emitted[np.maximum(last_index, 0)] * settings["gain"]
        output[(last_index < 0) | ~np.isfinite(parent)] = np.nan
        vibration = vibration_levels(
            timeline,
            streams,
            parent,
            settings,
            tilt_training=True,
            recipe=REPLAY_RECIPE,
        )
        return np.column_stack((vibration, output))

    pilots = read_pilots(data, replay, build, chronological=True)
    scores, rests = summarize(pilots, development=False, names=names)
    for column, name in enumerate(names):
        scores[name]["uncued_pace"] = uncued_pace(rests, column)
    return {
        "paced_trials": sum(repeat >= 5 for paced, _ in pilots for repeat, _ in paced),
        "readouts": scores,
    }


def report(optics, data, replay):
    development, held_out = cohorts(optics)
    axis = select_axis(development)
    train = compare_standing(development, axis)
    selected = select_development_method(train["readouts"])
    validation = compare_standing(held_out, axis)
    observe = partial(measure, replay=replay_confirmed_motion)
    blocks = [
        block for track in held_out.values() for block in motion_blocks(track, axis)
    ]
    return clean(
        {
            "optical_source": DATASET,
            "axle_degrees_from_front_to_back": AXLES[axis],
            "standing_development_winner": selected,
            "standing_development": train,
            "standing_held_out": validation,
            "prospective_mount_reversal_simulation": {
                schedule: reversals(
                    blocks, RATE, schedule, observe=observe, names=METHODS
                )
                for schedule in ARRIVAL
            },
            "box_simulation": {
                schedule: box(RATE, schedule, observe=observe, names=METHODS)
                for schedule in ARRIVAL
            },
            "recorded_pilots": pilot_scores(data, replay),
        }
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--optics", type=Path, required=True)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        print(
            json.dumps(
                report(args.optics, args.data, args.replay), indent=2, allow_nan=False
            )
        )
