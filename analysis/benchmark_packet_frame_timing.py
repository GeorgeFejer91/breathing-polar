# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare three publication clocks for the same causal 30 ms Polar readout."""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import BASE, read_pilots, summarize, uncued_pace
from benchmark_linkage_packets import NS, simulated_packets
from benchmark_packet_coupling import levels as vibration_levels
from benchmark_pilot_packet_updates import VIBRATION, native_packets
from benchmark_standing_chest_depth import DATASET, DT, clean, previous_sample
from benchmark_straight_back_packets import (
    ANCHORS,
    ARRIVAL,
    PACKET_SAMPLES,
    STANDING_ARRIVAL,
    box,
    delivery_clock,
    modeled_travel,
    reversals,
    standing_scores,
    standing_waves,
)
from benchmark_straight_back_reversals import motion_blocks
from benchmark_straight_back_support import AXLES, DRIVE, cohorts, select_axis
from check_polar_linkage import level_to_mm
from polar_packet_readout import Packet, PacketReadout
from polar_vibration import REPLAY_RECIPE
from reconstruct_pilot_feedback import ROOT
from threadpoolctl import threadpool_limits

DISPLAY_HZ = 60
SIM_RATE = 200
MODES = ("10 Hz", "50 Hz", "next frame")
STANDING_MODES = (
    "optical width",
    *(f"{SIM_RATE} Hz {s} {m}" for s in STANDING_ARRIVAL for m in MODES),
)


def inference_times(frames, frequency):
    """Use a free-running timer half a period after the common start."""
    if frequency is None:
        return frames
    duration = frames[-1] - frames[0]
    return frames[0] + np.arange(0.5, duration * frequency + 1e-8) / frequency


def display_trace(calibration, rate, sensor_ns, receipts, packets, frames, frequency):
    """Only a complete packet available by inference can reach a later frame."""
    reader = PacketReadout(calibration, rate, lead=False, short=True)
    ticks = inference_times(frames, frequency)
    emitted = np.full(len(ticks), np.nan)
    index = 0
    for row, tick in enumerate(ticks):
        while index < len(receipts) and receipts[index] <= tick:
            reader.observe_packet(
                Packet(int(sensor_ns[index]), receipts[index], packets[index])
            )
            index += 1
        value = reader.step(tick)
        if value is not None:
            emitted[row] = value
    return (
        previous_sample(ticks, emitted, frames)
        if len(ticks)
        else np.full(len(frames), np.nan)
    )


def displays(calibration, rate, sensor_ns, receipts, packets, frames):
    return np.column_stack(
        [
            display_trace(calibration, rate, sensor_ns, receipts, packets, frames, hz)
            for hz in (10, 50, None)
        ]
    )


def observe_travel(apparent, anchors, rate, phase, schedule, transition=None):
    calibration, endpoints, packets = simulated_packets(
        np.repeat(apparent, 2), anchors, rate, PACKET_SAMPLES, phase
    )
    frames = np.arange(round(len(apparent) * DT * DISPLAY_HZ)) / DISPLAY_HZ
    keep, receipts = delivery_clock(endpoints, schedule, transition)
    visible = np.isfinite(packets).all(axis=(1, 2))
    levels = displays(
        calibration,
        rate,
        endpoints[keep & visible] + NS,
        receipts[visible[keep]],
        packets[keep & visible],
        frames,
    )
    return frames, DRIVE.distance(level_to_mm(levels, anchors))


def observe(displacement, support, rate, phase, schedule, transition):
    return observe_travel(
        modeled_travel(displacement, support),
        ANCHORS,
        rate,
        phase,
        schedule,
        transition,
    )


def compare_standing(people, axis):
    waves = partial(
        standing_waves,
        observe=observe_travel,
        rates=(SIM_RATE,),
        label_outputs=lambda rows: dict(zip(MODES, rows.T, strict=True)),
    )
    return standing_scores(people, axis, build_waves=waves, modes=STANDING_MODES)


def pilot_scores(data, replay):
    names = (BASE, VIBRATION, *MODES)

    def build(streams, timeline, parent, tracker, settings):
        calibration, rate, sensor, receipts, packets = native_packets(
            streams, timeline, tracker
        )
        clock = timeline.clock
        frames = (
            clock[0]
            + np.arange(round((clock[-1] - clock[0]) * DISPLAY_HZ) + 1) / DISPLAY_HZ
        )
        visual = displays(calibration, rate, sensor, receipts, packets, frames)
        shown = np.column_stack(
            [previous_sample(frames, values, clock) for values in visual.T]
        )
        shown[~np.isfinite(parent)] = np.nan
        vibration = vibration_levels(
            timeline,
            streams,
            parent,
            settings,
            tilt_training=True,
            recipe=REPLAY_RECIPE,
        )
        return np.column_stack((vibration, settings["gain"] * shown))

    pilots = read_pilots(data, replay, build, chronological=True)
    scores, rests = summarize(pilots, development=False, names=names)
    for column, name in enumerate(names):
        scores[name]["uncued_pace"] = uncued_pace(rests, column)
    return {
        "paced_trials": sum(repeat >= 5 for paced, _ in pilots for repeat, _ in paced),
        "readouts": scores,
    }


def scheduling_delay():
    """Uniform arrival phases over one second, independent of any signal."""
    received = (0.5 + np.arange(6000)) / 6000
    frames = np.arange(70) / DISPLAY_HZ
    delays = {}
    for name, hz in zip(MODES, (10, 50, None), strict=True):
        ticks = inference_times(frames, hz)
        computed = ticks[np.searchsorted(ticks, received)]
        shown = frames[np.searchsorted(frames, computed)]
        delays[name] = dict(
            zip(
                ("median_ms", "p95_ms"),
                (1000 * np.quantile(shown - received, [0.50, 0.95])).tolist(),
                strict=True,
            )
        )
    return delays


def report(optics, data, replay):
    development, held_out = cohorts(optics)
    axis = select_axis(development)
    blocks = [
        block for track in held_out.values() for block in motion_blocks(track, axis)
    ]
    return clean(
        {
            "source": DATASET,
            "axle_degrees_from_front_to_back": AXLES[axis],
            "scheduling_delay": scheduling_delay(),
            "standing_held_out": compare_standing(held_out, axis),
            "reversal_simulation": {
                schedule: reversals(
                    blocks,
                    SIM_RATE,
                    schedule,
                    observe=observe,
                    names=MODES,
                    update_hz=DISPLAY_HZ,
                )
                for schedule in ARRIVAL
            },
            "box_simulation": {
                schedule: box(SIM_RATE, schedule, observe=observe, names=MODES)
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
