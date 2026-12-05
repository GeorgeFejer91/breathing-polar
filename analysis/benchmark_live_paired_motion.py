# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0"]
# ///

"""Compare the live paired readout and the same rotor alone on imposed motion."""

import json

import numpy as np
from polar_packet_readout import Packet, PacketReadout
from polar_paired_readout import (
    NS,
    ROTOR_COMPARISON_SOURCES,
    PairedClock,
    PairedPacketReadout,
)
from polar_paired_rotor import PairedRotorCalibration
from polar_voluntary_tracker import ThreeLevelCalibration
from score_wearer_control import (
    cycle_depth_agreement,
    cycle_intervals,
    cycle_score,
    waveform,
)

RATE = 200
OUTPUT_HZ = 50
ROTOR_NS = 736_800_000 * NS
SUPPORT_NS = 600_000_000 * NS
START_S = 100.0
RATIO = 1 / 1.000375
PHASE = 0.0025
KNOTS = np.array(
    [0, 3, 5, 9, 11, 15, 16, 17.5, 19.5, 22.5, 25, 30, 34, 36, 39, 43, 48, 52]
)
LEVELS = np.array(
    [
        0,
        0,
        1.8,
        1.8,
        -0.7,
        -0.7,
        0.8,
        -0.3,
        1.1,
        -0.4,
        1.6,
        -0.5,
        0.6,
        -0.25,
        1.3,
        -0.45,
        1.45,
        -0.45,
    ]
)


def gravity(angle):
    return 1000 * np.column_stack((np.sin(angle), np.zeros_like(angle), np.cos(angle)))


def events():
    """Deliver separate quantized 36-sample packets with unequal phase and delay."""
    for support in (False, True):
        ratio = RATIO if support else 1.0
        phase = PHASE if support else 0
        reference = SUPPORT_NS if support else ROTOR_NS
        for i in range(291):
            end = (i + 1) * 0.18 - 0.005
            physical = (end - np.arange(35, -1, -1) / RATE) * ratio + phase
            expected = np.interp(physical, KNOTS, LEVELS)
            tilt = 0.137 * np.sin(2 * np.pi * 0.41 * physical)
            angle = tilt if support else tilt + 0.2 * (expected - 0.5)
            delay_s = (0.025, 0.085, 0.055, 0.040)[(i + 2 * support) % 4]
            seen = START_S + physical[-1] + delay_s
            yield (
                seen,
                support,
                Packet(reference + round(end * NS), seen, np.rint(gravity(angle))),
            )


def report():
    rotor = ThreeLevelCalibration.fit(
        *(np.tile(gravity(np.array([angle])), (36, 1)) for angle in (-0.1, 0, 0.1))
    )
    calibration = PairedRotorCalibration(rotor, np.eye(3))
    clock = PairedClock(ROTOR_NS, SUPPORT_NS, PHASE, RATIO, START_S)
    state = PairedPacketReadout(calibration, clock, RATE, RATE)
    single = PacketReadout(rotor, RATE, lead=False, terminal_average_s=0.03)
    schedule = sorted(events(), key=lambda event: event[0])

    time = np.arange(0, KNOTS[-1], 1 / OUTPUT_HZ)
    reference = np.interp(time, KNOTS, LEVELS)
    outputs = {name: [] for name in ("pair", "rotor_only", *ROTOR_COMPARISON_SOURCES)}
    cursor = 0
    for tick in START_S + time:
        while cursor < len(schedule) and schedule[cursor][0] <= tick:
            _, support, packet = schedule[cursor]
            state.observe(packet, support=support)
            if not support:
                single.observe_packet(packet)
            cursor += 1
        result, rotor_levels = state.with_rotor_comparisons(tick)
        outputs["pair"].append(result.level if result is not None else np.nan)
        outputs["rotor_only"].append(single.step(tick))
        for name, value in zip(ROTOR_COMPARISON_SOURCES, rotor_levels, strict=True):
            outputs[name].append(value)

    result = {}
    hold = ((time >= 5.5) & (time < 9)) | ((time >= 11.5) & (time < 15))
    for name, raw in outputs.items():
        estimate = np.array(raw, dtype=float)
        result[name] = {
            **waveform(reference, estimate),
            **cycle_score(time, reference, estimate, 0.5, max_gap=0.03),
            "hold_rmse": float(
                np.sqrt(np.mean((estimate[hold] - reference[hold]) ** 2))
            ),
        }
    comparison = ("pair", *ROTOR_COMPARISON_SOURCES)
    common = np.isfinite([outputs[name] for name in comparison]).all(axis=0)
    cycles = cycle_intervals(time, reference, 0.5, 0.03)
    result["common_rotor_waveforms"] = {}
    for name in comparison:
        estimate = np.where(common, outputs[name], np.nan)
        result["common_rotor_waveforms"][name] = {
            **waveform(reference, estimate),
            **cycle_score(time, reference, estimate, 0.5, max_gap=0.03),
            "cycle_depth": cycle_depth_agreement(reference, estimate, cycles, 0.5),
        }
    return result


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
