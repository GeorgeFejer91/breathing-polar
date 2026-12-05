# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "pyxdf==1.17.5", "pandas==3.0.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///

"""Test live co-timed Polar readouts on standing motion and imposed holds."""

import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np
from benchmark_circumference_linkage import ROTOR_RADIUS_MM
from benchmark_paired_rotor_geometry import (
    read_three_axes,
    rotate_in_plane,
    setup,
    wide_drum_inputs,
)
from benchmark_paired_support import DELAY, DISPLAY_HZ, RATE, SUPPORT_OFFSETS
from benchmark_rotor_axis_setup import NOISE_MG, SETUP_TRAVEL, score
from benchmark_standing_chest_depth import DATASET, DT, clean, previous_sample
from benchmark_straight_back_packets import (
    PACKET_SAMPLES,
    STANDING_ARRIVAL,
    modeled_travel,
    standing_scores,
)
from benchmark_straight_back_support import AXLES, DRIVE, cohorts, select_axis
from check_polar_linkage import level_to_mm
from polar_packet_readout import Packet, PacketReadout
from polar_paired_readout import (
    NS,
    PAIRED_WINDOW_MS,
    ROTOR_COMPARISON_SOURCES,
    PairedClock,
    PairedPacketReadout,
)
from threadpoolctl import threadpool_limits

LEADS_MS = (60, 120)
WINDOW_MODES = tuple(f"pair {ms} ms" for ms in PAIRED_WINDOW_MS)
LEAD_MODES = tuple(f"pair 30 ms with {ms} ms lead" for ms in LEADS_MS)
MODES = ("single quarter tilt", *WINDOW_MODES, *LEAD_MODES, *ROTOR_COMPARISON_SOURCES)
STANDING_MODES = (
    "optical width",
    *(f"{arrival} {name}" for arrival in STANDING_ARRIVAL for name in MODES),
)
REFERENCE_NS = (736_800_000 * NS, 600_000_000 * NS, 736_800_000 * NS)


def packet_events(rows, start, schedule, mode):
    """Make complete native packets with capture times kept separate from release."""
    starts = np.arange(start, len(rows) - PACKET_SAMPLES + 1, PACKET_SAMPLES)
    for i, first in enumerate(starts):
        readings = rows[first : first + PACKET_SAMPLES]
        if not np.isfinite(readings).all():
            continue
        end = first + PACKET_SAMPLES - 1
        delay = 0 if schedule == "regular" else DELAY[(i + 2 * mode) % len(DELAY)]
        seen = end / RATE + delay
        yield seen, mode, Packet(REFERENCE_NS[mode] + end * NS // RATE, seen, readings)


def trend_velocity(trail):
    """Only advance a change supported by two consecutive observed differences."""
    if len(trail) < 3:
        return 0.0
    time, levels = np.asarray(trail).T
    earlier, later = np.diff(levels) / np.diff(time)
    return (
        float(np.sign(later) * min(abs(earlier), abs(later)))
        if earlier * later > 0
        else 0.0
    )


def motion_packets(
    travel, apparent, phase, arrival, mount, *, differential=0, seed=None
):
    angle = travel / ROTOR_RADIUS_MM
    tilt = np.arctan2(apparent[:, 1], apparent[:, 0])
    disturbance = np.array([0, differential, 0])
    vectors = (
        rotate_in_plane(apparent, angle) + disturbance,
        apparent @ mount,
        rotate_in_plane(apparent, angle - 0.75 * tilt) + disturbance,
    )
    rng = np.random.default_rng(seed)
    phase_offset = SUPPORT_OFFSETS[
        (phase * len(SUPPORT_OFFSETS) // PACKET_SAMPLES) % len(SUPPORT_OFFSETS)
    ]
    phases = (phase, (phase + phase_offset) % PACKET_SAMPLES, phase)
    events = []
    for mode, (vector, start) in enumerate(zip(vectors, phases, strict=True)):
        native = np.repeat(vector, round(DT * RATE), axis=0)
        if seed is not None:
            native += rng.normal(0, NOISE_MG, native.shape)
        events.extend(packet_events(np.rint(native), start, arrival, mode))
    events.sort(key=lambda event: event[0])
    return events


def observe(travel, apparent, phase, arrival, geometry, *, differential=0, seed=None):
    mount, _, calibration = geometry
    events = motion_packets(
        travel, apparent, phase, arrival, mount, differential=differential, seed=seed
    )
    clock = PairedClock(*REFERENCE_NS[:2], 0, 1, 0)
    paired = [
        PairedPacketReadout(calibration, clock, RATE, RATE, window_s=ms / 1000)
        for ms in PAIRED_WINDOW_MS
    ]
    standard = paired[PAIRED_WINDOW_MS.index(30)]
    same = PacketReadout(calibration.rotor, RATE, lead=False, terminal_average_s=0.03)
    time = np.arange(round(len(travel) * DT * DISPLAY_HZ)) / DISPLAY_HZ
    levels = np.full((len(time), len(MODES)), np.nan)
    recent = deque(maxlen=3)
    cursor = 0
    for i, tick in enumerate(time):
        while cursor < len(events) and events[cursor][0] <= tick:
            _, mode, packet = events[cursor]
            if mode == 2:
                same.observe_packet(packet)
            else:
                for readout in paired:
                    readout.observe(packet, support=mode == 1)
            cursor += 1
        levels[i, 0] = same.step(tick)
        reference, levels[i, -len(ROTOR_COMPARISON_SOURCES) :] = (
            standard.with_rotor_comparisons(tick)
        )
        observations = [
            reference if readout is standard else readout.step(tick)
            for readout in paired
        ]
        levels[i, 1 : 1 + len(observations)] = [
            reading.level if reading is not None else np.nan for reading in observations
        ]
        if reference is None:
            recent.clear()
            continue
        if not recent or reference.sample_time_s > recent[-1][0]:
            recent.append((reference.sample_time_s, reference.level))
        velocity = trend_velocity(recent)
        for column, lead in enumerate(LEADS_MS, 1 + len(observations)):
            levels[i, column] = reference.level + lead / 1000 * velocity
    return time, level_to_mm(levels, SETUP_TRAVEL)


def standing_motion(width, body, axis):
    up, left, front = body.T
    bearing = np.deg2rad(AXLES[axis])
    c, s = np.cos(bearing), np.sin(bearing)
    apparent = 1000 * np.column_stack((up, c * left - s * front, c * front + s * left))
    travel = modeled_travel(width, np.zeros(len(width)), tilt_transfer=0)
    return travel, apparent


def standing_waves(time, width, body, _anchors, phase, *, axis, geometry):
    travel, apparent = standing_motion(width, body, axis)
    waves = {"optical width": width}
    for arrival in STANDING_ARRIVAL:
        ticks, levels = observe(travel, apparent, phase, arrival, geometry)
        for name, values in zip(MODES, levels.T, strict=True):
            waves[f"{arrival} {name}"] = previous_sample(
                ticks, DRIVE.distance(values), np.round(time, 9)
            )
    return waves


def holds(geometry):
    travel, apparent, _ = wide_drum_inputs()
    result = {}
    for label, differential in (
        ("shared motion and noise", 0),
        ("30 mg rotor disturbance and noise", 30),
    ):
        repeats = {name: [] for name in MODES}
        for seed, phase in enumerate((0, 12, 24), 1):
            time, values = observe(
                travel,
                apparent,
                phase,
                "jitter",
                geometry,
                differential=differential,
                seed=seed,
            )
            for name, row in zip(MODES, values.T, strict=True):
                repeats[name].append(score(time, row))
        result[label] = {
            name: {key: float(np.median([row[key] for row in rows])) for key in rows[0]}
            for name, rows in repeats.items()
        }
    return result


def report(optics):
    development, held_out = cohorts(optics, track_reader=read_three_axes)
    axis = select_axis(development, columns=slice(len(AXLES)))
    geometry = setup(20)

    def waves(*args):
        return standing_waves(*args, axis=axis, geometry=geometry)

    def scored(people):
        return standing_scores(
            people,
            axis,
            build_waves=waves,
            modes=STANDING_MODES,
            setup_transfer=0,
            motion_columns=slice(len(AXLES), None),
        )

    training = scored(development)
    selected = max(
        (*WINDOW_MODES, *LEAD_MODES),
        key=lambda name: min(
            training["readouts"][f"{arrival} {name}"]["control_score"]
            for arrival in STANDING_ARRIVAL
        ),
    )
    return clean(
        {
            "source": DATASET,
            "axle_degrees_from_front_to_back": AXLES[axis],
            "selected_pair_on_development": selected,
            "development": training,
            "held_out": scored(held_out),
            "holds": holds(geometry),
        }
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--optics", type=Path, required=True)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        print(json.dumps(report(args.optics), indent=2, allow_nan=False))
