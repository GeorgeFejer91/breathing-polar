# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "pyxdf==1.17.5", "pandas==3.0.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///

"""Test paired sample freshness as the two H10 packet boundaries move apart."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_circumference_linkage import ROTOR_RADIUS_MM
from benchmark_linkage_ble import COUNT, RATE, TRIALS, apply_schedule, captures
from benchmark_paired_live_windows import REFERENCE_NS, standing_motion
from benchmark_paired_rotor_geometry import (
    read_three_axes,
    rotate_in_plane,
    setup,
    wide_drum_inputs,
)
from benchmark_paired_support import DISPLAY_HZ
from benchmark_rotor_axis_setup import FULL_HOLDS_S, NOISE_MG, SETUP_TRAVEL
from benchmark_standing_chest_depth import DATASET, DT, clean, previous_sample
from benchmark_straight_back_packets import standing_scores
from benchmark_straight_back_support import AXLES, DRIVE, cohorts, select_axis
from check_polar_linkage import level_to_mm
from polar_packet_readout import Packet
from polar_paired_readout import NS, PairedClock, PairedPacketReadout
from threadpoolctl import threadpool_limits

PHASE_ROWS = (0, 9, 18, 27)
MODES = tuple(f"{round(1000 * rows / RATE)} ms offset" for rows in PHASE_ROWS)


def scheduled_packets(rows, phase, delay, offset_s, role):
    starts = np.arange(phase, len(rows) - COUNT + 1, COUNT)
    stamp = (starts + COUNT - 1) * NS // RATE
    valid, seen = apply_schedule(stamp, delay, offset_s)
    for beginning, endpoint, receipt in zip(
        starts[valid], stamp[valid], seen, strict=True
    ):
        samples = rows[beginning : beginning + COUNT]
        if np.isfinite(samples).all():
            yield (
                receipt,
                role,
                Packet(REFERENCE_NS[role] + int(endpoint), receipt, samples),
            )


def packet_phase_replay(
    travel,
    apparent,
    rotor_phase,
    relative_phase,
    delays,
    offset_s,
    geometry,
    *,
    seed=None,
    offsets_mg=(0, 0),
):
    mount, _, calibration = geometry
    motion = (rotate_in_plane(apparent, travel / ROTOR_RADIUS_MM), apparent @ mount)
    phases = rotor_phase, (rotor_phase + relative_phase) % COUNT
    events = []
    rng = np.random.default_rng(seed)
    for role, (vector, phase, delay, offset) in enumerate(
        zip(motion, phases, delays, offsets_mg, strict=True)
    ):
        native = np.repeat(vector + offset, round(DT * RATE), axis=0)
        if seed is not None:
            native += rng.normal(0, NOISE_MG, native.shape)
        events.extend(scheduled_packets(np.rint(native), phase, delay, offset_s, role))
    events.sort(key=lambda event: event[0])

    readout = PairedPacketReadout(
        calibration, PairedClock(*REFERENCE_NS[:2], 0, 1, 0), RATE, RATE
    )
    time = np.arange(round(len(travel) * DT * DISPLAY_HZ)) / DISPLAY_HZ
    cursor = 0
    for tick in time:
        while cursor < len(events) and events[cursor][0] <= tick:
            _, role, packet = events[cursor]
            cursor += 1
            readout.observe(packet, support=role == 1)
        yield tick, readout


def packet_phase_readout(*args, **kwargs):
    time, levels, ages = [], [], []
    for tick, readout in packet_phase_replay(*args, **kwargs):
        reading = readout.step(tick)
        time.append(tick)
        levels.append(reading.level if reading is not None else np.nan)
        ages.append(tick - reading.sample_time_s if reading is not None else np.nan)
    levels = np.asarray(levels)
    return np.asarray(time), level_to_mm(levels, SETUP_TRAVEL), np.asarray(ages)


def summarize_holds(traces, geometry):
    travel, apparent, _ = wide_drum_inputs()
    result = {}
    for condition, delays in traces.items():
        arrangements = (
            [(None, None)]
            if condition == "ideal"
            else [(delays[0], delays[1]), (delays[1], delays[0])]
        )
        condition_report = result[condition] = {}
        for phase, name in zip(PHASE_ROWS, MODES, strict=True):
            ages, errors = [], []
            total_holds = 0
            complete = 0
            visible = total = 0
            for arrangement in arrangements:
                for seed, (rotor_phase, offset_s) in enumerate(TRIALS, 1):
                    time, position, age = packet_phase_readout(
                        travel,
                        apparent,
                        rotor_phase,
                        phase,
                        arrangement,
                        offset_s,
                        geometry,
                        seed=seed,
                    )
                    for (start, stop), target in zip(
                        FULL_HOLDS_S, (20, -20), strict=True
                    ):
                        inside = (time >= start) & (time < stop)
                        outcome = position[inside]
                        observed = np.isfinite(outcome)
                        total_holds += 1
                        visible += int(observed.sum())
                        total += len(outcome)
                        ages.extend(age[inside][observed])
                        if observed.all():
                            complete += 1
                            late = (time >= start + 1) & inside
                            errors.extend(abs(position[late] - target))
            condition_report[name] = {
                "holds": total_holds,
                "complete_holds": complete,
                "hold_tick_coverage": visible / total,
                "median_sample_age_ms": float(1000 * np.median(ages)) if ages else None,
                "p95_sample_age_ms": float(1000 * np.quantile(ages, 0.95))
                if ages
                else None,
                "p95_settled_hold_error_mm": float(np.quantile(errors, 0.95))
                if errors
                else None,
            }
    return result


def standing_waves(
    time, width, body, _anchors, phase, *, axis, geometry, quiet, phases=PHASE_ROWS
):
    travel, apparent = standing_motion(width, body, axis)
    index = phase // (COUNT // 3)
    rotor_phase, offset_s = TRIALS[index]
    delays = quiet if index % 2 == 0 else quiet[::-1]
    waves = {"optical width": width}
    for relative in phases:
        name = MODES[PHASE_ROWS.index(relative)]
        ticks, levels, _ = packet_phase_readout(
            travel, apparent, rotor_phase, relative, delays, offset_s, geometry
        )
        waves[name] = previous_sample(ticks, DRIVE.distance(levels), np.round(time, 9))
    return waves


def report(optics, chamber):
    traces, captures_report = captures(chamber)
    development, held_out = cohorts(optics, track_reader=read_three_axes)
    axis = select_axis(development, columns=slice(len(AXLES)))
    geometry = setup(20)

    def waves(*args):
        return standing_waves(
            *args, axis=axis, geometry=geometry, quiet=traces["quiet"]
        )

    return clean(
        {
            "standing_source": DATASET,
            "chamber_source": "https://doi.org/10.5281/zenodo.23750299",
            "capture_summary": captures_report,
            "axle_degrees_from_front_to_back": AXLES[axis],
            "held_out_quiet": standing_scores(
                held_out,
                axis,
                build_waves=waves,
                modes=("optical width", *MODES),
                setup_transfer=0,
                motion_columns=slice(len(AXLES), None),
            ),
            "holds": summarize_holds(traces, geometry),
        }
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--optics", type=Path, required=True)
    cli.add_argument("--chamber", type=Path, required=True)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        print(json.dumps(report(args.optics, args.chamber), indent=2, allow_nan=False))
