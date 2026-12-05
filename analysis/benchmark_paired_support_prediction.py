# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "pyxdf==1.17.5", "pandas==3.0.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///

"""Test shorter waits for support samples in paired Polar feedback."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_paired_live_windows import REFERENCE_NS, motion_packets, standing_motion
from benchmark_paired_rotor_geometry import (
    read_three_axes,
    rotate_in_plane,
    setup,
    wide_drum_inputs,
)
from benchmark_paired_support import DISPLAY_HZ, RATE
from benchmark_rotor_axis_setup import FULL_HOLDS_S, SETUP_TRAVEL, positions, score
from benchmark_standing_chest_depth import DATASET, DT, clean, previous_sample
from benchmark_straight_back_packets import STANDING_ARRIVAL, standing_scores
from benchmark_straight_back_support import AXLES, DRIVE, cohorts, select_axis
from check_polar_linkage import level_to_mm
from polar_paired_readout import PairedClock, PairedPacketReadout
from threadpoolctl import threadpool_limits

METHODS = (
    "pair matched",
    "newest rotor alone",
    "hold support 50 ms",
    "hold support 100 ms",
    "linear support 50 ms",
    "linear support 100 ms",
    "checked support 100 ms",
    "checked support with level check",
)
STANDING_MODES = (
    "optical width",
    *(f"{arrival} {name}" for arrival in STANDING_ARRIVAL for name in METHODS),
)
CHECK_TOLERANCE = 0.05


def choose_predictions(candidates, matched):
    if candidates is None:
        return (None,) * (len(METHODS) - 2)
    short = candidates.lag_s <= 0.05
    checked = (
        candidates.held
        if candidates.held_error <= candidates.linear_error
        else candidates.linear
    )
    if min(candidates.held_error, candidates.linear_error) > CHECK_TOLERANCE:
        checked = None
    small_change = (
        checked
        if checked is not None and abs(checked.level - matched) <= CHECK_TOLERANCE
        else None
    )
    return (
        candidates.held if short else None,
        candidates.held,
        candidates.linear if short else None,
        candidates.linear,
        checked,
        small_change,
    )


def observe(
    travel,
    apparent,
    phase,
    arrival,
    geometry,
    *,
    differential=0,
    seed=None,
    support_gap=None,
):
    mount, _, calibration = geometry
    events = motion_packets(
        travel, apparent, phase, arrival, mount, differential=differential, seed=seed
    )
    clock = PairedClock(*REFERENCE_NS[:2], 0, 1, 0)
    live = PairedPacketReadout(calibration, clock, RATE, RATE)
    time = np.arange(round(len(travel) * DT * DISPLAY_HZ)) / DISPLAY_HZ
    levels = np.full((len(time), len(METHODS)), np.nan)
    predicted = np.zeros(levels.shape, dtype=bool)
    cursor = 0
    for row, tick in enumerate(time):
        while cursor < len(events) and events[cursor][0] <= tick:
            seen, mode, packet = events[cursor]
            cursor += 1
            if mode != 2 and not (
                mode == 1 and support_gap and support_gap[0] <= seen < support_gap[1]
            ):
                live.observe(packet, support=mode == 1)
        paired, (_, rotor) = live.with_rotor_comparisons(tick)
        matched = np.nan if paired is None else paired.level
        levels[row, :2] = matched, rotor
        candidates = choose_predictions(
            live.support_predictions(tick, max_lag_s=0.1), matched
        )
        for column, reading in enumerate(candidates, 2):
            predicted[row, column] = reading is not None
            levels[row, column] = matched if reading is None else reading.level
    return time, level_to_mm(levels, SETUP_TRAVEL), predicted


def standing_waves(time, width, body, _anchors, phase, *, axis, geometry):
    travel, apparent = standing_motion(width, body, axis)
    waves = {"optical width": width}
    for arrival in STANDING_ARRIVAL:
        ticks, levels, _ = observe(travel, apparent, phase, arrival, geometry)
        for name, values in zip(METHODS, levels.T, strict=True):
            waves[f"{arrival} {name}"] = previous_sample(
                ticks, DRIVE.distance(values), np.round(time, 9)
            )
    return waves


def holds(geometry):
    travel, apparent, ticks = wide_drum_inputs()
    sudden = tuple(
        rotate_in_plane(
            apparent, np.deg2rad(10) * np.clip((ticks - start) / 0.08, 0, 1)
        )
        for start in (7.25, 7.5, 7.75)
    )
    cases = (
        ("shared movement", (apparent,), 0),
        ("sudden shared tip", sudden, 0),
        ("rotor disturbance", (apparent,), 30),
    )
    result = {}
    for label, vectors, differential in cases:
        rows = {name: [] for name in METHODS}
        scenarios = [(vector, phase) for vector in vectors for phase in (0, 12, 24)]
        for seed, (vector, phase) in enumerate(scenarios, 1):
            time, values, advanced = observe(
                travel,
                vector,
                phase,
                "jitter",
                geometry,
                differential=differential,
                seed=seed,
            )
            steady = np.logical_or.reduce(
                [(time >= start + 1) & (time < end) for start, end in FULL_HOLDS_S]
            )
            for name, levels, used in zip(METHODS, values.T, advanced.T, strict=True):
                rows[name].append(
                    {
                        **score(time, levels),
                        "worst_held_error_mm": float(
                            np.max(abs(levels[steady] - positions(time[steady])))
                        ),
                        "advanced_tick_fraction": float(used[steady].mean()),
                    }
                )
        result[label] = {
            name: {
                **{
                    key: float(np.median([row[key] for row in settings]))
                    for key in settings[0]
                },
                "maximum_error_across_replays_mm": max(
                    row["worst_held_error_mm"] for row in settings
                ),
            }
            for name, settings in rows.items()
        }

    time, levels, advanced = observe(
        travel, apparent, 0, "jitter", geometry, support_gap=(10.0, 11.1)
    )
    gap = (time >= 10.77) & (time < 11.1)
    result["support_absence"] = {
        name: {
            "finite_ticks": int(np.isfinite(values[gap]).sum()),
            "advanced_ticks": int(used[gap].sum()),
        }
        for name, values, used in zip(METHODS, levels.T, advanced.T, strict=True)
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
        METHODS[2:],
        key=lambda name: min(
            training["readouts"][f"{arrival} {name}"]["control_score"]
            for arrival in STANDING_ARRIVAL
        ),
    )
    return clean(
        {
            "source": DATASET,
            "axle_degrees_from_front_to_back": AXLES[axis],
            "selected_on_development": selected,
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
