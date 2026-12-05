# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "pyxdf==1.17.5", "pandas==3.0.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///

"""Advance a paired level only when recent co-timed samples agree on direction."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_linkage_ble import COUNT, RATE, TRIALS, captures
from benchmark_paired_live_windows import standing_motion
from benchmark_paired_packet_phase import packet_phase_replay
from benchmark_paired_rotor_geometry import (
    read_three_axes,
    rotate_in_plane,
    setup,
    wide_drum_inputs,
)
from benchmark_rotor_axis_setup import (
    ADJUSTED_HOLDS_S,
    FULL_HOLDS_S,
    SETUP_TRAVEL,
    positions,
)
from benchmark_standing_chest_depth import DATASET, clean, previous_sample
from benchmark_straight_back_packets import standing_scores
from benchmark_straight_back_support import AXLES, DRIVE, cohorts, select_axis
from check_polar_linkage import level_to_mm
from threadpoolctl import threadpool_limits

LEAD_S = np.array([0, 0.040, 0.080, 0.120, 0.080])
METHODS = (
    "measured",
    "40 ms lead",
    "80 ms lead",
    "120 ms lead",
    "80 ms lead with lower noise margin",
)
PHASE_ROWS = (0, COUNT // 2)
PHASE_NAMES = tuple(f"{round(1000 * p / RATE)} ms packet offset" for p in PHASE_ROWS)
STANDING_MODES = (
    "optical width",
    *(f"{phase} / {method}" for phase in PHASE_NAMES for method in METHODS),
)
NOISE_FLOORS = np.array([0.008, 0.008, 0.008, 0.008, 0.002])


def ahead_levels(levels, window_s):
    """Use the smaller of two agreeing changes after subtracting the noise margin."""
    early, late = np.diff(levels)
    slope = 0.0
    if early * late > 0:
        slope = (
            np.sign(late)
            * np.maximum(0, min(abs(early), abs(late)) - NOISE_FLOORS)
            / window_s
        )
    return levels[-1] + LEAD_S * slope


def local_levels(live, tick):
    if live.clock_reset:
        return np.full(len(METHODS), np.nan)
    rotor = live.rotor.samples(tick)
    reading = live._reading(live._shared_window(rotor, tick))
    if reading is None:
        return np.full(len(METHODS), np.nan)
    levels = [np.nan, np.nan, reading.level]
    for block in (1, 2):
        before = live._reading(
            live._shared_window(rotor, tick, lookbehind=block * live.count)
        )
        # A dropped sample between windows can otherwise create a plausible step.
        if (
            before is None
            or abs(reading.sample_time_s - before.sample_time_s - block * live.window_s)
            >= live.rotor.period_s / 2
        ):
            break
        levels[-1 - block] = before.level
    return ahead_levels(levels, live.window_s)


def observe(*args, **kwargs):
    time, rows = [], []
    for tick, readout in packet_phase_replay(*args, **kwargs):
        time.append(tick)
        rows.append(local_levels(readout, tick))
    return np.asarray(time), level_to_mm(np.asarray(rows), SETUP_TRAVEL)


def standing_waves(time, width, body, _anchors, phase, *, axis, geometry, quiet):
    travel, posture = standing_motion(width, body, axis)
    case = phase // (COUNT // 3)
    rotor_phase, offset_s = TRIALS[case]
    delays = quiet if case % 2 == 0 else quiet[::-1]
    waves = {"optical width": width}
    for offset, label in zip(PHASE_ROWS, PHASE_NAMES, strict=True):
        tick, levels = observe(
            travel, posture, rotor_phase, offset, delays, offset_s, geometry
        )
        for method, position in zip(METHODS, levels.T, strict=True):
            waves[f"{label} / {method}"] = previous_sample(
                tick, DRIVE.distance(position), np.round(time, 9)
            )
    return waves


def hold_scores(quiet, geometry):
    travel, posture, time = wide_drum_inputs()
    results = {}
    for sudden in (False, True):
        cases = {method: [] for method in METHODS}
        for delays in (quiet, quiet[::-1]):
            for seed, (phase, offset_s) in enumerate(TRIALS, 1):
                # Put the shared tip well inside the upper hold and vary its packet position.
                rise = np.clip((time - (7 + 0.25 * seed)) / 0.08, 0, 1)
                moved = (
                    rotate_in_plane(posture, np.deg2rad(10) * rise)
                    if sudden
                    else posture
                )
                tick, levels = observe(
                    travel, moved, phase, 0, delays, offset_s, geometry, seed=seed
                )
                expected = positions(tick)
                for method, signal in zip(METHODS, levels.T, strict=True):
                    for (start, end), (step_start, step_end) in zip(
                        FULL_HOLDS_S, ADJUSTED_HOLDS_S, strict=True
                    ):
                        if not np.isfinite(
                            signal[(tick >= start) & (tick < end)]
                        ).all():
                            continue
                        steady = (tick >= start + 1) & (tick < end)
                        before = np.median(signal[(tick >= end - 1) & (tick < end)])
                        after = np.median(
                            signal[(tick >= step_end - 1) & (tick < step_end)]
                        )
                        direction = np.sign(positions(step_start) - positions(end))
                        crosses = (
                            (tick >= end)
                            & (tick < step_end)
                            & ((signal - before) * direction >= 0.24)
                        )
                        cases[method].append(
                            (
                                np.max(abs(signal[steady] - expected[steady])),
                                (after - before) * direction,
                                float(tick[crosses][0] - end)
                                if crosses.any()
                                else np.nan,
                            )
                        )
        result = results[
            "shared sudden tip" if sudden else "ordinary shared motion"
        ] = {}
        for method, outcomes in cases.items():
            if not outcomes:
                result[method] = {"complete_holds": 0}
                continue
            error, reversal, delay = np.array(outcomes).T
            result[method] = {
                "complete_holds": len(error),
                "worst_settled_error_mm": float(max(error)),
                "minimum_retained_reversal_mm": float(min(reversal)),
                "median_release_delay_ms": float(
                    1000 * np.median(delay[np.isfinite(delay)])
                )
                if np.isfinite(delay).any()
                else None,
            }
    return results


def report(optics, chamber):
    schedules, _ = captures(chamber)
    development, held_out = cohorts(optics, track_reader=read_three_axes)
    axis = select_axis(development, columns=slice(len(AXLES)))
    geometry = setup(20)
    quiet = schedules["quiet"]

    def waves(*args):
        return standing_waves(*args, axis=axis, geometry=geometry, quiet=quiet)

    def score(people):
        return standing_scores(
            people,
            axis,
            build_waves=waves,
            modes=STANDING_MODES,
            setup_transfer=0,
            motion_columns=slice(len(AXLES), None),
        )

    training = score(development)
    selected = max(
        METHODS,
        key=lambda method: min(
            training["readouts"][f"{phase} / {method}"]["control_score"]
            for phase in PHASE_NAMES
        ),
    )
    return clean(
        {
            "standing_source": DATASET,
            "chamber_source": "https://doi.org/10.5281/zenodo.23750299",
            "axle_degrees_from_front_to_back": AXLES[axis],
            "selected_on_development": selected,
            "development_quiet": training,
            "held_out_quiet": score(held_out),
            "hold_checks": hold_scores(quiet, geometry),
        }
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--optics", type=Path, required=True)
    cli.add_argument("--chamber", type=Path, required=True)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        print(json.dumps(report(args.optics, args.chamber), indent=2, allow_nan=False))
