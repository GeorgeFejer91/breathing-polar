# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Test a finite acceleration-based displacement correction on the original H10."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_pilot_baselines import (
    FAST,
    final_readouts,
    measure,
    prepare_baselines,
    score_reserved,
)
from benchmark_polar_correlation import load_trials
from benchmark_polar_only import align_packets, packet_grid, setup_window, spans
from benchmark_volitional_feedback import ROOT
from polar_signal_processing import HZ
from reconstruct_pilot_feedback import (
    PACKET_SAMPLES,
    read_recording,
)
from scipy.signal import lfilter
from threadpoolctl import threadpool_limits

WIDTHS = (4, 8, 12, 16)  # 10 Hz ticks
MIXES = (0.25, 0.50)
PRIMARY = "radial 8 ticks, mix 0.25"
LIMIT = 0.25


def lag_difference(values, width):
    """Difference within a continuous run, extending its first value at the left edge."""
    previous = np.maximum(0, np.arange(len(values)) - width)
    return values - values[previous]


def level_change(level, width):
    for _ in range(3):
        level = lag_difference(level, width)
    return level


def integrated_change(radial_g, width):
    """Double-sum acceleration over a finite window, then reject constant bias."""
    step = np.ones(width) / HZ
    triangle = np.convolve(step, step)
    return 9.80665 * lfilter(triangle, [1], lag_difference(radial_g, width))


def fit_coefficient(feature, expected):
    # Slope through zero with 10% shrinkage. Quiet setup returns the direct fallback.
    energy = feature @ feature
    return float((feature @ expected) / (1.1 * energy)) if energy > 1e-14 else 0.0


def correction_terms(base, radial, width, coefficient):
    tilt_only, with_acceleration = (np.zeros(len(base)) for _ in range(2))
    for part in spans(np.isfinite(base) & np.isfinite(radial)):
        if part.stop - part.start <= 3 * width:
            continue
        curved = level_change(base[part], width)
        integrated = integrated_change(radial[part], width)
        ready = slice(part.start + 3 * width, part.stop)
        tilt_only[ready] = -curved[3 * width :]
        with_acceleration[ready] = (coefficient * integrated - curved)[3 * width :]
    return tilt_only, with_acceleration


def readouts(base, radial, clock, start):
    calibration = (clock >= start) & (clock < start + 20)
    if calibration.sum() != 20 * HZ or not np.isfinite(radial[calibration]).all():
        raise ValueError(
            "The fixed motion setup requires the complete 20-second Polar recording"
        )
    expected = 0.25 * np.sin(2 * np.pi * 0.1 * (clock[calibration] - start))
    methods = {FAST: base}
    coefficients = {}
    for width in WIDTHS:
        # Ignore taps extending outside the setup cue.
        used = slice(3 * width, None)
        feature = integrated_change(radial[calibration], width)[used]
        coefficient = fit_coefficient(feature, level_change(expected, width)[used])
        coefficients[width] = coefficient
        history, fusion = correction_terms(base, radial, width, coefficient)
        for mix in MIXES:
            for name, correction in (("tilt history", history), ("radial", fusion)):
                methods[f"{name} {width} ticks, mix {mix}"] = base + np.clip(
                    mix * correction, -LIMIT, LIMIT
                )
    return methods, coefficients


def box_challenge():
    """Generate ideal sensor packets from specified tilt and vertical translation."""
    native_hz = 100
    time = np.arange(400 * PACKET_SAMPLES) / native_hz
    cue_start, tracking_start = 45.0, 80.0
    level = 0.5 + 0.25 * np.sin(2 * np.pi * 0.1 * (time - cue_start))
    level[time >= 75] = 0.5
    acceleration = -((2 * np.pi * 0.1) ** 2) * (level - 0.5)
    holds = []
    begin, initial = 82.0, 0.5
    for finish, move_s, hold_s in (
        (1.6, 4, 4),
        (-0.6, 4, 4),
        (0.85, 2, 4),
        (0.2, 3, 4),
        (1.6, 4, 9),
        (-0.6, 4, 9),
    ):
        # Half-cosine ramps have zero velocity at each end. The held chest is stationary.
        motion = (time >= begin) & (time < begin + move_s)
        phase = np.pi * (time[motion] - begin) / move_s
        level[motion] = initial + (finish - initial) * (1 - np.cos(phase)) / 2
        acceleration[motion] = (
            (finish - initial) * (np.pi / move_s) ** 2 * np.cos(phase) / 2
        )
        level[time >= begin + move_s] = finish
        holds.append((begin + move_s, begin + move_s + hold_s, finish))
        initial, begin = finish, begin + move_s + hold_s
    result = {}
    for name, coupled in (
        ("tilt_and_translation", True),
        ("fixed_orientation_after_setup", False),
    ):
        tilt = 0.07 * (level - 0.5)
        if not coupled:
            tilt[time >= 75] = 0.0
        up = np.column_stack((-np.sin(tilt), np.zeros_like(tilt), np.cos(tilt)))
        # Five mm per setup unit along vertical, the favorable direction for magnitude.
        raw_mg = np.rint(up * (1000 * (1 + 0.005 * acceleration / 9.80665))[:, None])
        packet, xyz = align_packets(time, raw_mg, native_hz)
        clock = packet[0] + np.arange(int((time[-1] - packet[0]) * HZ)) / HZ
        setup = {30: setup_window(packet, xyz, 3, 37, 30)}
        windows = [
            (1, "setup", 1, cue_start, 70),
            (2, "box", 1, tracking_start, time[-1]),
        ]
        base = final_readouts(packet, xyz, setup, windows, clock, raw_mg, time[-1])[
            FAST
        ]
        grid, valid, _ = packet_grid(packet, xyz, clock)
        radial = np.where(valid, np.linalg.norm(grid, axis=1), np.nan)
        waves, _ = readouts(base, radial, clock, cue_start)
        rows = []
        for start, stop, target in holds:
            hold = (clock >= start) & (clock < stop)
            early = hold & (clock < start + 1)
            late = hold & (clock >= stop - 1)
            rows.append(
                {
                    "target": target,
                    "duration": stop - start,
                    "methods": {
                        key: {
                            "late_level": float(np.mean(waves[key][late])),
                            "last_second_span": float(np.ptp(waves[key][late])),
                            "late_minus_first_s": float(
                                np.mean(waves[key][late]) - np.mean(waves[key][early])
                            ),
                        }
                        for key in (FAST, PRIMARY)
                    },
                }
            )
        result[name] = rows
    return result


def report(data, replay):
    held = [trial for trial in load_trials(replay) if trial.repeat in (5, 6)]
    folders = sorted(data.glob("*/metadata.json"))
    if len(folders) != 2:
        raise ValueError("Expected the two original H10 pilot exports")
    attempts, baselines, coefficients = {}, {}, {}
    for pilot, file in enumerate(folders, 1):
        streams = read_recording(file.parent)
        timeline, belt = prepare_baselines(streams)
        packet, xyz, clock = timeline.packet, timeline.xyz, timeline.clock
        begin, stop = timeline.periods["post_baseline"]
        fast = final_readouts(
            packet,
            xyz,
            {30: timeline.range_setup},
            timeline.windows,
            clock,
            streams["Accelerometer"][1],
            stop,
        )[FAST]
        samples, valid, _ = packet_grid(packet, xyz, clock)
        radial = np.where(valid, np.linalg.norm(samples, axis=1), np.nan)
        methods, coefficients[pilot] = readouts(
            fast, radial, clock, timeline.windows[0][-2]
        )
        names = list(methods)
        bank = np.column_stack(list(methods.values()))
        selected = (clock >= begin) & (clock < stop)
        summary, rows = measure(belt[selected], bank[selected])
        baselines[pilot] = {**summary, "methods": dict(zip(names, rows, strict=True))}
        indices = timeline.trial_indices(t for t in held if t.pilot == pilot)
        attempts.update({(pilot, n): bank[ix] for n, ix in indices.items()})
    absolute, differences = score_reserved(held, attempts, names)
    paced = {
        label: absolute[key]["methods"]
        for label, key in (("both", "balanced"), ("1", "pilot1"), ("2", "pilot2"))
    }
    return {
        "setup_coefficients": coefficients,
        "primary": PRIMARY,
        "paced": paced,
        "final_baselines": baselines,
        "paired": differences,
        "simulated_holds": box_challenge(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
