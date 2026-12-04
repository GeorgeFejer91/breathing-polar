# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Test whether signed heartbeat shape adds useful level information to Polar tilt."""

import argparse
import json
from ast import literal_eval
from functools import partial
from pathlib import Path

import numpy as np
from benchmark_polar_only import packet_grid, unit
from benchmark_volitional_beats import beat_windows, grid_beats
from benchmark_volitional_feedback import ROOT, pilot_screen
from benchmark_volitional_posture import posture_bank, tilt_coordinates
from reconstruct_pilot_feedback import previous_indices
from threadpoolctl import threadpool_limits

MAX_BEAT_AGE = 1.8


def shape_template(beats, tilt):
    """Find a fixed signed direction between the low and high setup beat shapes."""
    low, high = np.quantile(tilt, (0.25, 0.75))
    lower = beats[tilt <= low]
    upper = beats[tilt >= high]
    direction = unit(upper.mean(axis=0) - lower.mean(axis=0))
    bottom = np.median(lower @ direction)
    top = np.median(upper @ direction)
    return direction, (top + bottom) / 2, max(0.10, top - bottom)


def shape_level(beats, template):
    direction, center, span = template
    return 0.5 + 0.6 * (beats @ direction - center) / span


def fuse(tilt, beat, weight):
    """The direct tilt retains positive, fixed gain whenever the beat feature is fixed."""
    return np.where(np.isfinite(beat), (1 - weight) * tilt + weight * beat, tilt)


def motion_level(packet, available, values, time):
    # Reset trailing beat smoothing after a raw packet dropout.
    if not len(available):
        return np.full(len(time), np.nan)
    average = grid_beats(packet, available, values[:, None], time)[:, 0]
    previous = previous_indices(available, time)
    _, fresh, _ = packet_grid(packet, packet[:, None], time)
    first = np.maximum.accumulate(np.where(fresh, -np.inf, time))
    latest = available[np.maximum(0, previous)]
    ready = fresh & (previous >= 0) & (latest > first) & (time - latest <= MAX_BEAT_AGE)
    return np.where(ready, average, np.nan)


def readout(packet, xyz, setup, windows, time, acceleration):
    start = windows[0][-2]
    relative = time - start
    grid, fresh, _ = packet_grid(packet, xyz, time)
    cued = (relative >= 0) & (relative < 20) & fresh
    phase = np.sin(2 * np.pi * 0.1 * relative[cued])
    tilt, _ = tilt_coordinates(grid, fresh, setup[30], cued, phase, 0.12)
    event, available, beats = beat_windows(*acceleration, signed=True)
    source = previous_indices(time, event)
    selected = (source >= 0) & cued[source] & (available < start + 20)
    if selected.sum() < 12:
        raise ValueError(
            "At least 12 completed heartbeats are needed in the 20 s setup"
        )
    beats = unit(beats)
    setup_tilt = tilt[source[selected], 0]
    template = shape_template(beats[selected], setup_tilt)
    wave = motion_level(packet, available, shape_level(beats, template), time)
    return wave, int(selected.sum())


def candidate_bank(
    packet, xyz, setup, windows, time, _folder, acceleration, *, mode, setup_summary
):
    wave, beat_count = readout(packet, xyz, setup, windows, time, acceleration)
    if mode == "shape alone":
        tracking = np.zeros(len(time), dtype=bool)
        for _, _, _, start, stop in windows[1:]:
            tracking |= (time >= start) & (time < stop)
        setup_summary.append(
            {
                "completed_setup_beats": beat_count,
                "fraction_tracking_with_recent_beat_shape": float(
                    np.isfinite(wave[tracking]).mean()
                ),
            }
        )
        return {("shape alone", "fixed"): np.where(np.isfinite(wave), wave, 0.5)}
    fixed = posture_bank(packet, xyz, setup, windows, time, fixed_only=True)
    return {
        (recipe[0], recipe[1], recipe[2], recipe[3], weight, "fixed"): fuse(
            tilt, wave, weight
        )
        for recipe, tilt in fixed.items()
        for weight in (0.15, 0.30, 0.45)
    }


def matched_controls(packet, xyz, setup, windows, time, *, fused_settings):
    direct = posture_bank(packet, xyz, setup, windows, time, fixed_only=True)
    result = {}
    for settings in fused_settings:
        seconds, shrink, penalty, gain, weight, center = settings
        wave = direct[seconds, shrink, penalty, gain, center]
        result["original gain", *settings] = wave
        result["matched effective gain", *settings] = fuse(wave, 0.5, weight)
    return result


def simulated_holds():
    time = np.arange(600) / 10
    level = np.interp(
        time,
        [0, 4, 8, 12, 16, 18, 22, 24, 28, 33, 40, 45, 50, 60],
        [
            0.5,
            1.12,
            1.12,
            -0.12,
            -0.12,
            0.64,
            0.64,
            0.36,
            0.36,
            1.4,
            1.4,
            -0.4,
            -0.4,
            -0.4,
        ],
    )
    beats = np.arange(0.15, 60, 0.8)
    values = np.interp(beats, time, level)
    # Here beat shape carries respiratory level and the lean changes only direct tilt.
    shape = motion_level(time, beats + 0.2, values, time)
    lean = np.interp(time, [0, 5, 6, 40, 41], [0, 0, 0.5, 0.5, 0])
    # In a second case, incidental beat morphology changes while both breath and tilt stay fixed.
    shifted_shape = motion_level(time, beats + 0.2, values + 0.5 * (beats >= 6), time)
    result = {}
    for weight in (0, 0.15, 0.30, 0.45):
        during_lean = fuse(level + lean, shape, weight)
        false_beat_change = fuse(level, shifted_shape, weight)
        stable_high = (time >= 36) & (time < 39)
        stable_low = time >= 48
        result[weight] = {
            "high_hold_bias_with_lean": float(
                np.median(during_lean[stable_high]) - 1.4
            ),
            "high_hold_drift_with_lean": float(np.ptp(during_lean[stable_high])),
            "low_hold_level": float(np.median(during_lean[stable_low])),
            "stable_high_bias_from_beat_shape_alone": float(
                np.median(false_beat_change[stable_high]) - 1.4
            ),
        }
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        report = {"simulation": simulated_holds(), "setup_by_pilot": []}
        for mode in ("tilt alone", "shape alone", "tilt and shape"):
            bank = (
                partial(posture_bank, fixed_only=True)
                if mode == "tilt alone"
                else partial(
                    candidate_bank, mode=mode, setup_summary=report["setup_by_pilot"]
                )
            )
            report[mode] = pilot_screen(
                args.data, args.replay, bank, with_raw=mode != "tilt alone"
            )
        leaders = report["tilt and shape"]["results"]
        fused_settings = {
            "Vernier correlation": literal_eval(
                leaders["best Vernier correlation among direct candidates"][
                    "configuration"
                ]
            ),
            "level RMSE": literal_eval(
                leaders["lowest Vernier level RMSE among direct candidates"][
                    "configuration"
                ]
            ),
        }
        diagnostic = pilot_screen(
            args.data,
            args.replay,
            partial(matched_controls, fused_settings=list(fused_settings.values())),
            {
                f"{leader}, {control}": (control, *settings)
                for leader, settings in fused_settings.items()
                for control in ("original gain", "matched effective gain")
            },
        )
        report["matched_tilt_controls"] = {
            name: row
            for name, row in diagnostic["results"].items()
            if name.startswith(("Vernier correlation,", "level RMSE,"))
        }
        print(json.dumps(report, indent=2, allow_nan=False))
