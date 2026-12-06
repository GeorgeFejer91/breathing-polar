# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "clarabel==0.11.1", "matplotlib==3.10.8", "numpy==2.4.2", "pandas==3.0.1",
#     "pyxdf==1.17.5", "scikit-learn==1.8.0", "scipy==1.17.1", "threadpoolctl==3.6.0",
# ]
# ///
"""Check whether the original Polar range setup can transfer the correct height scale."""

import argparse
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from benchmark_joint_correction import GAIN_BOUNDS, turn_limits
from benchmark_marked_rest_offset import interval
from benchmark_polar_change_mix import score_trial, summarize_rows
from benchmark_polar_correlation import load_trials
from benchmark_polar_envelope_selector import scenario
from benchmark_polar_step_bounds import observed_constraints, turn_compatible
from benchmark_polar_waveform_mix import BASE, load_bank, quiet_banks
from benchmark_quiet_levels import PRIMARY
from benchmark_quiet_packet_band import quantile_width
from benchmark_rotor_axis_setup import ADJUSTED_HOLDS_S, FULL_HOLDS_S, PROFILE_S
from benchmark_volitional_feedback import belt_extrema
from polar_pose_step import pose_midpoint_setup
from polar_stage_centers import components
from reconstruct_pilot_feedback import (
    CALIBRATION_SECONDS,
    ROOT,
    belt_calibration,
    parse_markers,
)
from score_wearer_control import waveform
from threadpoolctl import threadpool_limits

UNCHANGED = "sideways half correction"
THREE = ("first", "middle", "last")
DIAGNOSTIC = "same timing as accepted Vernier calibration"
PADDING = 1.4


class HeightMap(NamedTuple):
    gain: float
    offset: float

    def __call__(self, value):
        return value * self.gain + self.offset


class RangeCorrection(NamedTuple):
    midpoint: float
    half_span: float
    inner_gain: float

    def __call__(self, value):
        delta = value - self.midpoint
        correction = (1 - self.inner_gain) * np.clip(
            delta, -self.half_span, self.half_span
        )
        return 0.5 + delta - correction


def range_anchors(windows):
    spans = np.asarray([np.quantile(window, (0.05, 0.95)) for window in windows])
    if (
        not len(spans)
        or not np.isfinite(spans).all()
        or np.any(spans[:, 1] <= spans[:, 0])
    ):
        raise ValueError("Polar range setup needs complete, nonflat readings")
    return np.median(spans, axis=0)


def fixed_maps(bounds, first_rest, normal_center):
    low, high = bounds
    if not np.isfinite([low, high, first_rest, normal_center]).all() or high <= low:
        raise ValueError("Expected finite Polar setup anchors with positive range")
    gain = 1 / (PADDING * (high - low))
    return {
        "range height and gain": HeightMap(gain, 0.5 - gain * (low + high) / 2),
        "range gain with rest anchor": HeightMap(gain, (1 - gain) * first_rest),
        "range gain with normal center": HeightMap(gain, 0.5 - gain * normal_center),
    }


def depth_preserving_maps(bounds, normal):
    low, high = normal
    midpoint = (low + high) / 2
    gain = float(np.clip(1 / (PADDING * np.ptp(bounds)), GAIN_BOUNDS[0], 1))
    return {
        "normal center shift": HeightMap(1.0, 0.5 - midpoint),
        "normal center with gain floor": HeightMap(gain, 0.5 - gain * midpoint),
        "normal center with unit outer gain": RangeCorrection(
            midpoint, (high - low) / 2, gain
        ),
    }


def polar_setup(timeline, parent, tracker, settings, begin, end):
    """Reproject the completed, buffered range in the later frozen Polar frame."""
    clock = timeline.clock
    range_ticks = interval(clock, begin, end)
    if range_ticks.stop > np.searchsorted(clock, timeline.windows[0][-2]):
        raise ValueError("Range calibration overlaps the paced setup")
    point, history = components(
        tracker, timeline.packet, timeline.xyz, clock[: range_ticks.stop]
    )
    raw = (
        0.5
        + tracker.pause_gain
        * (
            point @ tracker.direction
            + history @ tracker.pause_taps
            - tracker.pause_center
        )
        + tracker.normal_shift
    )
    first_rest = settings["first_rest"]
    gain = settings["gain"]
    range_level = first_rest + gain * (raw - first_rest)
    normal = timeline.windows[settings["gain_setup_trial"] - 1]
    normal_ticks = interval(clock, normal[-2], normal[-2] + 20)
    normal_anchors = pose_midpoint_setup(parent[normal_ticks], first_rest, gain)["p10_p90"]
    midpoint = float(np.mean(normal_anchors))
    starts = np.linspace(begin, end - CALIBRATION_SECONDS, len(THREE))
    windows = [
        range_level[interval(clock, start, start + CALIBRATION_SECONDS)]
        for start in starts
    ]
    anchors = range_anchors(windows)
    maps = {
        UNCHANGED: HeightMap(1.0, 0.0),
        **{
            f"{name} setup block": fixed_maps(
                range_anchors([window]), first_rest, midpoint
            )["range height and gain"]
            for name, window in zip(THREE, windows, strict=True)
        },
        **fixed_maps(anchors, first_rest, midpoint),
        **depth_preserving_maps(anchors, normal_anchors),
    }
    return maps, range_level


def reference_diagnostic(streams, timeline, range_level, begin, end, center, amplitude):
    """Recover the accepted belt interval for diagnosis only."""
    force_t, force, _ = streams["Respiration"]
    force = force[:, 0]
    settings = belt_calibration(force_t, force, begin, end, center, amplitude)
    start = settings["start_s"]
    take = interval(timeline.clock, start, start + CALIBRATION_SECONDS)
    anchors = range_anchors([range_level[take]])
    measurement = {
        "vernier_original_padded_span_n": settings["display_max_n"]
        - settings["display_min_n"],
        "range_marker_duration_s": end - begin,
        "vernier_accepted_start_after_marker_s": start - begin,
        "polar_p05_p95_in_accepted_belt_interval": anchors.tolist(),
    }
    return fixed_maps(anchors, 0.5, 0.5)["range height and gain"], measurement


def quiet_agreement(windows, base, maps):
    values = []
    for pilot, bank, reference in windows:
        wave = np.column_stack([map_(bank[:, base]) for map_ in maps[pilot].values()])
        values.append(
            (
                np.mean(abs(wave - reference[:, None]), axis=0),
                quantile_width(wave, axis=0),
            )
        )
    mae, width = np.moveaxis(np.asarray(values), 1, 0)
    return {
        method: {
            "median_height_mae": float(np.median(mae[:, col])),
            "median_movement": float(np.median(width[:, col])),
            "joint_pass": int(
                ((mae[:, col] <= PRIMARY) & (width[:, col] <= PRIMARY)).sum()
            ),
        }
        for col, method in enumerate(maps[1])
    }


def simulation():
    time, _, reference = scenario([9.5, 7.3, 5, 3.1, 4, 2.4, 1.8, 2.1], 0, 0)
    setup = np.sin(np.linspace(0, 4 * np.pi, 150, endpoint=False))
    low, high = np.quantile(setup, [0.05, 0.95])
    setup = 0.5 + (setup - (low + high) / 2) / ((high - low) * PADDING)
    sensor = HeightMap(1.7, -0.3)
    fitted = fixed_maps(
        range_anchors([sensor(setup), sensor(setup) + 0.8, sensor(setup)]),
        sensor(0.25),
        sensor(0.5),
    )
    holds = [
        (time >= lo) & (time < hi) for lo, hi in (*FULL_HOLDS_S, *ADJUSTED_HOLDS_S)
    ]
    moving = time >= PROFILE_S[-1]
    modes = {}
    for shift in (0, 0.12):
        trace = fitted["range height and gain"](sensor(reference) + shift)
        held = np.array([np.median(trace[w]) for w in holds])
        modes[shift] = {
            "min_and_max": [float(trace.min()), float(trace.max())],
            "four_second_mae": [
                float(np.mean(abs(trace[w] - reference[w]))) for w in holds
            ],
            "four_second_width": [float(quantile_width(trace[w])) for w in holds],
            "adjustment": (held[2:] - held[:2]).tolist(),
            "varying_pace_r": waveform(reference[moving], trace[moving])["signed_r"],
        }
    return modes


def report(data, replay):
    trials = load_trials(replay, include_setup=True)
    settings, maps = {}, {}

    def observe(pilot, streams, timeline, parent, tracker, recorded):
        _, begin, end, center, amplitude, _ = parse_markers(*streams["markers"][:2])
        maps[pilot], fitted_range = polar_setup(
            timeline, parent, tracker, recorded, begin, end
        )
        matched, detail = reference_diagnostic(
            streams, timeline, fitted_range, begin, end, center, amplitude
        )
        maps[pilot][DIAGNOSTIC] = matched
        settings[pilot] = {
            **detail,
            "maps": {key: value._asdict() for key, value in maps[pilot].items()},
        }

    columns, banks, native = load_bank(data, replay, trials, observe_setup=observe)
    reserved = [t for t in trials if t.repeat in (5, 6)]
    if len(reserved) != 24:
        raise ValueError("Expected 24 reserved comparisons")
    base = columns.index(BASE)
    methods = tuple(maps[1])
    rows = []
    turns_pass = {p: dict.fromkeys(methods, 0) for p in (1, 2)}
    for t in reserved:
        bank = banks[t.pilot, t.number][t.score_span]
        reference = t.references[t.score_span, 1]
        outputs = np.column_stack(
            [map_(bank[:, base]) for map_ in maps[t.pilot].values()]
        )
        rows.append(score_trial(t, reference, outputs))
        extrema = belt_extrema(reference, np.ptp(np.percentile(reference, (5, 95))))
        turns, limits = turn_limits(np.zeros(len(reference)), reference, extrema)
        for method, mapping in maps[t.pilot].items():
            r = turn_compatible(
                reference, *observed_constraints(mapping(bank)), turns, limits
            )
            turns_pass[t.pilot][method] += int(r is not None and r >= 0.90)
    return {
        "reserved_trials": len(reserved),
        "setups": settings,
        "balanced_paced": summarize_rows(rows, reserved, methods, balanced_trials=True),
        "paced_by_pilot": {
            p: summarize_rows(
                [row for t, row in zip(reserved, rows, strict=True) if t.pilot == p],
                [t for t in reserved if t.pilot == p],
                methods,
                balanced_trials=True,
            )
            for p in (1, 2)
        },
        "envelope_turn_passes_with_r_090": turns_pass,
        "later_low_quiet": quiet_agreement(
            quiet_banks(replay, columns, native), base, maps
        ),
        "simulation": simulation(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
