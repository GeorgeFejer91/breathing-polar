# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Measure the frozen Polar output during quiet Vernier windows in uncued pilot rests."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from benchmark_pilot_baselines import prepare_baselines
from benchmark_polar_only import packet_grid
from benchmark_repeat_setup import repeat_setup_inputs
from benchmark_rest_breaks import rest_breaks
from polar_repeat_setup import HZ, MATCHED_TIMING, RepeatSetupTracker, output_level
from polar_stage_centers import stage_center_readouts
from reconstruct_pilot_feedback import ROOT, read_recording
from threadpoolctl import threadpool_limits

SECONDS = 4
TICKS = SECONDS * HZ
LOW, HIGH = 0.25, 0.75
PRIMARY = 0.10
LIMITS = (0.05, PRIMARY, 0.20)


@dataclass(frozen=True)
class Window:
    block: str
    start_s: float
    first: int
    belt_level: float
    belt_motion: float
    polar_level: float
    polar_motion: float
    mae: float


def source_coverage(stamps, starts, ends, max_gap):
    """Require bracketing native samples with no overlong gap across the window."""
    if len(stamps) < 2:
        return np.zeros(len(starts), dtype=bool)
    left = np.searchsorted(stamps, starts, side="right") - 1
    right = np.searchsorted(stamps, ends, side="left")
    bracketed = (left >= 0) & (right < len(stamps))
    gaps = np.r_[0, np.cumsum(np.diff(stamps) > max_gap + 1e-9)]
    return bracketed & (
        gaps[np.minimum(right, len(stamps) - 1)] == gaps[np.maximum(left, 0)]
    )


def summarize_wave(values, valid):
    """Median level and P95 minus P05 excursion of each complete four-second trace."""
    result = np.full((2, len(values)), np.nan)
    if np.any(valid):
        lo, median, hi = np.quantile(values[valid], (0.05, 0.5, 0.95), axis=1)
        result[:, valid] = median, hi - lo
    return result


def level_windows(
    block, duration, time, belt, polar, force_stamps, packets, stride_ticks
):
    """Every complete marked four-second interval. All times are relative to the block."""
    if (
        time.shape != belt.shape
        or time.shape != polar.shape
        or np.any(np.diff(time) <= 0)
    ):
        raise ValueError("Expected paired time-ordered ticks")
    last_start = int(np.floor((duration - SECONDS) * HZ + 1e-8))
    starts = np.arange(0, last_start + 1, stride_ticks) / HZ
    first = np.searchsorted(time, starts)
    end = np.searchsorted(time, starts + SECONDS)
    indices = first[:, None] + np.arange(TICKS)
    valid = (end - first == TICKS) & (first + TICKS <= len(time))
    if len(time):
        indices = np.minimum(indices, len(time) - 1)
        valid &= np.all(
            np.isclose(np.diff(time[indices], axis=1), 1 / HZ, atol=1e-7, rtol=0),
            axis=1,
        )
        y, x = belt[indices], polar[indices]
    else:
        y = x = np.full((len(starts), TICKS), np.nan)
    belt_ok = (
        valid
        & source_coverage(force_stamps, starts, starts + SECONDS, 0.30)
        & np.isfinite(y).all(axis=1)
    )
    polar_ok = (
        valid
        & source_coverage(packets, starts, starts + SECONDS, 0.75)
        & np.isfinite(x).all(axis=1)
    )
    belt_level, belt_motion = summarize_wave(y, belt_ok)
    polar_level, polar_motion = summarize_wave(x, polar_ok)
    both = belt_ok & polar_ok
    mae = np.full(len(starts), np.nan)
    mae[both] = np.mean(np.abs(x[both] - y[both]), axis=1)
    return [
        Window(block, float(start), int(i), bl, bm, pl, pm, error)
        for start, i, bl, bm, pl, pm, error in zip(
            starts,
            first,
            belt_level,
            belt_motion,
            polar_level,
            polar_motion,
            mae,
            strict=True,
        )
    ]


def group_quiet(rows, limit):
    def describe(group):
        paired = [r for r in group if np.isfinite(r.mae)]

        def median(values):
            return float(np.median(values)) if values else None

        return {
            "belt_quiet": len(group),
            "polar_covered": len(paired),
            "polar_also_quiet": sum(bool(r.polar_motion <= limit) for r in paired),
            "median_belt_level": median([r.belt_level for r in group]),
            "median_belt_motion": median([r.belt_motion for r in group]),
            "median_polar_level": median([r.polar_level for r in paired]),
            "median_polar_motion": median([r.polar_motion for r in paired]),
            "median_window_mae": median([r.mae for r in paired]),
        }

    quiet = [r for r in rows if r.belt_motion <= limit]
    return {
        "belt_quiet": len(quiet),
        "low": describe([r for r in quiet if r.belt_level <= LOW]),
        "middle": describe([r for r in quiet if LOW < r.belt_level < HIGH]),
        "high": describe([r for r in quiet if r.belt_level >= HIGH]),
    }


def coverage(rows):
    return {
        "possible": len(rows),
        "belt": sum(bool(np.isfinite(r.belt_level)) for r in rows),
        "polar": sum(bool(np.isfinite(r.polar_level)) for r in rows),
        "paired": sum(bool(np.isfinite(r.mae)) for r in rows),
    }


def representative(rows):
    """Choose on Vernier alone. Input order is chronological, including across blocks."""
    quiet = [r for r in rows if r.belt_level <= LOW and r.belt_motion <= PRIMARY]
    if not quiet:
        return None
    motion = np.array([r.belt_motion for r in quiet])
    distance = np.abs(motion - np.median(motion))
    return quiet[
        np.flatnonzero(np.isclose(distance, distance.min(), atol=1e-12, rtol=0))[0]
    ]


def frozen_waves(timeline):
    start = timeline.windows[0][-2]
    inputs = (timeline.packet, timeline.xyz, timeline.range_setup, timeline.clock)
    tracker = RepeatSetupTracker.fit(*inputs, start, projection_matched=True)
    parameters = tracker.projection_matched_parameters()
    matched, static = np.full((2, len(timeline.clock)), np.nan)
    grid, fresh, _ = packet_grid(timeline.packet, timeline.xyz, timeline.clock)
    for i in np.flatnonzero(timeline.clock - start >= 20):
        point, _ = tracker.step_components(grid[i] if fresh[i] else None)
        matched[i] = tracker.projection_matched_level()
        if parameters["gain"] is not None:
            static[i] = output_level(
                point,
                0.0,
                parameters["sideways_weight"],
                parameters["gain"],
                parameters["center"],
            )
    cycle, _ = repeat_setup_inputs(
        *inputs, start, None, projection_matched=True, cycle_axis=True
    )
    range_origin, pace_origin = stage_center_readouts(
        *inputs, timeline.periods["pre_baseline"], start
    )
    return {
        MATCHED_TIMING: matched,
        "matched_without_timing": static,
        "repeated_tilt_direction": cycle[MATCHED_TIMING],
        "rest_adjusted_range_origin": range_origin,
        "rest_adjusted_paced_origin": pace_origin,
    }


def analyze(streams):
    timeline, belt = prepare_baselines(streams)
    waves = frozen_waves(timeline)
    breaks = rest_breaks(*streams["markers"][:2], timeline.windows, streams["stim"][0])
    intervals = [(f"after_{n}", a, b) for n, a, b, _ in breaks]
    intervals.append(("final_rest", *timeline.periods["post_baseline"]))
    sliding, per_block, data = [], {}, {}
    comparisons = {name: [] for name in waves}
    for block, a, b in intervals:
        take = (timeline.clock >= a) & (timeline.clock < b)
        time = timeline.clock[take] - a
        sampled = (time, belt[take], waves[MATCHED_TIMING][take])
        stamps = streams["Respiration"][0] - a, timeline.packet - a
        args = block, b - a, time, belt[take]
        block_rows = {
            name: level_windows(*args, wave[take], *stamps, TICKS)
            for name, wave in waves.items()
        }
        for name, windows in block_rows.items():
            comparisons[name].extend(windows)
        group = block_rows[MATCHED_TIMING]
        overlap = level_windows(*args, sampled[-1], *stamps, 1)
        sliding.extend(overlap)
        per_block[block] = {
            "coverage": coverage(group),
            "primary": group_quiet(group, PRIMARY),
        }
        data[block] = sampled
    report = {
        "blocks": per_block,
        "comparison_primary_disjoint": {
            name: group_quiet(group, PRIMARY) for name, group in comparisons.items()
        },
    }
    rows = comparisons[MATCHED_TIMING]
    for key, group in (("disjoint", rows), ("overlapping_0.1s", sliding)):
        report[key] = {
            "coverage": coverage(group),
            "by_motion_limit": {
                str(limit): group_quiet(group, limit) for limit in LIMITS
            },
        }
    sample = representative(rows)
    example = None
    report["example"] = None
    if sample is not None:
        report["example"] = {
            "block": sample.block,
            "start_s": sample.start_s,
            "end_s": sample.start_s + SECONDS,
            "belt_motion": float(sample.belt_motion),
        }
        ix = slice(sample.first, sample.first + TICKS)
        time, belt, polar = data[sample.block]
        example = (sample, time[ix] - sample.start_s, belt[ix], polar[ix])
    return report, example


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    args = cli.parse_args()
    files = sorted(args.data.glob("*/metadata.json"))
    if len(files) != 2:
        raise ValueError("Expected both original pilot exports")
    with threadpool_limits(1):
        pilots = {
            str(i): analyze(read_recording(f.parent))[0] for i, f in enumerate(files, 1)
        }
    print(
        json.dumps(
            {
                "window_seconds": SECONDS,
                "hz": HZ,
                "low_at_or_below": LOW,
                "high_at_or_above": HIGH,
                "primary_motion_limit": PRIMARY,
                "motion": "P95 minus P05 in original setup spans",
                "readout": MATCHED_TIMING,
                "comparison": "Additional readouts use the same disjoint Vernier-selected windows. Matched without timing sets the fitted lag term to zero and preserves the original axis, gain and center.",
                "pilots": pilots,
            },
            indent=2,
            allow_nan=False,
        )
    )
