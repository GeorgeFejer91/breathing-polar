# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Audit uncued movement direction against native Vernier endpoint samples on the recorded clock."""

import argparse
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from benchmark_curved_setup import block_changes, change_size
from benchmark_pilot_baselines import prepare_baselines, scaled_belt
from benchmark_quiet_levels import SECONDS
from benchmark_repeat_setup import repeat_setup_inputs
from benchmark_rest_breaks import rest_breaks
from polar_repeat_setup import MATCHED_TIMING
from reconstruct_pilot_feedback import (
    ROOT,
    belt_calibration,
    parse_markers,
    read_recording,
)
from threadpoolctl import threadpool_limits

WIDTHS = (0.5, 0.3, 0.8)
SETTINGS = {
    f"{width:g}s {label}": (width, reducer)
    for width in WIDTHS
    for label, reducer in (("median", np.median), ("mean", np.mean))
}
PRIMARY = "0.5s median"


class Observation(NamedTuple):
    original: float
    polar: float
    native: dict
    counts: dict
    shape: str
    turns: int | None


def native_endpoints(time, force, original):
    """Use half-open windows in seconds after the original marker-aligned four-second bin start."""

    def interval(a, b):
        left, right = np.searchsorted(time, [a, b])
        return force[left:right]

    def level(values, reducer):
        return (
            float(reducer(values))
            if len(values) and np.isfinite(values).all()
            else np.nan
        )

    ends = {}
    counts = {}
    for key, (width, reducer) in SETTINGS.items():
        first, last = interval(0, width), interval(SECONDS - width, SECONDS)
        ends[key] = level(last, reducer) - level(first, reducer)
        counts[key] = (len(first), len(last))
    midpoint = level(interval(1.75, 2.25), np.median)
    halves = np.diff(
        [
            level(interval(0, 0.5), np.median),
            midpoint,
            level(interval(3.5, 4), np.median),
        ]
    )
    if not np.isfinite(halves).all():
        shape = "missing"
    elif np.all(halves * original > 0):
        shape = "both_halves_follow_net"
    elif halves[0] * halves[1] < 0 and np.min(np.abs(halves)) >= 0.05:
        shape = "material_reversal"
    else:
        shape = "other"
    changes = np.diff([level(interval(q, q + 1), np.median) for q in range(4)])
    signs = np.sign(changes[changes != 0])
    turns = int(np.sum(signs[1:] != signs[:-1])) if np.isfinite(changes).all() else None
    return ends, counts, shape, turns


def reference_force(streams):
    times, rows, _ = streams["Respiration"]
    _, a, b, center, amplitude, _ = parse_markers(*streams["markers"][:2])
    calibration = belt_calibration(times, rows[:, 0], a, b, center, amplitude)
    # Scaling the original timestamps leaves each source reading intact.
    return times, scaled_belt(times, times, rows[:, 0], calibration)


def recording_rows(streams):
    timeline, belt = prepare_baselines(streams)
    clock = timeline.clock
    waves, _ = repeat_setup_inputs(
        timeline.packet,
        timeline.xyz,
        timeline.range_setup,
        clock,
        timeline.windows[0][-2],
        None,
        projection_matched=True,
    )
    stamps, force = reference_force(streams)
    breaks = rest_breaks(*streams["markers"][:2], timeline.windows, streams["stim"][0])
    blocks = [(n, a, b) for n, a, b, _ in breaks if n in (18, 27)]
    rows, spacings = [], []
    for block, start, end in [*blocks, ("final", *timeline.periods["post_baseline"])]:
        force_time = stamps - start
        spacings.extend(np.diff(stamps[(stamps >= start) & (stamps < end)]))
        published = block_changes(
            None,
            block,
            start,
            end,
            clock,
            belt,
            waves[MATCHED_TIMING][:, None],
            stamps,
            timeline.packet,
        )
        for window in published:
            if not window["reference"]:
                continue
            original = window["belt_step"]
            polar = window["step"][0] if window["paired"] else np.nan
            at = window["start_s"]
            left, right = np.searchsorted(force_time, [at, at + SECONDS])
            native = native_endpoints(
                force_time[left:right] - at, force[left:right], original
            )
            rows.append(Observation(original, polar, *native))
    return rows, {
        "intervals": len(spacings),
        "interval_seconds_percentiles_0_5_50_95_100": np.percentile(
            spacings, [0, 5, 50, 95, 100]
        ).tolist(),
    }


def summarize(rows, band):
    group = [r for r in rows if change_size(r.original) == band]

    def direction(selected):
        return {
            "windows": len(selected),
            "polar_covered": sum(bool(np.isfinite(r.polar)) for r in selected),
            "polar_correct": sum(bool(r.polar * r.original > 0) for r in selected),
        }

    def median(values):
        return float(np.median(values)) if len(values) else None

    result = {"original": direction(group), "native": {}}
    for key in SETTINGS:
        known = [r for r in group if np.isfinite(r.native[key])]
        pairs = [r for r in known if np.isfinite(r.polar)]
        delta = np.array([r.native[key] - r.original for r in known])
        counts = [n for r in known for n in r.counts[key]]
        result["native"][key] = {
            "covered": len(known),
            "sign_same": sum(bool(r.original * r.native[key] > 0) for r in known),
            "zero": sum(bool(r.native[key] == 0) for r in known),
            "same_size": sum(change_size(r.native[key]) == band for r in known),
            "polar_covered": len(pairs),
            "polar_correct_vs_native": sum(
                bool(r.polar * r.native[key] > 0) for r in pairs
            ),
            "median_absolute_change_discrepancy": median(np.abs(delta)),
            "median_signed_change_discrepancy": median(delta),
            "endpoint_sample_count_range": [min(counts), max(counts)]
            if counts
            else None,
        }
    stable = [r for r in group if all(r.original * v > 0 for v in r.native.values())]
    result["stable_all_six"] = direction(stable)
    result["shape"] = {
        s: direction([r for r in group if r.shape == s])
        for s in ("both_halves_follow_net", "material_reversal", "other", "missing")
    }
    result["coarse_reversals"] = {
        str(n): direction([r for r in group if r.turns == n]) for n in (0, 1, 2, None)
    }
    return result


def report(data):
    files = sorted(data.glob("*/metadata.json"))
    if len(files) != 2:
        raise ValueError("Expected both original pilot recordings")
    observations = []
    timing = {}
    scores = {}
    for pilot, file in enumerate(files, 1):
        rows, timing[pilot] = recording_rows(read_recording(file.parent))
        observations.extend(rows)
        scores[pilot] = {size: summarize(rows, size) for size in ("small", "large")}
    scores["both"] = {
        size: summarize(observations, size) for size in ("small", "large")
    }
    return {
        "reference_windows": len(observations),
        "source_cadence": timing,
        "scores": scores,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    opts = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(opts.data), indent=2, allow_nan=False))
