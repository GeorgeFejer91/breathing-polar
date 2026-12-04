# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Replay clip and compressed live-dot geometry on archived motion at its original sample times."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_pilot_baselines import prepare_baselines
from benchmark_polar_correlation import load_trials
from benchmark_polar_only import spans
from benchmark_repeat_setup import repeat_setup_readouts
from benchmark_rest_breaks import rest_breaks
from polar_control_display import METER_BOTTOM, METER_TOP, WINDOW_HEIGHT, DisplayScale
from polar_repeat_setup import HZ, MATCHED_TIMING
from reconstruct_pilot_feedback import ROOT, read_recording
from threadpoolctl import threadpool_limits

LOW, HIGH = -1.0, 2.0
SCALES = {m: DisplayScale(LOW, HIGH, 0.25, mapping=m) for m in ("clip", "compressed")}
METER_PX = WINDOW_HEIGHT * (METER_BOTTOM - METER_TOP)
EPS = 1e-9


def display_windows(streams, trials):
    """Yield group, window, native LSL clock, start marker, measured belt and matched Polar."""
    timeline, belt = prepare_baselines(streams)
    waves, _ = repeat_setup_readouts(
        timeline, streams["Accelerometer"][1], projection_matched=True
    )
    polar = waves[MATCHED_TIMING]
    starts = {n: s for n, _, _, s, _ in timeline.windows}
    for t in trials:
        ix = timeline.trial_indices([t])[t.number][t.score_span]
        yield (
            "reserved",
            f"trial_{t.number}_{t.condition}_rep{t.repeat}",
            timeline.clock[ix],
            starts[t.number],
            belt[ix],
            polar[ix],
        )
    rests = rest_breaks(*streams["markers"][:2], timeline.windows, streams["stim"][0])
    intervals = [("breaks", f"after_{n}", s, e) for n, s, e, _ in rests]
    intervals.append(("final", "final_rest", *timeline.periods["post_baseline"]))
    for group, name, start, stop in intervals:
        ix = (timeline.clock >= start) & (timeline.clock < stop)
        yield group, name, timeline.clock[ix], start, belt[ix], polar[ix]


def meter_positions(levels, scale):
    """Map two hypothetical independent dots at the same tick, using the live software's frame logic."""

    def coordinate(v):
        frame = scale.frame(float(v), 0.0, 0.0)
        return (
            (1 - scale.fraction(frame.level)) * METER_PX
            if frame.level is not None
            else np.nan
        )

    return np.array([coordinate(v) for v in levels])


def longest_pin(windows, signal_index):
    longest = None
    for _, label, t, start, *signals in windows:
        y = signals[signal_index]
        for side, mask in (("lower", y <= LOW), ("upper", y >= HIGH)):
            for run in spans(mask & np.isfinite(y)):
                n = int(run.stop - run.start)
                if longest is not None and n <= longest["ticks"]:
                    continue
                first, last = float(t[run.start]), float(t[run.stop - 1])
                lo, hi = float(y[run].min()), float(y[run].max())
                positions = meter_positions((lo, hi), SCALES["compressed"])
                longest = {
                    "window": label,
                    "edge": side,
                    "ticks": n,
                    "first_clock_s": first,
                    "last_clock_s": last,
                    "first_from_marker_s": first - start,
                    "last_from_marker_s": last - start,
                    "first_to_last_s": last - first,
                    "nominal_tick_coverage_s": n / HZ,
                    "raw_min": lo,
                    "raw_max": hi,
                    "compressed_position_span_px": float(np.ptp(positions)),
                }
    return longest


def levels_report(raw, positions, longest):
    valid = np.isfinite(raw)
    before, after = raw[:-1], raw[1:]
    delta = np.diff(raw)
    inputs = np.isfinite(delta)
    moved = inputs & (abs(delta) > EPS)
    low = (before <= LOW) & (after <= LOW)
    high = (before >= HIGH) & (after >= HIGH)
    below, above = raw < LOW, raw > HIGH
    result = {
        "ticks": int(valid.sum()),
        "raw_range": [float(raw[valid].min()), float(raw[valid].max())]
        if valid.any()
        else None,
        "below": int(below.sum()),
        "above": int(above.sum()),
        "changed_steps": int(moved.sum()),
        "collapsed_changed_below": int((low & moved).sum()),
        "collapsed_changed_above": int((high & moved).sum()),
        "collapsed_changes_at_least_0.01": int(
            ((low | high) & (abs(delta) >= 0.01)).sum()
        ),
        "collapsed_direction_reversals": int(
            (
                ((low[:-1] & low[1:]) | (high[:-1] & high[1:]))
                & moved[:-1]
                & moved[1:]
                & (np.sign(delta[:-1]) != np.sign(delta[1:]))
            ).sum()
        ),
        "edge_entries": int(
            (inputs & ((~below[:-1] & below[1:]) | (~above[:-1] & above[1:]))).sum()
        ),
        "edge_exits": int(
            (inputs & ((below[:-1] & ~below[1:]) | (above[:-1] & ~above[1:]))).sum()
        ),
        "longest_pin": longest,
        "positions": {},
    }
    for name, pixel in positions.items():
        travel = abs(np.diff(pixel))
        result["positions"][name] = {
            "changed_steps_at_identical_position": int((moved & (travel == 0)).sum()),
            "changed_steps_below_1px": int((moved & (travel < 1)).sum()),
            "median_travel_per_changed_step_px": float(np.median(travel[moved]))
            if moved.any()
            else None,
        }
    return result


def summarize(windows):
    # Each NaN separator breaks adjacency at a score boundary even across adjacent trials.
    for _, _, t, _, belt, polar in windows:
        if (
            not len(t)
            or belt.shape != t.shape
            or polar.shape != t.shape
            or not np.allclose(np.diff(t), 1 / HZ, rtol=0, atol=1e-6)
        ):
            raise ValueError(
                "Expected paired traces on a regular 10 Hz clock in each window"
            )
    series = [np.concatenate([np.r_[w[i], np.nan] for w in windows]) for i in (4, 5)]
    series = [np.where(np.isfinite(y), y, np.nan) for y in series]
    positions = [
        {name: meter_positions(y, scale) for name, scale in SCALES.items()}
        for y in series
    ]
    belt, polar = series
    delta = polar - belt
    different = np.abs(delta) > EPS
    crossed = (
        different[:-1] & different[1:] & (np.sign(delta[:-1]) != np.sign(delta[1:]))
    )
    under = (belt <= LOW) & (polar <= LOW)
    over = (belt >= HIGH) & (polar >= HIGH)
    overlap = {}
    for name in SCALES:
        same = positions[0][name] == positions[1][name]
        overlap[name] = {
            "unequal_levels_at_same_position": int((different & same).sum()),
            "crossings_coincident_at_both_ticks": int(
                (crossed & same[1:] & same[:-1]).sum()
            ),
        }
    return {
        "windows": len(windows),
        "paired_ticks": int(np.isfinite(delta).sum()),
        **{
            name: levels_report(series[i], positions[i], longest_pin(windows, i))
            for i, name in enumerate(("vernier", "polar"))
        },
        "strict_order_crossings": int(crossed.sum()),
        "unequal_levels_together_below": int((different & under).sum()),
        "unequal_levels_together_above": int((different & over).sum()),
        "overlap": overlap,
    }


def report(data, replay):
    files = sorted(data.glob("*/metadata.json"))
    trials = [t for t in load_trials(replay) if t.repeat in (5, 6)]
    if len(files) != 2 or len(trials) != 24:
        raise ValueError("Expected both original pilots and 24 reserved trials")
    pilots = {}
    for p, file in enumerate(files, 1):
        windows = list(
            display_windows(
                read_recording(file.parent), [t for t in trials if t.pilot == p]
            )
        )
        pilots[p] = {
            group: summarize([w for w in windows if group == "all" or w[0] == group])
            for group in ("reserved", "breaks", "final", "all")
        }
    return {
        "scope": "Counterfactual software coordinates from simultaneous 10 Hz levels, without display swaps, timing delay or physical pixels measured. Each signal is evaluated as the sole input. Starts are original markers.",
        "settings": {
            "inputs": "Full-precision matched-timing Polar output and calibrated native Vernier force interpolated on the same Polar ticks (maximum belt bracket 0.30 s). Reserved trials use their original published score spans.",
            "input_bounds": [LOW, HIGH],
            "window_height_logical_px": WINDOW_HEIGHT,
            "meter_height_logical_px": METER_PX,
            "anchor_0_to_1_logical_px": {
                k: float(abs(np.diff(meter_positions((0.0, 1.0), s))[0]))
                for k, s in SCALES.items()
            },
            "change_epsilon_setup_spans": EPS,
            "clock": "Clock seconds are the original synchronized LSL timeline; elapsed seconds start at the tracking or rest marker.",
            "pin": "Consecutive ticks on or beyond the same edge in one window. Above/below counts exclude exact equality. Duration is elapsed time between first and last ticks, with nominal n/10 coverage also reported.",
            "crossing": "Strict reversal of the signed Polar minus Vernier order across adjacent ticks. Exact ties are excluded. Identical pixel positions refer to continuous Qt logical coordinates before rasterization.",
        },
        "pilots": pilots,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
