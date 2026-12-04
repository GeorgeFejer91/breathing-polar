# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare fixed-scale level changes across recorded cue boundaries and adjacent rests.

Cue on/off denote the first and last published target samples, not measured display
flips. Each change subtracts the preceding four-second median from the following
four-second median on the continuous paired clock. The named rest comparisons
also retain the time gap between their two windows. The initial pre-baseline and
first trial precede or contain setup and are never scored.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from benchmark_paired_breaths import difference_scores
from benchmark_paired_deviations import DEPTH_FLOOR
from benchmark_pilot_baselines import prepare_baselines
from benchmark_polar_correlation import CONDITIONS
from benchmark_repeat_setup import repeat_setup_readouts
from benchmark_rest_breaks import rest_breaks
from polar_repeat_setup import HZ, MATCHED_TIMING
from reconstruct_pilot_feedback import ROOT, read_recording
from threadpoolctl import threadpool_limits

WINDOW_S = 4
METHODS = (MATCHED_TIMING, "completed-packet history")


def cue_windows(stamps, trials):
    """Associate first/last recorded target samples with their original tracking trial."""
    if not len(stamps) or np.any(np.diff(stamps) <= 0):
        raise ValueError("Expected strictly ordered target samples")
    runs = np.split(stamps, np.flatnonzero(np.diff(stamps) > 1) + 1)
    if len(runs) != len(trials):
        raise ValueError("Expected a single continuous target stream within each trial")
    windows = {}
    previous_end = -np.inf
    for (number, _, _, start, stop), run in zip(trials, runs, strict=True):
        first, last = map(float, (run[0], run[-1]))
        if not (
            first <= start < last <= stop
            and stop - last < 0.1
            and last - first >= WINDOW_S
        ):
            raise ValueError(
                "Target samples disagree with the marked tracking interval"
            )
        if first - previous_end < WINDOW_S:
            raise ValueError(
                "Target-free interval is too short for a transition window"
            )
        windows[number] = (first, last)
        previous_end = last
    return windows


def window_levels(clock, values, start):
    """Require every 10 Hz tick for each reported level; never join across dropout."""
    lo, hi = np.searchsorted(clock, [start, start + WINDOW_S])
    ticks = clock[lo:hi]
    block = values[lo:hi]
    if len(ticks) != WINDOW_S * HZ or not np.allclose(
        np.diff(ticks), 1 / HZ, rtol=0, atol=1e-7
    ):
        raise ValueError("Incomplete 10 Hz transition window")
    return [
        float(np.median(column)) if np.isfinite(column).all() else None
        for column in block.T
    ]


def events(streams, pilot):
    timeline, belt = prepare_baselines(streams)
    _, raw_mg, rate = streams["Accelerometer"]
    waves, _ = repeat_setup_readouts(timeline, raw_mg, motion_rate=rate)
    values = np.column_stack((belt, *(waves[name] for name in METHODS)))
    trials = timeline.windows
    cues = streams["stim"][0]
    bounds = cue_windows(cues, trials)
    rest = rest_breaks(*streams["markers"][:2], trials, cues)
    counts = Counter()
    trial_info = {}
    rows = []

    def add(phase, number, before_end, after_start):
        if after_start < before_end:
            raise ValueError("Transition windows overlap")
        before = window_levels(timeline.clock, values, before_end - WINDOW_S)
        after = window_levels(timeline.clock, values, after_start)
        change = [
            None if a is None or b is None else b - a
            for a, b in zip(before, after, strict=True)
        ]
        condition, repeat = trial_info[number]
        rows.append(
            {
                "pilot": pilot,
                "trial": number,
                "condition": condition,
                "repeat": repeat,
                "phase": phase,
                "gap_s": float(after_start - before_end),
                "before": before,
                "after": after,
                "change": change,
            }
        )

    for number, condition, _, _, _ in trials:
        counts[condition] += 1
        trial_info[number] = (condition, counts[condition])
        if number == 1:  # Both methods use the first paced trial for setup.
            continue
        start, stop = bounds[number]
        add("cue_on", number, start, start)
        add("cue_off", number, stop, stop)
    if list(trial_info) != list(range(1, 37)) or counts != {k: 6 for k in CONDITIONS}:
        raise ValueError(
            "Expected 36 ordered trials with six repetitions of each condition"
        )
    for number, start, stop, _ in rest:
        add("cue_to_block_rest", number, bounds[number][1], start)
        add("block_rest_to_cue", number + 1, stop, bounds[number + 1][0])
    number = trials[-1][0]
    add(
        "cue_to_final_baseline",
        number,
        bounds[number][1],
        timeline.periods["post_baseline"][0],
    )
    countdown = [float(a - bounds[n][0]) for n, _, _, a, _ in trials]
    cue_end = [float(b - bounds[n][1]) for n, _, _, _, b in trials]
    return rows, {
        "first_target_to_tracking_start_s": [min(countdown), max(countdown)],
        "last_target_to_tracking_end_s": [min(cue_end), max(cue_end)],
    }


def summary(rows):
    changes = np.array([row["change"] for row in rows], dtype=float)
    known = changes[np.isfinite(changes[:, 0])]
    material = np.abs(known[:, 0]) + 1e-9 >= DEPTH_FLOOR
    scores = {}
    for i, method in enumerate(METHODS, 1):
        scores[method] = difference_scores(
            known[:, 0], known[:, i], DEPTH_FLOOR, DEPTH_FLOOR
        )
    gaps = [row["gap_s"] for row in rows]
    return {
        "opportunities": len(rows),
        "reference_available": len(known),
        "material_belt_rises": int((material & (known[:, 0] > 0)).sum()),
        "material_belt_falls": int((material & (known[:, 0] < 0)).sum()),
        "gap_s_range": [min(gaps), max(gaps)],
        "methods": scores,
    }


def report(data):
    files = sorted(data.glob("*/metadata.json"))
    if len(files) != 2:
        raise ValueError("Expected both original pilot recordings")
    rows, timing = [], {}
    for pilot, file in enumerate(files, 1):
        records, timing[pilot] = events(read_recording(file.parent), pilot)
        rows.extend(records)
    groups = {}
    for phase in dict.fromkeys(row["phase"] for row in rows):
        matches = [r for r in rows if r["phase"] == phase]
        selections = {phase: matches}
        if phase in ("cue_on", "cue_off"):
            selections[phase + "_reserved"] = [
                r for r in matches if r["repeat"] in (5, 6)
            ]
        for name, selected in selections.items():
            groups[name] = {"both": summary(selected)}
            for pilot in (1, 2):
                groups[name][f"pilot{pilot}"] = summary(
                    [r for r in selected if r["pilot"] == pilot]
                )
    return {
        "window_s": WINDOW_S,
        "level_columns": ["Vernier", *METHODS],
        "material_change": DEPTH_FLOOR,
        "timing": timing,
        "events": rows,
        "groups": groups,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    with threadpool_limits(1):
        print(json.dumps(report(cli.parse_args().data), indent=2, allow_nan=False))
