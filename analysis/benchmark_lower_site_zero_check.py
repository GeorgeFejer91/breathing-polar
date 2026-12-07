# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5", "scipy==1.17.0", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Replay a Polar-only height check applied once before a block."""

import argparse
import json
from functools import partial
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

import numpy as np
from benchmark_adaptive_feedback import read_pilots, recorded_rest_blocks, summarize
from benchmark_chest_array import DEVELOPMENT, RESERVED, SOURCE_EXCLUSIONS, WINDOW
from benchmark_lower_site_pilot_replay import (
    MARKED_LEAD_READOUT,
    build_levels,
)
from benchmark_lower_site_pilot_replay import (
    NAMES as PILOT_NAMES,
)
from benchmark_lower_site_posture_budget import TOLERANCE, prepare, waveform
from benchmark_marked_rest_offset import interval
from benchmark_volitional_feedback import OUTCOMES, vernier_scores
from polar_rest_adjustment import cycle_height_adjustment
from polar_signal_processing import HZ
from reconstruct_pilot_feedback import ROOT
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from threadpoolctl import threadpool_limits

NAMES = (
    "current scale",
    "rest median",
    "one low",
    "two agreeing lows",
    "cycle midpoint",
    "agreeing cycle landmarks",
    "two-cycle mean midpoint",
    "two agreeing cycles",
)
ARRAY_MARK_S = 15
ARRAY_TRACK_S = 25


Cycle = tuple[float, float, float]


class Marks(NamedTuple):
    median: float | None
    latest: float | None
    repeated: float | None
    cycle: Cycle | None = None
    cycle_pair: tuple[Cycle, Cycle] | None = None


def capture_mark(clock, source, start, stop, tracking_start):
    """Use only the completed capture to find proxy low and high breathing marks."""
    if stop > tracking_start:
        return None
    try:
        values = source[interval(clock, start, stop)]
    except ValueError:
        return None
    if not np.isfinite(values).all():
        return None
    # This smoothing is confined to the completed capture. Tracking is untouched.
    smooth = gaussian_filter1d(values, 1)
    minima, _ = find_peaks(-smooth, prominence=0.08, distance=2 * HZ)
    minima = minima[(minima >= 2) & (minima < len(values) - 2)]
    troughs = [float(np.median(values[i - 2 : i + 3])) for i in minima[-2:]]
    repeated = (
        float(np.mean(troughs))
        if len(troughs) == 2 and abs(troughs[1] - troughs[0]) <= TOLERANCE
        else None
    )
    cycles = []
    if len(troughs) == 2:
        maxima, _ = find_peaks(smooth, prominence=0.08, distance=2 * HZ)
        for left, right in pairwise(minima[-3:]):
            inside = maxima[(maxima > left + 4) & (maxima < right - 4)]
            cycles.append(
                tuple(
                    float(np.median(values[i - 2 : i + 3]))
                    for i in (left, inside[0], right)
                )
                if len(inside) == 1
                else None
            )
    latest = cycles[-1] if cycles else None
    pair = tuple(cycles) if len(cycles) == 2 and None not in cycles else None
    return Marks(
        float(np.median(values)),
        troughs[-1] if troughs else None,
        repeated,
        latest,
        pair,
    )


def offsets(setup, mark):
    """Each available offset is fixed for the next block. Keep the setup on failure."""
    if setup is None or mark is None:
        return np.zeros(len(NAMES))
    midpoint, guarded = 0.0, 0.0
    if setup.cycle is not None and mark.cycle is not None:
        midpoint, agrees = cycle_height_adjustment(setup.cycle, mark.cycle, TOLERANCE)
        if agrees:
            guarded = midpoint
    pooled, repeat = 0.0, 0.0
    if setup.cycle_pair is not None and mark.cycle_pair is not None:
        changes = np.subtract(setup.cycle_pair, mark.cycle_pair)
        pooled = float(np.mean(changes @ [0.25, 0.5, 0.25]))
        if np.ptp(changes) <= TOLERANCE:
            repeat = pooled
    return np.array(
        [
            0.0,
            *(
                origin - current if origin is not None and current is not None else 0.0
                for origin, current in zip(setup[:3], mark[:3], strict=True)
            ),
            midpoint,
            guarded,
            pooled,
            repeat,
        ]
    )


def assemble_metrics(reference, source, shift):
    metrics = vernier_scores(reference, source[:, None] + shift)
    desired_offset = float(np.mean(reference - source))
    return np.column_stack(
        (metrics, abs(shift - desired_offset), (abs(shift) > 1e-9).astype(float))
    )


def array_results(folder):
    people = {}
    for participant in (*DEVELOPMENT, *RESERVED, *SOURCE_EXCLUSIONS):
        model, time, reference, stamps, packets = prepare(folder, participant)
        people[participant] = time, reference, waveform(model, time, stamps, packets)
    correlations = []
    for participant in DEVELOPMENT:
        time, reference, source = people[participant]
        later = (time >= WINDOW[1]) & (time < time[-1] - 1)
        correlations.append(np.corrcoef(reference[later], source[later])[0, 1])
    sign = np.copysign(1, np.median(correlations))
    records = {}
    available = {}
    for participant, (time, reference, source) in people.items():
        source = 0.5 + sign * (source - 0.5)
        setup = capture_mark(time, source, *WINDOW, tracking_start=WINDOW[1])
        blocks = []
        available[participant] = []
        for start in range(WINDOW[1], int(time[-1]), ARRAY_MARK_S + ARRAY_TRACK_S):
            begin = start + ARRAY_MARK_S
            end = begin + ARRAY_TRACK_S
            if end > time[-1]:
                break
            current = capture_mark(time, source, start, begin, begin)
            available[participant].append(
                (
                    current is not None and current.cycle_pair is not None,
                    setup is not None
                    and setup.cycle_pair is not None
                    and current is not None
                    and current.cycle_pair is not None,
                )
            )
            score = interval(time, begin, end)
            blocks.append(
                assemble_metrics(
                    reference[score], source[score], offsets(setup, current)
                )
            )
        records[participant] = np.stack(blocks)
    output = {"polarity_from_development": sign}
    for name, ids in (
        ("reserved", RESERVED),
        ("with_quality_exclusions_restored", (*RESERVED, *SOURCE_EXCLUSIONS)),
    ):
        rows = [records[i] for i in ids]
        # Weight wearers equally despite differences in recording duration.
        per_wearer = np.stack([np.mean(row, axis=0) for row in rows])
        center = np.median(per_wearer, axis=0)
        counts = np.sum([row[:, :, -1].sum(axis=0) for row in rows], axis=0)
        rmse = OUTCOMES.index("level_rmse")
        improvements = (per_wearer[:, :, rmse] < per_wearer[:, :1, rmse] - 1e-9).sum(
            axis=0
        )
        output[name] = {
            "wearers": len(ids),
            "scored_blocks": sum(map(len, rows)),
            "blocks_with_two_check_cycles": sum(
                int(row[0]) for i in ids for row in available[i]
            ),
            "blocks_with_two_setup_and_check_cycles": sum(
                int(row[1]) for i in ids for row in available[i]
            ),
            "methods": {
                recipe: {
                    **dict(zip(OUTCOMES, values[:-2], strict=True)),
                    "absolute_offset_error": values[-2],
                    "blocks_with_nonzero_offset": int(count),
                    "wearers_with_lower_rmse": int(improved),
                }
                for recipe, count, improved, values in zip(
                    NAMES, counts, improvements, center, strict=True
                )
            },
        }
    return output


def pilot_readouts(streams, timeline, parent, tracker, settings, *, availability):
    source = build_levels(streams, timeline, parent, tracker, settings)[
        :, PILOT_NAMES.index(MARKED_LEAD_READOUT)
    ]
    time, labels = streams["markers"][:2]
    starts = time[np.asarray(labels) == "baseline_start"]
    stops = time[np.asarray(labels) == "baseline_end"]
    windows = [
        (trial[0], start, stop, trial[-2], trial[-1])
        for start, stop, trial in zip(starts, stops, timeline.windows, strict=True)
    ]
    clock = timeline.clock
    setup_done = timeline.windows[settings["gain_setup_trial"] - 1][-1]
    setup_marks = [
        m
        for _, start, stop, begin, _ in windows
        if stop <= setup_done
        if (m := capture_mark(clock, source, start, stop, begin)) is not None
    ]
    setup = Marks(
        *(
            next((m[i] for m in setup_marks if m[i] is not None), None)
            for i in range(len(Marks._fields))
        )
    )
    bank = np.repeat(source[:, None], len(NAMES), axis=1)
    windows.extend(
        (None, start, start + 10, start + 10, end)
        for _, start, end in recorded_rest_blocks(streams, timeline)
        if end > start + 10
    )
    availability.clear()
    for number, start, stop, begin, end in windows:
        if start >= setup_done:
            mark = capture_mark(clock, source, start, stop, begin)
            if number is not None:
                available = mark is not None and mark.cycle_pair is not None
                availability[number] = (
                    available,
                    available and setup.cycle_pair is not None,
                )
            left, right = np.searchsorted(clock, (begin, end))
            bank[left:right] += offsets(setup, mark)
    return bank


def pilot_results():
    counts = np.zeros(len(NAMES), dtype=int)
    trials = 0
    available_counts = np.zeros(2, dtype=int)
    availability = {}

    def observe(trial, _ticks, _reference, readouts):
        nonlocal trials, counts
        if trial.repeat >= 5:
            trials += 1
            counts += np.any(abs(readouts - readouts[:, :1]) > 1e-9, axis=0)
            available_counts[:] += availability.get(trial.number, (False, False))

    pilots = read_pilots(
        ROOT / "data/xdf-csv",
        ROOT / "docs/replay",
        partial(pilot_readouts, availability=availability),
        chronological=True,
        observe_trial=observe,
        fixed_columns=tuple(range(len(NAMES))),
    )
    scored, rests = summarize(pilots, development=False, names=NAMES)
    width = np.concatenate([rest["motion"] for rest in rests])
    error = np.concatenate([rest["errors"] for rest in rests])
    for i, recipe in enumerate(NAMES):
        scored[recipe].update(
            trials_with_nonzero_offset=int(counts[i]),
            quiet_joint_pass=int(
                np.sum((width[:, i] <= TOLERANCE) & (error[:, i] <= TOLERANCE))
            ),
        )
    return {
        "trials": trials,
        "trials_with_two_check_cycles": int(available_counts[0]),
        "trials_with_two_setup_and_check_cycles": int(available_counts[1]),
        "methods": scored,
    }


def simulation():
    time = np.arange(161) / HZ
    breath = 0.50 - 0.30 * np.cos((time - 1) * (2 * np.pi / 5))
    held = np.repeat([1.35, 1.47, -0.35, -0.47], 4 * HZ)
    setup = capture_mark(time, breath, 0, 15, 15)
    output = {}
    last_low_change = 0.18 * np.clip(time - 8.5, 0, 1)
    last_cycle_change = 0.18 * np.clip((time - 4.7) / 0.8, 0, 1)
    for name, marks, tracking_bias in (
        ("sensor shifted by 0.25", breath + 0.25, 0.25),
        (
            "sensor shift and all breathing levels 0.18 higher during the check",
            breath + 0.43,
            0.25,
        ),
        (
            "sensor shift and just the last low was 0.18 higher",
            breath + 0.25 + last_low_change,
            0.25,
        ),
        (
            "sensor shift and larger breaths with the same low level",
            0.20 + 1.75 * (breath - 0.20) + 0.25,
            0.25,
        ),
        (
            "no sensor shift and the last low was 0.18 higher",
            breath + last_low_change,
            0.0,
        ),
        (
            "no sensor shift and the last full cycle was 0.18 higher",
            breath + last_cycle_change,
            0.0,
        ),
        (
            "no sensor shift and larger breaths with the same low level",
            0.20 + 1.75 * (breath - 0.20),
            0.0,
        ),
    ):
        shift = offsets(setup, capture_mark(time, marks, 0, 15, 15))
        assessed = held[:, None] + tracking_bias + shift
        absolute_error = np.mean(abs(assessed - held[:, None]), axis=0)
        output[name] = {
            recipe: {
                "applied_offset": float(delta),
                "hold_mae": float(mae),
                "small_adjustment_gain": float((column[4 * HZ] - column[0]) / 0.12),
            }
            for recipe, delta, mae, column in zip(
                NAMES, shift, absolute_error, assessed.T, strict=True
            )
        }
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "directory", type=Path, help="directory with the original Munck v2 MAT files"
    )
    cli.add_argument(
        "--pilots",
        action="store_true",
        help="also replay the original native H10 packets",
    )
    args = cli.parse_args()
    with threadpool_limits(1):
        result = {
            "chest_array": array_results(args.directory),
            "simulated_holds": simulation(),
        }
        if args.pilots:
            result["pilot"] = pilot_results()
    print(json.dumps(result, indent=2, allow_nan=False))
