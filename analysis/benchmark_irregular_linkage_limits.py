# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "pyxdf==1.17.5", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Separate timing, support motion, and reference disagreement in irregular breathing."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
from benchmark_combined_linkage import ROTOR_AXIS
from benchmark_circumference_linkage import median_or_none
from benchmark_feedback_gain_curve import monotone_ceiling
from benchmark_linkage_axis import (
    MIN_SETUP_ANGLE,
    MIN_VISIBLE_G,
    SOURCE_HZ,
    anchor,
    on_clock,
    optical_trials,
    raw_linkage,
    read_linkage,
    virtual_gravity,
)
from benchmark_optical_linkage import path_lengths, relative_angle
from benchmark_optical_placement import shape_frame
from polar_signal_processing import ema
from scipy.spatial.transform import Rotation
from score_wearer_control import (
    cycle_intervals,
    cycle_score,
    native_pace_changes,
    waveform,
)
from threadpoolctl import threadpool_limits

SETUP_S = 30
MIN_EXCURSION = 0.20
MAX_GAP_S = 0.15
SHIFT_TICKS = 6
DEPTH_SPLIT_SPANS = 0.50
PERIOD_SPLIT_S = 3.0


def shifted_static_bound(reference, estimate):
    """Use a common trimmed sample set for each retrospective constant shift."""
    n = SHIFT_TICKS
    unavailable = {"same_time_r": None, "shifted_r": None, "shift_s": None}
    if len(estimate) < 2 * n + 3:
        return unavailable
    offsets = np.arange(-n, n + 1)
    shifted = np.lib.stride_tricks.sliding_window_view(estimate, len(offsets))
    middle = reference[n:-n]
    valid = np.isfinite(middle) & np.isfinite(shifted).all(axis=1)
    middle, shifted = middle[valid], shifted[valid]
    if len(middle) < 3 or np.ptp(middle) <= 1e-10:
        return unavailable
    bound = [
        monotone_ceiling(v, middle) if np.ptp(v) > 1e-10 else None for v in shifted.T
    ]
    usable = [i for i, value in enumerate(bound) if value is not None]
    best = max(usable, key=lambda i: (bound[i], -abs(offsets[i]))) if usable else None
    return {
        "same_time_r": bound[n],
        "shifted_r": bound[best] if best is not None else None,
        "shift_s": float(offsets[best] / 10) if best is not None else None,
    }


def breath_scores(time, reference, estimate, cycles):
    result = []
    for left, peak, right in cycles:
        rise, fall = reference[peak] - reference[[left, right]]
        if min(rise, fall) < MIN_EXCURSION:
            continue
        interval = slice(left, right + 1)
        covered = bool(np.isfinite(estimate[interval]).all())
        up, down = estimate[peak] - estimate[[left, right]]
        result.append(
            {
                "left": int(left),
                "right": int(right),
                "depth": float((rise + fall) / 2),
                "period_s": float(time[right] - time[left]),
                "covered": covered,
                "r": waveform(reference[interval], estimate[interval])["signed_r"]
                if covered
                else None,
                "rise_gain": float(up / rise) if covered else None,
                "fall_gain": float(down / fall) if covered else None,
                "output_depth": float((up + down) / 2) if covered else None,
            }
        )
    return result


def depth_changes(rows):
    changes = []
    for before, after in pairwise(rows):
        change = after["depth"] - before["depth"]
        if before["right"] != after["left"] or abs(change) < MIN_EXCURSION:
            continue
        output = (
            after["output_depth"] - before["output_depth"]
            if before["covered"] and after["covered"]
            else None
        )
        changes.append(output / change if output is not None else None)
    signed = [gain for gain in changes if gain is not None]
    return {
        "eligible": len(changes),
        "covered": len(signed),
        "correct_direction": sum(gain > 0 for gain in signed),
        "median_gain": median_or_none(signed),
    }


def fit_level(values, setup, *, minimum, smoothing):
    leveled, span = anchor(values, setup)
    if not np.isfinite(span) or span < minimum:
        return np.full(len(values), np.nan)
    return ema(leveled / span, 0.25) if smoothing else leveled / span


def signals(xyz, biopac):
    grid = xyz.T[:, :48].reshape(-1, 4, 4, 3)
    native = np.arange(len(grid)) / SOURCE_HZ
    clock = 0.35 + np.arange(int((len(grid) / SOURCE_HZ - 1) * 10)) / 10
    indices = np.rint(clock * SOURCE_HZ).astype(int)
    setup = clock < SETUP_S
    pre = native < SETUP_S
    frame = shape_frame(grid[:, 1:3, 1:3])
    steady = Rotation.from_matrix(frame[pre]).mean().as_matrix()
    gravity, _ = virtual_gravity(grid, pre, 0)
    path = path_lengths(grid)["along_2"]
    travel = path - np.median(path[pre])
    output = {
        "immediate length": fit_level(
            travel[indices], setup, minimum=0.25, smoothing=False
        )
    }
    for name, mount, smoothing in (
        ("mounted", frame, True),
        ("stabilized", steady, True),
        ("stabilized without display smoothing", steady, False),
    ):
        raw = raw_linkage(mount, gravity, travel, ROTOR_AXIS)
        angle, visible = read_linkage(
            on_clock(raw, len(clock), quantized=True, bundle=18, tail_samples=3),
            ROTOR_AXIS,
        )
        if np.quantile(visible[setup], 0.05) < MIN_VISIBLE_G:
            output[name] = np.full(len(clock), np.nan)
        else:
            output[name] = fit_level(
                relative_angle(angle, angle[0]),
                setup,
                minimum=MIN_SETUP_ANGLE,
                smoothing=smoothing,
            )
    references = {
        "electrical strain": biopac[1, indices],
        "optical belt markers": xyz[[56, 59]][:, indices].mean(axis=0),
    }
    references = {
        name: fit_level(v, setup, minimum=1e-8, smoothing=True)[~setup]
        for name, v in references.items()
    }
    return clock[~setup], references, {name: v[~setup] for name, v in output.items()}


def score(time, reference, estimate):
    cycles = cycle_intervals(time, reference, MIN_EXCURSION, MAX_GAP_S)
    rows = breath_scores(time, reference, estimate, cycles)
    native = np.column_stack((time, estimate, np.zeros(len(time))))
    return {
        **waveform(reference, estimate),
        **cycle_score(time, reference, estimate, MIN_EXCURSION, max_gap=MAX_GAP_S),
        "static_bound": shifted_static_bound(reference, estimate),
        "depth_changes": depth_changes(rows),
        "pace_changes": native_pace_changes(
            time, cycles, native, MIN_EXCURSION, MAX_GAP_S
        ),
        "cycles": rows,
    }


def median_metric(rows, field):
    return median_or_none([row[field] for row in rows if row[field] is not None])


def summarize(samples):
    cycles = [row for trial in samples for row in trial["cycles"]]
    bins = {
        "shallow": [c for c in cycles if c["depth"] < DEPTH_SPLIT_SPANS],
        "deeper": [c for c in cycles if c["depth"] >= DEPTH_SPLIT_SPANS],
        "faster": [c for c in cycles if c["period_s"] < PERIOD_SPLIT_S],
        "slower": [c for c in cycles if c["period_s"] >= PERIOD_SPLIT_S],
    }
    return {
        **{
            field: median_metric(samples, field)
            for field in (
                "signed_r",
                "phase_locking",
                "coverage",
                "peak_mae",
                "trough_mae",
            )
        },
        "static_bound": {
            field: median_metric([s["static_bound"] for s in samples], field)
            for field in ("same_time_r", "shifted_r")
        },
        "at_least_0p90_shifted": sum(
            (s["static_bound"]["shifted_r"] or -1) >= 0.9 for s in samples
        ),
        "pace_changes": {
            field: sum(trial["pace_changes"][field] for trial in samples)
            for field in ("eligible", "recovered", "false_changes")
        },
        "depth_changes": {
            field: sum(trial["depth_changes"][field] for trial in samples)
            for field in ("eligible", "covered", "correct_direction")
        },
        "breaths": {
            label: {
                "eligible": len(rows),
                "covered": sum(row["covered"] for row in rows),
                **{
                    key: median_metric(rows, key)
                    for key in ("r", "rise_gain", "fall_gain")
                },
            }
            for label, rows in bins.items()
        },
    }


def report(archive):
    records = {}
    for number, xyz, biopac in optical_trials(archive):
        time, references, estimates = signals(xyz, biopac)
        trial = {
            name: {
                method: score(time, ref, estimate)
                for method, estimate in estimates.items()
            }
            for name, ref in references.items()
        }
        trial["reference_agreement"] = waveform(
            references["electrical strain"], references["optical belt markers"]
        )["signed_r"]
        records[number] = trial
    if not records:
        raise ValueError("No aligned optical and BIOPAC recordings")
    first = next(iter(records.values()))
    comparison = {
        name: {
            method: summarize([trial[name][method] for trial in records.values()])
            for method in first[name]
        }
        for name in ("electrical strain", "optical belt markers")
    }
    return {
        "trials": len(records),
        "references_r": median_metric(records.values(), "reference_agreement"),
        "summary": comparison,
        "recordings": records,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    with threadpool_limits(1):
        print(json.dumps(report(cli.parse_args().archive), indent=2, allow_nan=False))
