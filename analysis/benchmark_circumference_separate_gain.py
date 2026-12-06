# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pandas==3.0.1", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare monotone one- and two-input maps with torso tape recordings."""

import argparse
import json
from dataclasses import dataclass
from itertools import pairwise, product
from pathlib import Path

import numpy as np
from benchmark_circumference_baselines import (
    HZ,
    aligned_channels,
    compare,
    complete_cycles,
    first_acquisition,
    pressure_windows,
    virtual_polar,
)
from benchmark_circumference_linkage import median_or_none
from benchmark_circumference_motion_gain import (
    GAIN_METRICS,
    MOUNT,
    add_level_metrics,
    common_readouts,
    level_samples,
    summarize_candidates,
)
from benchmark_circumference_transfer import SETUP_END, SETUP_START, source_recordings
from scipy.optimize import nnls
from score_wearer_control import waveform
from threadpoolctl import threadpool_limits

BASE = "equal weight"
TAPES = ("100% chest", "0% chest")
FEATURES = ("single curve", "separate linear", "separate curves", "conditional curves")
TARGETS = ("level only", "level and changes")
CONFIGS = tuple(product(FEATURES, TARGETS))
NAMES = (BASE, *(f"{family} · {target}" for family, target in CONFIGS))
KNOTS = np.array([-1.0, -0.5, 0.0, 0.5, 1.0, 2.0])
TAPE_GAIN_FLOOR = 0.10
RIDGE = 0.01


@dataclass(frozen=True)
class Recording:
    person: int
    time: np.ndarray
    baseline: np.ndarray
    tapes: np.ndarray
    reference: np.ndarray
    windows: tuple
    present: np.ndarray


def load_cohorts(archive):
    cohorts = {"raw tapes": [], "virtual Polar pair": []}
    for person, raw, processed in source_recordings(archive, rows=None):
        raw = first_acquisition(raw)
        channels = aligned_channels(raw, processed)
        if channels is None:
            continue
        time, pressure, tape, aeration = channels
        windows = pressure_windows(pressure)
        if windows is None:
            continue
        common = common_readouts(raw, time, tape, aeration)
        if common is None:
            continue
        mounted, reference, matched, bare = common
        present = matched & np.isfinite(mounted) & np.isfinite(reference)
        if compare(time, {BASE: mounted}, reference, windows, matched=present) is None:
            continue
        raw_tapes = np.column_stack([bare[name] for name in TAPES])
        cohorts["raw tapes"].append(
            Recording(person, time, bare[MOUNT], raw_tapes, reference, windows, present)
        )
        rotors = virtual_polar(time, raw, ratios=(2,), modes=TAPES)
        if rotors is not None:
            separate = np.column_stack([rotors[name] for name in TAPES])
            shared = present & np.isfinite(separate).all(axis=1)
            if (
                compare(time, {BASE: mounted}, reference, windows, matched=shared)
                is not None
            ):
                cohorts["virtual Polar pair"].append(
                    Recording(
                        person, time, mounted, separate, reference, windows, shared
                    )
                )
    return cohorts


def design_columns(baseline, tapes, family):
    """Use only nondecreasing basis functions of the observed level channels."""
    if family == "single curve":
        inputs = baseline[:, None]
        floor = 2 * TAPE_GAIN_FLOOR * baseline
    else:
        inputs = tapes
        floor = TAPE_GAIN_FLOOR * tapes.sum(axis=1)
        if family == "conditional curves":
            inputs = np.column_stack((tapes, tapes.min(axis=1), tapes.max(axis=1)))
    if family == "separate linear":
        return inputs, floor
    ramps = [np.clip(inputs, low, high) for low, high in pairwise(KNOTS)]
    return np.column_stack((inputs, *ramps)), floor


def prepare_design(record, family):
    columns, floor = design_columns(record.baseline, record.tapes, family)
    early = (record.time >= SETUP_START) & (record.time < SETUP_END)
    use = early & np.isfinite(columns).all(axis=1)
    return columns - np.median(columns[use], axis=0), floor - np.median(floor[use])


def changes(columns, target, record):
    """Gather turn excursions and trough-level shifts on development reference times."""
    baseline, raised, _ = record.windows
    settled = complete_cycles(record.reference, [baseline], record.present)[0]
    blocks = complete_cycles(record.reference, raised, record.present)
    cycles = [cycle for block in blocks for cycle in block]
    low, high, end = np.array(
        [(a, a + np.argmax(ref), b - 1) for a, b, ref in cycles]
    ).T
    turns = np.r_[columns[high] - columns[low], columns[high] - columns[end]]
    turn_ref = np.r_[target[high] - target[low], target[high] - target[end]]
    base = [a for a, _, _ in settled]
    base_columns = np.mean(columns[base], axis=0)
    base_target = np.mean(target[base])
    floors = [[a for a, _, _ in block] for block in blocks]
    shifted = np.array([columns[at].mean(axis=0) - base_columns for at in floors])
    shifted_ref = np.array([target[at].mean() - base_target for at in floors])
    return (turns, turn_ref), (shifted, shifted_ref)


def prepare(records):
    prepared = {}
    for index, record in enumerate(records):
        take = level_samples(record.reference, record.windows, record.present)
        for family in FEATURES:
            columns, floor = prepare_design(record, family)
            target = record.reference - floor
            prepared[index, family] = (
                columns,
                floor,
                take,
                (columns[take], target[take]),
                changes(columns, target, record),
            )
    return prepared


def fit(prepared, training, family, target):
    blocks = []
    for i in training:
        _, _, _, levels, contrasts = prepared[i, family]
        evidence = (levels, *contrasts) if target == "level and changes" else (levels,)
        for x, y in evidence:
            weight = np.sqrt(len(x) * len(evidence))
            blocks.append((x / weight, y / weight))
    a = np.vstack([x for x, _ in blocks])
    b = np.concatenate([y for _, y in blocks])
    penalty = np.eye(a.shape[1]) * np.sqrt(RIDGE)
    return nnls(np.vstack((a, penalty)), np.r_[b, np.zeros(len(penalty))])[0]


def evaluate(record, prepared, index, weights):
    candidates = {BASE: record.baseline}
    for name, spec in zip(NAMES[1:], CONFIGS, strict=True):
        columns, floor, *_ = prepared[index, spec[0]]
        candidates[name] = floor + columns @ weights[spec]
    row = compare(
        record.time,
        candidates,
        record.reference,
        record.windows,
        matched=record.present,
    )
    add_level_metrics(row, candidates, record.reference, record.windows, record.present)
    return row


def relative_gain_error(row):
    return max(
        abs(np.log(row[key])) if row[key] > 0 else np.inf for key in GAIN_METRICS
    )


def best_common_gain(row):
    """Find the positive multiplier minimizing the largest absolute gain error."""
    gains = np.array([row[key] for key in GAIN_METRICS])
    low, high = gains.min(), gains.max()
    if low <= 0:
        return None
    multiplier = 2 / (low + high)
    return {
        "multiplier": float(multiplier),
        "worst_gain_error": float((high - low) / (high + low)),
        "scaled_gains": dict(
            zip(GAIN_METRICS, (gains * multiplier).tolist(), strict=True)
        ),
    }


def choose(scores):
    base = scores[BASE]
    eligible = [
        name
        for name, score in scores.items()
        if all(
            score[key] >= base[key] - 0.02
            for key in ("waveform_r", "peak_phase_locking")
        )
        and all(
            score[key] <= base[key] + 0.10
            for key in ("peak_mae", "trough_mae", "settled_change_mae")
        )
        and relative_gain_error(score) <= relative_gain_error(base) + 0.10
    ]
    return max(
        eligible,
        key=lambda name: (
            scores[name]["level_waveform_r"],
            -relative_gain_error(scores[name]),
        ),
    )


def hindsight(prepared, records, reserved):
    bounds = {}
    for family in FEATURES:
        correlations = []
        for i in reserved:
            columns, _, take, *_ = prepared[i, family]
            design = columns[take] - columns[take].mean(axis=0)
            reference = records[i].reference[take]
            weights, _ = nnls(design, reference - reference.mean())
            score = waveform(reference, design @ weights)["signed_r"]
            correlations.append(0 if score is None else score)
        bounds[family] = {
            "median_r": median_or_none(correlations),
            "people_at_least_0_90": int(sum(r >= 0.90 for r in correlations)),
        }
    return bounds


def simulation(family, weights):
    # Reach each held level once from above and once from below.
    states = np.array(
        [
            [2.0, 2.0],
            [1.50, 1.50],
            [-0.40, -0.40],
            [1.50, 1.50],
            [1.56, 1.50],
            [1.50, 1.56],
            [1.62, 1.38],
            [-0.80, -0.80],
            [-0.40, -0.40],
            [-0.34, -0.40],
            [-0.40, -0.34],
        ]
    )
    tapes = np.repeat(states, 4 * HZ, axis=0)
    motion = tapes.mean(axis=1)
    columns, floor = design_columns(motion, tapes, family)
    if weights is None:
        output = motion
    else:
        zero_columns, _ = design_columns(np.zeros(1), np.zeros((1, 2)), family)
        output = floor + (columns - zero_columns) @ weights
    holds = output.reshape(len(states), 4 * HZ)
    held = holds[:, -1]
    return {
        "largest_held_drift": float(np.max(np.ptp(holds, axis=1))),
        "repeat_high_disagreement": float(abs(held[1] - held[3])),
        "repeat_low_disagreement": float(abs(held[2] - held[8])),
        "high_chest_rise": float(held[4] - held[3]),
        "high_waist_rise": float(held[5] - held[3]),
        "low_chest_rise": float(held[9] - held[8]),
        "low_waist_rise": float(held[10] - held[8]),
        "fixed_sum_redistribution": float(held[6] - held[3]),
    }


def summarize_cohort(records):
    training = [i for i, record in enumerate(records) if record.person % 3 == 0]
    reserved = [i for i, record in enumerate(records) if record.person % 3 != 0]
    if len(training) < 3 or not reserved:
        return None
    prepared = prepare(records)
    leave_out = []
    for held in training:
        remaining = [i for i in training if i != held]
        weights = {spec: fit(prepared, remaining, *spec) for spec in CONFIGS}
        leave_out.append(evaluate(records[held], prepared, held, weights))
    development = summarize_candidates(leave_out, NAMES)
    selected = choose(development["methods"])
    weights = {spec: fit(prepared, training, *spec) for spec in CONFIGS}
    scores = summarize_candidates(
        [evaluate(records[i], prepared, i, weights) for i in reserved], NAMES
    )
    finalist = dict(zip(NAMES[1:], CONFIGS, strict=True)).get(selected)
    return {
        "development": development,
        "reserved": scores,
        "selected": selected,
        "reserved_gain_diagnostic": {
            name: best_common_gain(row) for name, row in scores["methods"].items()
        },
        "hindsight_bounds": hindsight(prepared, records, reserved),
        "simulated_selected": simulation(finalist[0], weights[finalist])
        if finalist
        else simulation("single curve", None),
        "simulated_models": {
            name: simulation(spec[0], weights[spec])
            for name, spec in zip(NAMES[1:], CONFIGS, strict=True)
        },
    }


def report(archive):
    return {
        name: summarize_cohort(records)
        for name, records in load_cohorts(archive).items()
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.archive), indent=2, allow_nan=False))
