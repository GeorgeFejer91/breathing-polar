# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Transfer a frozen breathing measurement from rest to RespiBAN treadmill trials."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from benchmark_chest_array import (
    BOUNDED_LEAD,
    block_means,
    paired_depth_correlations,
    timing_adjustments,
)
from benchmark_volitional_feedback import OUTCOMES, vernier_scores
from polar_repeat_setup import unit
from polar_signal_processing import HZ, ema
from reconstruct_pilot_feedback import PACKET_SAMPLES, previous_indices
from threadpoolctl import threadpool_limits

SOURCE_HZ = 400
MODELED_HZ = 200
TAIL = 24
MOTION_HISTORY = 6 * MODELED_HZ
CONDITIONS = ("resting", "free_breathing", "3:2", "4:1")
METHODS = (
    "120 ms direct",
    "120 ms lead",
    "slower smoothing",
    "stride mean",
    "stride mean with lead",
    "stride template with lead",
)


def fit_stride(magnitude):
    """Detect a repeat in six seconds of arrived radial acceleration, in mg."""
    values = magnitude.reshape(-1, 5).mean(axis=1)
    values -= values.mean()
    if np.std(values) < 8:
        return None
    rate = MODELED_HZ / 5
    lags = np.arange(round(0.65 * rate), round(1.50 * rate) + 1)
    agreement = np.array(
        [
            np.dot(values[:-lag], values[lag:])
            / np.sqrt(
                np.dot(values[:-lag], values[:-lag])
                * np.dot(values[lag:], values[lag:])
            )
            for lag in lags
        ]
    )
    best = int(np.argmax(agreement))
    return int(5 * lags[best]) if agreement[best] >= 0.5 else None


def tail_indices(ends):
    return ends[:, None] - np.arange(TAIL - 1, -1, -1)


def subtract_repeating_motion(samples, ends, stride):
    """Use four earlier cycles to estimate a zero-mean motion template."""
    end = ends[0] + 1
    cycles = samples[end - 4 * stride : end].reshape(4, stride, 3)
    template = (cycles - cycles.mean(axis=1, keepdims=True)).mean(axis=0)
    tail = tail_indices(ends)
    return (samples[tail] - template[(tail - end) % stride]).mean(axis=1)


def reduce_periodic_motion(samples, ends, direct):
    magnitude = np.linalg.norm(samples, axis=1)
    widths = np.full(len(ends), TAIL)
    cleaned = direct.copy()
    # Refresh the stride estimate roughly once per second using complete packets.
    for i in range(0, len(ends), 6):
        end = ends[i] + 1
        if end >= MOTION_HISTORY:
            stride = fit_stride(magnitude[end - MOTION_HISTORY : end])
            if stride is not None:
                widths[i : i + 6] = stride
                cleaned[i : i + 6] = subtract_repeating_motion(
                    samples, ends[i : i + 6], stride
                )
    sums = np.vstack((np.zeros(3), np.cumsum(samples, axis=0)))
    means = (sums[ends + 1] - sums[ends + 1 - widths]) / widths[:, None]
    return means, widths / MODELED_HZ, cleaned


def read_packets(folder, trial):
    path = folder / trial["respiration_file"]
    table = np.loadtxt(path, delimiter=",", skiprows=1)
    time, belt = table[:, :2].T
    if (
        float(trial["respiration_sample_rate_hz"]) != SOURCE_HZ
        or not np.isfinite(table).all()
        or not np.allclose(time, np.arange(len(time)) / SOURCE_HZ, rtol=0, atol=1e-6)
    ):
        raise ValueError(f"{path.name} requires finite synchronized 400 Hz samples")
    reference = block_means(belt, SOURCE_HZ // HZ)
    clock = time[
        SOURCE_HZ // HZ - 1 : len(reference) * (SOURCE_HZ // HZ) : SOURCE_HZ // HZ
    ]
    samples = np.rint(1000 * table[1::2, 2:5])
    ends = np.arange(PACKET_SAMPLES - 1, len(samples), PACKET_SAMPLES)
    stamps = time[2 * ends + 1]
    valid = clock >= stamps[0]
    direct = samples[tail_indices(ends)].mean(axis=1)
    stride, windows, cleaned = reduce_periodic_motion(samples, ends, direct)
    return clock[valid], reference[valid], stamps, direct, stride, windows, cleaned


def estimate(theta, clock, stamps, packets, hold_index, smooth, span, center_level):
    levels = (theta(packets) - center_level) / span
    base = (theta(ema(packets[hold_index], smooth)) - center_level) / span + 0.5
    lead = dict(timing_adjustments(clock, stamps, levels[:, None]))[BOUNDED_LEAD][:, 0]
    return base, base + lead


def angle(center, tangent, xyz):
    return np.arctan2(xyz @ tangent, xyz @ center)


def fit_rest(record):
    clock, _, stamps, direct = record[:4]
    setup = (clock >= 5) & (clock < 35)
    rows = ema(direct[previous_indices(stamps, clock)], 0.12)[setup]
    direction = unit(rows)
    center = unit(np.median(direction, axis=0))
    centered = direction - direction.mean(axis=0)
    tangent_plane = centered - (centered @ center)[:, None] * center
    _, _, axes = np.linalg.svd(tangent_plane, full_matrices=False)
    low, middle, high = np.quantile(angle(center, axes[0], rows), (0.05, 0.50, 0.95))
    return center, axes[0], high - low, middle


def belt_scale(record):
    clock, belt = record[:2]
    low, middle, high = np.quantile(
        belt[(clock >= 5) & (clock < 35)], (0.05, 0.50, 0.95)
    )
    return middle, high - low


def readouts(record, fit):
    clock, _, stamps, direct, stride, windows, cleaned = record
    center, tangent, span, midpoint = fit
    index = previous_indices(stamps, clock)

    def theta(xyz):
        return angle(center, tangent, xyz)

    base = estimate(theta, clock, stamps, direct, index, 0.12, span, midpoint)
    slow = (theta(ema(direct[index], 0.60)) - midpoint) / span + 0.5
    gait = estimate(theta, clock, stamps, stride, index, 0.12, span, midpoint)
    _, template_with_lead = estimate(
        theta, clock, stamps, cleaned, index, 0.12, span, midpoint
    )
    return np.column_stack((*base, slow, *gait, template_with_lead)), windows[index]


def recorded_walking(folder, trial, ticks):
    path = folder / trial["locomotion_file"]
    elapsed, cadence, active, coasting = np.loadtxt(
        path, delimiter=",", skiprows=1, usecols=(0, 2, 3, 5), unpack=True
    )
    walking = (active == 1) & (coasting == 0)
    edges = np.flatnonzero(np.diff(np.r_[False, walking, False])).reshape(-1, 2)
    first, stop = max(edges, key=lambda span: span[1] - span[0])
    delta = float(trial["locomotion_lsl_start_s"]) - float(
        trial["respiration_lsl_start_s"]
    )
    earlier = previous_indices(elapsed + delta, ticks)
    use = (ticks >= elapsed[first] + delta + 15) & (
        ticks < elapsed[stop - 1] + delta - 15
    )
    return use, cadence[earlier[use]]


def stopping_challenge():
    time = np.arange(24 * MODELED_HZ) / MODELED_HZ
    ends = np.arange(PACKET_SAMPLES - 1, len(time), PACKET_SAMPLES)
    stamps = time[ends]
    clock = np.arange(2, 24 * HZ) / HZ
    center, tangent = np.eye(3)[:2]
    span = 0.04
    results = {name: [] for name in METHODS}
    for level, change in ((1.35, 0.12), (-0.35, -0.12)):
        desired = level + change * np.clip((time - 16.5) / 0.4, 0, 1)
        tilt = span * (desired - 0.5)
        gravity = 1000 * (
            np.cos(tilt)[:, None] * center + np.sin(tilt)[:, None] * tangent
        )
        jerk = np.sin(2 * np.pi * time / 0.90) * (time < 12)
        samples = np.rint(gravity + jerk[:, None] * [55, 75, 0])
        direct = samples[tail_indices(ends)].mean(axis=1)
        stride, windows, cleaned = reduce_periodic_motion(samples, ends, direct)
        record = clock, np.zeros_like(clock), stamps, direct, stride, windows, cleaned
        wave, _ = readouts(record, (center, tangent, span, 0))
        first = (clock >= 12) & (clock < 13)
        fourth = (clock >= 15) & (clock < 16)
        after = (clock >= 21) & (clock < 23)
        for label, estimate in zip(METHODS, wave.T, strict=True):
            results[label].append(
                (
                    np.max(abs(estimate[first] - level)),
                    np.max(abs(estimate[fourth] - level)),
                    (np.median(estimate[after]) - level) / change,
                )
            )
    return {
        name: {
            "worst_first_second_error": float(np.max(values, axis=0)[0]),
            "worst_fourth_second_error": float(np.max(values, axis=0)[1]),
            "high_low_adjustment_gain": [float(row[2]) for row in values],
        }
        for name, values in results.items()
    }


def report(folder):
    with (folder / "trials.csv").open(newline="", encoding="utf-8-sig") as stream:
        all_trials = list(csv.DictReader(stream))
    subjects = sorted({trial["subject_id"] for trial in all_trials})
    trials = {(trial["subject_id"], trial["condition"]): trial for trial in all_trials}
    rest = {p: read_packets(folder, trials[p, "resting"]) for p in subjects}
    fits = {p: fit_rest(rest[p]) for p in subjects}
    rest_belt_scales = {p: belt_scale(rest[p]) for p in subjects[4:]}
    development = []
    for p in subjects[:4]:
        wave, _ = readouts(rest[p], fits[p])
        use = (rest[p][0] >= 40) & (rest[p][0] < rest[p][0][-1] - 15)
        development.append(
            (fits[p][1], np.corrcoef(rest[p][1][use], wave[use, 0])[0, 1])
        )

    axes = np.vstack((np.eye(3), -np.eye(3)))
    nominal = max(
        axes,
        key=lambda axis: np.median(
            [np.copysign(1, tangent @ axis) * r for tangent, r in development]
        ),
    )
    result = {
        "development_polarity": nominal.tolist(),
        "conditions": {},
        "generated_stops": stopping_challenge(),
    }
    rest_sign_diagnostic = {}
    for p in subjects[4:]:
        wave, _ = readouts(rest[p], fits[p])
        time, belt = rest[p][:2]
        setup = (time >= 5) & (time < 35)
        rest_sign_diagnostic[p] = np.copysign(
            1, np.corrcoef(belt[setup], wave[setup, 0])[0, 1]
        )
    for condition in CONDITIONS:
        measures = []
        depths = []
        gait_fraction = []
        stride_errors = []
        sign_diagnostic = []
        centered_rmse = []
        for person in subjects[4:]:
            trial = trials[person, condition]
            record = (
                rest[person] if condition == "resting" else read_packets(folder, trial)
            )
            time = record[0]
            if condition == "resting":
                use = (time >= 40) & (time < time[-1] - 15)
            else:
                use, cadence = recorded_walking(folder, trial, time)
            if np.count_nonzero(use) < 60 * HZ:
                raise ValueError(
                    f"Too little eligible time in {trial['respiration_file']}"
                )
            estimates, windows = readouts(record, fits[person])
            sign = np.copysign(1, fits[person][1] @ nominal)
            mapped = 0.5 + sign * (estimates[use] - 0.5)
            midpoint, span = rest_belt_scales[person]
            reference = 0.5 + (record[1][use] - midpoint) / span
            measures.append(vernier_scores(reference, mapped))
            depths.append(
                [paired_depth_correlations(reference, column) for column in mapped.T]
            )
            used = windows[use] > TAIL / MODELED_HZ
            gait_fraction.append(np.mean(used))
            if condition != "resting":
                paired = used & (cadence > 0) & np.isfinite(cadence)
                if paired.any():
                    stride_errors.append(
                        np.median(abs(windows[use][paired] - 2 / cadence[paired]))
                    )
            raw_r = np.corrcoef(reference, estimates[use].T)[0, 1:]
            sign_diagnostic.append(rest_sign_diagnostic[person] * raw_r)
            centered_rmse.append(np.std(mapped - reference[:, None], axis=0))
        metrics = np.asarray(measures)
        with_rest_belt_sign = np.median(sign_diagnostic, axis=0)
        with_per_trial_offset = np.median(centered_rmse, axis=0)
        turn_columns = [
            OUTCOMES.index("depth_ratio_at_vernier_turns"),
            OUTCOMES.index("return_ratio_at_vernier_turns"),
        ]
        absolute_turn_gains = np.median(abs(metrics[:, :, turn_columns]), axis=0)
        median_depth = np.nanmedian(np.array(depths, dtype=float), axis=0)
        result["conditions"][condition] = {
            "wearers": len(measures),
            "median_stride_detection_fraction": float(np.median(gait_fraction)),
            "median_stride_period_error_s": float(np.median(stride_errors))
            if stride_errors
            else None,
            "methods": {
                name: {
                    **dict(
                        zip(OUTCOMES, np.median(metrics[:, i, :], axis=0), strict=True)
                    ),
                    "depth_r_rise_fall": median_depth[i].tolist(),
                    "absolute_rise_fall_gain": absolute_turn_gains[i].tolist(),
                    "r_with_rest_belt_sign_only": with_rest_belt_sign[i],
                    "rmse_with_retrospective_offset_only": with_per_trial_offset[i],
                    "wearers_with_r_at_least_0p90": int(
                        np.count_nonzero(metrics[:, i, 0] >= 0.90)
                    ),
                }
                for i, name in enumerate(METHODS)
            },
        }
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "directory",
        type=Path,
        help="directory with the original RespiBAN and locomotion CSVs",
    )
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.directory), indent=2, allow_nan=False))
