# /// script
# requires-python = ">=3.11"
# dependencies = ["h5py==3.16.0", "numpy==2.4.2", "scipy==1.17.1", "pyxdf==1.17.5", "scikit-learn==1.8.0", "matplotlib==3.10.8", "pandas==3.0.1", "threadpoolctl==3.6.0"]
# ///
"""Test a motion-weighted level filter on the H10 pilots and PPG-DaLiA."""

import argparse
import csv
import json
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import h5py
import numpy as np
from benchmark_adaptive_feedback import read_pilots, replay_with_marked_rest, summarize
from benchmark_breath_error_components import readout
from benchmark_chest_array import block_means
from benchmark_packet_coupling import pace_in_pilot_rests
from benchmark_polar_only import packet_grid, spans, unit
from benchmark_quiet_levels import PRIMARY
from benchmark_stillness_transfer import score_window
from benchmark_tilt_axis import calibration_axis
from polar_level_filter import LEVEL_NOISE, level_filter, level_variance, packet_jitter
from polar_repeat_setup import HZ, MAX_AGE
from polar_signal_processing import ema
from reconstruct_pilot_feedback import PACKET_SAMPLES, ROOT
from threadpoolctl import threadpool_limits

MODES = ("unfiltered", "ema", "fixed_level", "jitter_level", "fast_jitter_level")
SOURCE_HZ = 700
METHOD_HZ = 100
ACTIVITIES = ("BASELINE", "CLEAN_BASELINE", "WORKING", "DRIVING", "WALKING", "CYCLING")
SOURCE_PEOPLE = range(1, 16)
SCORES = (
    "r",
    "r_if_each_window_could_flip",
    "phase_locking",
    "rise_gain",
    "fall_gain",
    "peak_mae",
    "trough_mae",
    "rmse",
)


def readouts(values, jitter, typical):
    smooth = np.full(values.shape, np.nan)
    for part in spans(np.isfinite(values)):
        smooth[part] = ema(values[part], 0.22)
    variance = level_variance(jitter, typical)
    return np.column_stack(
        (
            values,
            smooth,
            level_filter(values, LEVEL_NOISE**2, 4),
            level_filter(values, variance, 4),
            level_filter(values, variance, 8),
        )
    )


def h10_readouts(streams, timeline, parent, tracker, settings):
    native_time, xyz, rate = streams["Accelerometer"]
    packet, clock = timeline.packet, timeline.clock
    if rate != 100 or not np.array_equal(
        native_time[PACKET_SAMPLES - 1 :: PACKET_SAMPLES], packet
    ):
        raise ValueError("Expected the two pilots' original complete 100 Hz packets")
    native_noise = packet_jitter(xyz.reshape(-1, PACKET_SAMPLES, 3))
    start = timeline.windows[settings["gain_setup_trial"] - 1][-2]
    setup = (packet >= start) & (packet < start + 20)
    typical = np.median(native_noise[setup])
    noise, fresh, _ = packet_grid(packet, native_noise[:, None], clock, max_age=MAX_AGE)
    vibration = readout(streams, timeline, parent, tracker, settings)[:, 1]
    vibration = replay_with_marked_rest(streams, timeline, parent, vibration, settings)
    # Match the comparator's display coverage when native jitter is unavailable.
    return readouts(vibration, np.where(fresh, noise[:, 0], typical), typical)


def h10_scores(data, replay):
    pilots = read_pilots(
        data, replay, h10_readouts, chronological=True, fixed_columns=range(len(MODES))
    )
    scores, rests = summarize(pilots, False, names=MODES)
    error, sway = (
        np.concatenate([row[key] for row in rests]) for key in ("errors", "motion")
    )
    for i, name in enumerate(MODES):
        scores[name]["quiet_pass"] = int(
            ((error[:, i] <= PRIMARY) & (sway[:, i] <= PRIMARY)).sum()
        )
        scores[name]["pace"] = pace_in_pilot_rests(rests, i)
    return scores


def blocks(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        labels = list(csv.reader(handle, skipinitialspace=True))
    records = [
        (label.lstrip("# "), float(stamp))
        for label, stamp in labels
        if label.lstrip("# ") != "SUBJECT_ID"
    ]
    for (name, start), (_, stop) in pairwise(records):
        if name in ACTIVITIES and stop - start >= 95:
            yield name, start, stop


def segment(raw, start, stop):
    begin = round(start * SOURCE_HZ)
    end = round(min(start + 125, stop) * SOURCE_HZ)
    indices = raw["nSeq"][begin:end, 0].astype(np.int32)
    # This file format clips the exported unsigned 16-bit counter at 65535.
    expected = np.minimum(np.arange(begin, end), np.iinfo(np.uint16).max)
    if not np.array_equal(indices, expected):
        return None
    source = np.column_stack([raw[f"channel_{ch}"][begin:end, 0] for ch in range(5, 9)])
    # Recorded channel order and transfer were verified against the synchronized export.
    native = np.rint(
        block_means((source[:, :3].astype(float) - 33000) / 5.0, SOURCE_HZ // METHOD_HZ)
    )
    packets = native[: len(native) // PACKET_SAMPLES * PACKET_SAMPLES].reshape(
        -1, PACKET_SAMPLES, 3
    )
    stamps = (
        np.arange(1, len(packets) + 1) * PACKET_SAMPLES * (SOURCE_HZ // METHOD_HZ) - 1
    ) / SOURCE_HZ
    belt = block_means(source[:, 3], SOURCE_HZ // HZ)
    clock = (np.arange(1, len(belt) + 1) * (SOURCE_HZ // HZ) - 1) / SOURCE_HZ
    index = np.searchsorted(stamps, clock, side="right") - 1
    published = index >= 0
    direction = unit(ema(packets[:, -12:].mean(axis=1)[index[published]], 0.12))
    return (
        clock[published],
        direction,
        packet_jitter(packets)[index[published]],
        belt[published],
    )


def fixed_scale(values):
    bottom, center, top = np.quantile(values, (0.10, 0.50, 0.90))
    return center, top - bottom


def participant(root, person):
    folder = root / f"S{person}"
    if not folder.is_dir():
        folder = root
    recordings = {}
    raw_path = folder / f"S{person}_RespiBAN.h5"
    label_path = folder / f"S{person}_activity.csv"
    if not (raw_path.is_file() and label_path.is_file()):
        return None
    with h5py.File(raw_path) as source:
        device = next(iter(source.values()))
        if device.attrs["sampling rate"] != SOURCE_HZ:
            raise ValueError("Unexpected chest sensor sample rate")
        raw = device["raw"]
        count = int(device.attrs["nsamples"])
        if any(
            len(raw[key]) != count
            for key in ("nSeq", *(f"channel_{ch}" for ch in range(5, 9)))
        ):
            raise ValueError(
                "Chest channels do not share the declared acquisition length"
            )
        for name, start, stop in blocks(label_path):
            arrays = segment(raw, start, stop)
            if arrays is not None:
                recordings[name] = arrays
    return recordings


def external_scores(root):
    conditions, later_setup = defaultdict(list), defaultdict(list)
    missing, no_baseline = [], []
    excluded = defaultdict(list)
    for person in SOURCE_PEOPLE:
        recordings = participant(root, person)
        if recordings is None:
            missing.append(person)
            continue
        if "BASELINE" not in recordings:
            no_baseline.append(person)
            continue
        time, gravity, noise, ref = recordings["BASELINE"]
        setup = (time >= 5) & (time < 35)
        reference_center, reference_width = fixed_scale(ref[setup])
        typical = np.median(noise[setup])
        # Reuse the polarity of the independent RespiBAN screen for both axes.
        fixed_axis = np.array([-1.0, 0.0, 0.0])
        learnt = calibration_axis(gravity[setup], None)
        learnt *= np.copysign(1, learnt @ fixed_axis)
        for method, axis in (
            ("housing axis", fixed_axis),
            ("setup respiratory axis", learnt),
        ):
            center, width = fixed_scale(gravity[setup] @ axis)
            if width < 0.002 or reference_width < 1:
                excluded[method].append(person)
                continue
            evaluate_activities(
                conditions,
                method,
                recordings,
                axis,
                (center, width),
                (reference_center, reference_width),
                typical,
            )
            resting = recordings.get("CLEAN_BASELINE")
            if resting is not None:
                compare_clean_setup(
                    later_setup,
                    method,
                    resting,
                    axis,
                    (center, width),
                    (reference_center, reference_width),
                    typical,
                )
    return {
        "participants_without_files": missing,
        "participants_without_baseline": no_baseline,
        "participants_without_setup": excluded,
        "activities": {
            f"{method} / {name}": summarize_external(scores)
            for (method, name), scores in conditions.items()
        },
        "same_late_seated_samples": {
            f"{method} / {setup}": summarize_external(scores)
            for (method, setup), scores in later_setup.items()
        },
        "same_recording_high_agreement": {
            method: matched_high_agreement(later_setup, method)
            for method in ("housing axis", "setup respiratory axis")
        },
    }


def evaluate_activities(
    conditions, method, recordings, axis, scale, reference_scale, typical
):
    center, width = scale
    reference_center, reference_width = reference_scale
    for name, (time, directions, noise, ref) in recordings.items():
        start = 35 if name == "BASELINE" else 5
        use = (time >= start) & (time < start + 90)
        reference = (ref[use] - reference_center) / reference_width
        if np.ptp(reference) <= 0.05:
            continue
        estimates = readouts((directions @ axis - center) / width, noise, typical)[use]
        conditions[method, name].append(external_window(reference, estimates))


def compare_clean_setup(
    results, method, recording, axis, scale, reference_scale, typical
):
    time, directions, noise, ref = recording
    setup = (time >= 5) & (time < 35)
    scored = (time >= 35) & (time < 95)
    if scored.sum() != 60 * HZ:
        return
    local_axis = axis
    if method == "setup respiratory axis":
        local_axis = calibration_axis(directions[setup], None)
        local_axis *= np.copysign(1, -local_axis[0])
    local_center, local_width = fixed_scale(directions[setup] @ local_axis)
    ref_center, ref_width = reference_scale
    reference = (ref[scored] - ref_center) / ref_width
    if local_width < 0.002 or np.ptp(reference) <= 0.05:
        return
    early_center, early_width = scale
    for label, projection, center, width, jitter in (
        ("original setup", axis, early_center, early_width, typical),
        (
            "later seated setup",
            local_axis,
            local_center,
            local_width,
            np.median(noise[setup]),
        ),
    ):
        estimates = readouts((directions @ projection - center) / width, noise, jitter)[
            scored
        ]
        results[method, label].append(external_window(reference, estimates))


def external_window(reference, estimates):
    scored = score_window(reference, estimates)
    rmse = np.sqrt(np.mean((estimates - reference[:, None]) ** 2, axis=0))
    for metric, row in zip(rmse, scored, strict=True):
        row["rmse"] = metric
    return scored, quiet_levels(reference, estimates)


def matched_high_agreement(results, method):
    original = results[method, "original setup"]
    later = results[method, "later seated setup"]
    indices = ("r", "rise_gain", "fall_gain")
    report = defaultdict(list)
    for (before, _), (after, _) in zip(original, later, strict=True):
        for variant, first, second in zip(MODES, before, after, strict=True):
            if first["r"] >= 0.90 and second["r"] >= 0.90:
                report[variant].append(
                    {
                        label: {
                            k: float(values[k])
                            if values[k] is not None and np.isfinite(values[k])
                            else None
                            for k in indices
                        }
                        for label, values in (
                            ("original_setup", first),
                            ("later_setup", second),
                        )
                    }
                )
    return report


def summarize_external(results):
    quiet = int(sum(row[1][0] for row in results))
    passes = np.sum([row[1][1] for row in results], axis=0)
    scores = {}
    for i, method in enumerate(MODES):
        high_agreement = [
            metrics[i] for metrics, _ in results if metrics[i]["r"] >= 0.90
        ]
        summary = {
            "quiet_pass": int(passes[i]),
            "reached_signed_r_090": len(high_agreement),
            "high_agreement_depth": [
                {
                    key: float(row[key])
                    if row[key] is not None and np.isfinite(row[key])
                    else None
                    for key in ("r", "rise_gain", "fall_gain")
                }
                for row in high_agreement
            ],
        }
        for key in SCORES:
            values = [metrics[i][key] for metrics, _ in results]
            valid = [
                value for value in values if value is not None and np.isfinite(value)
            ]
            summary[key] = float(np.median(valid)) if valid else None
        scores[method] = summary
    return {
        "participants": len(results),
        "four_second_steady_belt_windows": quiet,
        "methods": scores,
    }


def quiet_levels(reference, values):
    used = len(reference) // (4 * HZ) * (4 * HZ)
    belt = reference[:used].reshape(-1, 4 * HZ)
    waves = values[:used].reshape(-1, 4 * HZ, values.shape[1])
    reference_range = np.ptp(np.quantile(belt, (0.05, 0.95), axis=1), axis=0)
    qualify = (reference_range <= PRIMARY) & (np.abs(np.median(belt, axis=1)) >= 0.15)
    error = np.mean(np.abs(waves - belt[:, :, None]), axis=1)
    width = np.ptp(np.quantile(waves, (0.05, 0.95), axis=1), axis=0)
    passed = qualify[:, None] & (error <= PRIMARY) & (width <= PRIMARY)
    return int(qualify.sum()), passed.sum(axis=0)


def simulations():
    time = np.arange(60 * HZ) / HZ
    true = 1.4 * np.clip(time - 3, 0, 1) - 3.2 * np.clip(time - 33, 0, 1)
    noisy = (time >= 10) & (time < 25)
    observed = true + noisy * (0.24 * np.cos(2 * np.pi * 2.7 * time) + 0.11)
    deliberate = (time >= 15) & (time < 42)
    true += 0.35 * deliberate
    observed += 0.35 * deliberate
    interference = np.where(noisy, 18.0, 2.0)
    results = readouts(observed, interference, 2)
    phases = {
        "clean_ramp_mae": (3, 5),
        "noisy_steady_mae": (10, 15),
        "noisy_step_first_second_mae": (15, 16),
        "noisy_step_fourth_second_mae": (18, 19),
        "settled_high_mae": (25, 30),
        "settled_low_mae": (50, 60),
    }
    return {
        phase: dict(
            zip(
                MODES,
                np.mean(
                    np.abs(results - true[:, None])[(time >= start) & (time < stop)],
                    axis=0,
                ).tolist(),
                strict=True,
            )
        )
        for phase, (start, stop) in phases.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_folder", type=Path, nargs="?")
    parser.add_argument("--pilots", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        result = {"simulation": simulations()}
        if args.archive_folder:
            result["dalia"] = external_scores(args.archive_folder)
        if args.pilots:
            result["h10"] = h10_scores(ROOT / "data/xdf-csv", ROOT / "docs/replay")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
