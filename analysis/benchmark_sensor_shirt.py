# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0", "scikit-learn==1.8.0", "matplotlib==3.10.8", "wfdb==4.3.1"]
# ///
"""Compare frozen acceleration levels with simultaneous shirt respiration."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from benchmark_chest_array import polar_rate_grid
from benchmark_polar_only import spans, unit
from benchmark_tilt_axis import calibration_axis
from polar_signal_processing import HZ, ema
from reconstruct_pilot_feedback import PACKET_SAMPLES
from score_wearer_control import cycle_intervals, cycle_score, waveform
from threadpoolctl import threadpool_limits

DEVELOPMENT = tuple(range(1, 5))
RESERVED = tuple(range(5, 14))
SOURCES = {
    "Faros": tuple(f"FAROS/Accelerometer_{axis}" for axis in "XYZ"),
    "Hexoskin": tuple(f"HEXOSKIN/acceleration_{axis}" for axis in "XYZ"),
}
REFERENCES = ("thoracic", "abdominal")
CHANNELS = (
    *(name for group in SOURCES.values() for name in group),
    *(f"HEXOSKIN/respiration_{part}" for part in REFERENCES),
)
CANDIDATES = ("toward X", "toward Y", "toward Z", "setup axis", "motion-penalized axis")
PAIR_WEIGHTS = {
    "average aligned": (0.5, 0.5),
    "subtract quarter": (1.0, -0.25),
    "subtract half": (1.0, -0.5),
    "subtract three quarters": (1.0, -0.75),
    "subtract full": (1.0, -1.0),
}
PAIR_NAMES = tuple(
    f"{name} · {scale}"
    for scale in ("Faros scale", "own scale")
    for name in PAIR_WEIGHTS
)
LATER_TASKS = ("2-back", "uphill")
WALK_COLUMNS = ("subtract quarter · Faros scale", "subtract full · Faros scale")
TASK_MARKERS = {
    "rest": "FAROS_Marker/Rest",
    "walk": "Manual/Walking",
    "2-back": "FAROS_Marker/2-Back",
    "uphill": "Manual/Running",
}


def task_windows(stamps, labels, recording_end):
    starts = []
    for label in TASK_MARKERS.values():
        found = [
            float(t) for t, note in zip(stamps, labels, strict=True) if note == label
        ]
        if len(found) != 1:
            raise ValueError(f"Expected one task marker {label}")
        starts.append(found[0])
    if any(
        b - a < 210 for a, b in zip(starts, (*starts[1:], recording_end), strict=True)
    ):
        raise ValueError("A task is too short for the common scoring window")
    return {
        task: (t + 90, t + 210) for task, t in zip(TASK_MARKERS, starts, strict=True)
    }


def smoothed_orientation(held):
    orientation = np.full(held.shape, np.nan)
    observed = np.isfinite(held).all(axis=1) & (np.linalg.norm(held, axis=1) > 0)
    for frame in spans(observed):
        orientation[frame] = unit(ema(held[frame], 0.12))
    return orientation


def frozen_candidates(time, held, setup):
    if len(held) != len(time) or np.any(np.abs(np.diff(time) - 1 / HZ) > 1e-8):
        raise ValueError("Expected held acceleration on the display clock")
    orientation = smoothed_orientation(held)
    calibration = orientation[setup]
    if not len(calibration) or not np.isfinite(calibration).all():
        return np.full((len(time), len(CANDIDATES)), np.nan)
    center = unit(np.median(calibration, axis=0))
    housing = unit(np.eye(3) - np.outer(center, center))
    axes = np.vstack(
        (
            housing,
            calibration_axis(calibration, None),
            calibration_axis(calibration, 0.5),
        )
    )
    # Give both fitted axes a reproducible direction in the device frame.
    # The single population polarity for each candidate is selected on development.
    dominant = np.argmax(np.abs(axes), axis=1)
    axes *= np.where(axes[np.arange(len(axes)), dominant] < 0, -1, 1)[:, None]
    angles = np.arctan2(orientation @ axes.T, (orientation @ center)[:, None])
    low, middle, high = np.quantile(angles[setup], (0.05, 0.50, 0.95), axis=0)
    width = np.where(high - low > 1e-8, high - low, np.nan)
    return (angles - middle) / width


def tangent_coordinates(orientation, setup, *, primary=False):
    gravity = unit(np.median(orientation[setup], axis=0))
    housing_axis = np.eye(3)[0 if primary else np.argmin(abs(gravity))]
    forward = unit(housing_axis - (housing_axis @ gravity) * gravity)
    lateral = np.cross(gravity, forward)
    return orientation @ forward + 1j * (orientation @ lateral), orientation @ gravity


def paired_levels(primary, secondary, setup, *, align=None):
    """Use earlier paired acceleration alone to fix rotation and output scale."""
    align = setup if align is None else align
    calibration = setup | align
    if (
        not setup.any()
        or not align.any()
        or not all(
            np.isfinite(values[calibration]).all() for values in (primary, secondary)
        )
    ):
        return np.full((len(setup), len(PAIR_NAMES)), np.nan)
    a, vertical_a = tangent_coordinates(primary, setup, primary=True)
    b, vertical_b = tangent_coordinates(secondary, setup)
    # Gravity fixes the plane. Match synchronous changes to fit rotation within it.
    rotation = np.vdot(np.diff(b[align]), np.diff(a[align]))
    if abs(rotation) < 1e-12:
        return np.full((len(setup), len(PAIR_NAMES)), np.nan)
    a_angle = np.arctan2(a.real, vertical_a)
    b_angle = np.arctan2((b * (rotation / abs(rotation))).real, vertical_b)
    combined = (
        np.column_stack((a_angle, b_angle)) @ np.asarray(list(PAIR_WEIGHTS.values())).T
    )
    faros_width = np.ptp(np.quantile(a_angle[setup], (0.05, 0.95)))
    low, midpoint, high = np.quantile(combined[setup], (0.05, 0.50, 0.95), axis=0)
    centered = combined - midpoint
    width = np.r_[np.repeat(faros_width, len(low)), high - low]
    return np.column_stack((centered, centered)) / np.where(width > 1e-8, width, np.nan)


def load_subject(directory, subject, manifest, *, paired=False):
    import wfdb

    stem = f"x{subject:03}"
    record = directory / "generated_data" / stem
    for extension in (".hea", ".aux", ".dat"):
        filename = record.with_suffix(extension)
        with filename.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != manifest.get(
                filename.relative_to(directory).as_posix()
            ):
                raise ValueError(f"{filename.name} does not match the release")
    data = wfdb.rdrecord(str(record), channel_names=list(CHANNELS))
    if tuple(data.sig_name) != CHANNELS or data.fs != 256:
        raise ValueError(f"Unexpected channels or sample clock in {stem}")
    markers = wfdb.rdann(str(record), "aux")
    windows = task_windows(
        markers.sample / data.fs, markers.aux_note, data.sig_len / data.fs
    )
    clock = np.arange(data.sig_len * HZ // data.fs) / HZ
    setup_start = windows["rest"][0] - 75
    setup = (clock >= setup_start) & (clock < setup_start + 60)
    latest = np.floor(clock * data.fs + 1e-9).astype(int)
    ref = data.p_signal[latest, -2:]
    low, middle, high = np.nanquantile(ref[setup], (0.05, 0.50, 0.95), axis=0)
    width = np.where(high - low > 1e-8, high - low, np.nan)
    ref = (ref - middle) / width
    results = {}
    matched = {}
    for column, source in enumerate(SOURCES):
        xyz = data.p_signal[:, column * 3 : column * 3 + 3]
        for rate in (100, 200):
            time, held, _ = polar_rate_grid(
                xyz,
                data.fs,
                clock,
                packet_samples=PACKET_SAMPLES,
                quantized=source == "Faros",
                native_hz=rate,
            )
            estimates = frozen_candidates(time, held, setup[-len(time) :])
            if paired:
                matched[source, rate] = time, smoothed_orientation(held)
            reference = ref[-len(time) :]
            tasks = results[source, rate] = {}
            for task, (start, end) in windows.items():
                region = (time >= start) & (time < end)
                tasks[task] = time[region], reference[region], estimates[region]
    if paired:
        for rate in (100, 200):
            time, main = matched["Faros", rate]
            other_time, secondary = matched["Hexoskin", rate]
            if not np.array_equal(time, other_time):
                raise ValueError("Expected the modeled delivery clocks to match")
            standing = setup[-len(time) :]
            walk_start = windows["walk"][0] - 75
            walk_align = (time >= walk_start) & (time < walk_start + 60)
            estimates = paired_levels(main, secondary, standing)
            after_walk = paired_levels(main, secondary, standing, align=walk_align)
            walk_columns = [PAIR_NAMES.index(name) for name in WALK_COLUMNS]
            tasks = results["paired", rate] = {}
            for task, (start, end) in windows.items():
                region = (time >= start) & (time < end)
                chosen = estimates[region]
                if task in LATER_TASKS:
                    chosen = np.column_stack(
                        (chosen, after_walk[region][:, walk_columns])
                    )
                tasks[task] = time[region], ref[-len(time) :][region], chosen
    return results


def choose_candidate(records, source):
    # Freeze this choice on the four resting development recordings.
    correlations = []
    for subject in DEVELOPMENT:
        _, reference, candidates = records[subject][source, 200]["rest"]
        correlations.append(
            [
                waveform(reference[:, 0], candidate)["signed_r"]
                for candidate in candidates.T
            ]
        )
    median_r = np.nanmedian(np.asarray(correlations, dtype=float), axis=0)
    selected = int(np.nanargmax(abs(median_r)))
    return selected, 1 if median_r[selected] >= 0 else -1, median_r


def score_window(time, reference, estimate):
    result = waveform(reference, estimate)
    result.update(cycle_score(time, reference, estimate, 0.1))
    cycles = cycle_intervals(time, reference, 0.1, 0.25)
    for start, stop, name in ((0, 1, "rise_gain"), (1, 2, "fall_gain")):
        first, last = cycles[:, [start, stop]].T
        change = reference[last] - reference[first]
        valid = (np.abs(change) >= 0.1) & np.isfinite(estimate[first] + estimate[last])
        result[name] = (
            float(np.median((estimate[last] - estimate[first])[valid] / change[valid]))
            if valid.any()
            else None
        )
    return result


def summarize_subjects(subjects, fields):
    medians = {}
    for field in fields:
        observed = [row[field] for row in subjects.values() if row[field] is not None]
        medians[field] = float(np.median(observed)) if observed else None
    return medians


def compare_pairing(records):
    source_names = ("Faros toward X", "Hexoskin toward X", *PAIR_NAMES)

    def available(subject, rate, task):
        by_source = records[subject]
        time, ref, paired = by_source["paired", rate][task]
        single = [by_source[source, rate][task][2][:, 0] for source in SOURCES]
        return time, ref, np.column_stack((*single, paired))

    development = []
    for subject in DEVELOPMENT:
        _, reference, signals = available(subject, 200, "rest")
        development.append(
            [waveform(reference[:, 0], x)["signed_r"] for x in signals.T]
        )
    median_r = summarize_subjects(
        {
            subject: dict(zip(source_names, row, strict=True))
            for subject, row in zip(DEVELOPMENT, development, strict=True)
        },
        source_names,
    )
    # Positive affine scaling leaves correlation unchanged. Select on the common scale.
    chosen = max(
        (
            name
            for name in PAIR_NAMES[: len(PAIR_WEIGHTS)]
            if median_r[name] is not None
        ),
        key=median_r.get,
    )
    fields = (
        "signed_r",
        "phase_locking",
        "coverage",
        "phase_coverage",
        "rise_gain",
        "fall_gain",
        "peak_mae",
        "trough_mae",
        "depth_r",
    )
    results = {}
    for rate in (100, 200):
        by_task = results[rate] = {}
        for task in TASK_MARKERS:
            task_names = source_names
            if task in LATER_TASKS:
                task_names += tuple(f"{name} · walk alignment" for name in WALK_COLUMNS)
            summaries = by_task[task] = {name: {} for name in task_names}
            for column, part in enumerate(REFERENCES):
                subjects = {name: {} for name in task_names}
                for subject in RESERVED:
                    time, refs, signals = available(subject, rate, task)
                    reference = refs[:, column]
                    trough, peak, _ = cycle_intervals(time, reference, 0.1, 0.25).T
                    depth = reference[peak] - reference[trough]
                    for j, name in enumerate(task_names):
                        signal = signals[:, j]
                        row = subjects[name][subject] = score_window(
                            time, reference, signal
                        )
                        row["depth_r"] = waveform(depth, signal[peak] - signal[trough])[
                            "signed_r"
                        ]
                for name, scores in subjects.items():
                    summaries[name][part] = summarize_subjects(scores, fields) | {
                        "at_least_0p90": sum(
                            row["signed_r"] is not None and row["signed_r"] >= 0.90
                            for row in scores.values()
                        )
                    }
    return {"selected_pair": chosen, "development_r": median_r, "rates": results}


def simulate_pairing():
    time = np.arange(600) / HZ
    setup = time < 40
    sway = 0.04 * np.sin(2 * np.pi * 0.31 * time)
    setup_breath = 0.025 * np.sin(2 * np.pi * 0.2 * time)
    breath = np.where(
        setup,
        setup_breath,
        np.interp(time, [40, 42, 48, 50, 56, 59], [0, 0.08, 0.08, -0.07, -0.07, 0]),
    )

    def orientation(angle, yaw):
        return np.column_stack(
            (np.cos(yaw) * np.sin(angle), np.sin(yaw) * np.sin(angle), np.cos(angle))
        )

    main = orientation(breath + sway, 0)
    normal_span = np.ptp(np.quantile((breath + sway)[setup], (0.05, 0.95)))
    reference = breath / normal_span
    fixed = PAIR_NAMES.index("subtract full · Faros scale")
    scaled = PAIR_NAMES.index("subtract full · own scale")
    results = {}
    for coupling in (0, 0.5, 1):
        secondary = orientation(sway + coupling * breath, np.deg2rad(73))
        estimate = paired_levels(main, secondary, setup)
        high, low = (time >= 43) & (time < 47), (time >= 51) & (time < 55)
        levels = [np.median(estimate[part, fixed]) for part in (high, low)]
        expected = [np.median(reference[part]) for part in (high, low)]
        results[str(coupling)] = {
            "fraction_of_true_high_to_low": float(np.ptp(levels) / np.ptp(expected)),
            "high_hold_width_faros_scale": float(np.ptp(estimate[high, fixed])),
            "high_hold_width_own_scale": float(np.ptp(estimate[high, scaled]))
            if np.isfinite(estimate[high, scaled]).all()
            else None,
        }
    return results


def benchmark(directory, *, paired=False):
    manifest = dict(
        (path, digest)
        for digest, path in (
            row.split(maxsplit=1)
            for row in (directory / "SHA256SUMS.txt").read_text().splitlines()
        )
    )
    records = {
        subject: load_subject(directory, subject, manifest, paired=paired)
        for subject in (*DEVELOPMENT, *RESERVED)
    }
    comparisons = {}
    for source in SOURCES:
        candidate, sign, development_r = choose_candidate(records, source)
        source_scores = comparisons[source] = {
            "candidate": CANDIDATES[candidate],
            "sign": sign,
            "development_r": {
                name: float(value) if np.isfinite(value) else None
                for name, value in zip(CANDIDATES, development_r, strict=True)
            },
            "rates": {},
        }
        for rate in (100, 200):
            rate_scores = source_scores["rates"][str(rate)] = {}
            for task in TASK_MARKERS:
                task_scores = rate_scores[task] = {}
                for column, part in enumerate(REFERENCES):
                    scores = {}
                    for subject in RESERVED:
                        time, reference, estimates = records[subject][source, rate][
                            task
                        ]
                        scores[subject] = score_window(
                            time, reference[:, column], estimates[:, candidate] * sign
                        )
                    task_scores[part] = {
                        "median": summarize_subjects(
                            scores,
                            (
                                "signed_r",
                                "coverage",
                                "phase_locking",
                                "phase_coverage",
                                "rise_gain",
                                "fall_gain",
                                "peak_mae",
                                "trough_mae",
                            ),
                        ),
                        "r_at_least_0p90": sum(
                            row["signed_r"] is not None and row["signed_r"] >= 0.90
                            for row in scores.values()
                        ),
                        "wearers": scores,
                    }
    reference_agreement = {}
    for task in TASK_MARKERS:
        correlations = {}
        for subject in RESERVED:
            _, reference, _ = records[subject]["Faros", 200][task]
            correlations[subject] = waveform(*reference.T)["signed_r"]
        reference_agreement[task] = correlations
    output = {
        "development": DEVELOPMENT,
        "reserved": RESERVED,
        "comparisons": comparisons,
        "chest_abdomen_r": reference_agreement,
    }
    if paired:
        output["paired"] = compare_pairing(records) | {"simulation": simulate_pairing()}
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "directory",
        type=Path,
        help="PhysioNet release with generated_data and SHA256SUMS.txt",
    )
    cli.add_argument(
        "--paired", action="store_true", help="compare paired motion cancellation"
    )
    args = cli.parse_args()
    with threadpool_limits(1):
        print(
            json.dumps(
                benchmark(args.directory, paired=args.paired), indent=2, allow_nan=False
            )
        )
