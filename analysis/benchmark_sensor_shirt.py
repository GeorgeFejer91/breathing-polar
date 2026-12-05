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


def frozen_candidates(time, held, setup):
    if len(held) != len(time) or np.any(np.abs(np.diff(time) - 1 / HZ) > 1e-8):
        raise ValueError("Expected held acceleration on the display clock")
    orientation = np.full(held.shape, np.nan)
    observed = np.isfinite(held).all(axis=1) & (np.linalg.norm(held, axis=1) > 0)
    for frame in spans(observed):
        orientation[frame] = unit(ema(held[frame], 0.12))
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


def load_subject(directory, subject, manifest):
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
            reference = ref[-len(time) :]
            tasks = results[source, rate] = {}
            for task, (start, end) in windows.items():
                region = (time >= start) & (time < end)
                tasks[task] = time[region], reference[region], estimates[region]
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


def benchmark(directory):
    manifest = dict(
        (path, digest)
        for digest, path in (
            row.split(maxsplit=1)
            for row in (directory / "SHA256SUMS.txt").read_text().splitlines()
        )
    )
    records = {
        subject: load_subject(directory, subject, manifest)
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
    return {
        "development": DEVELOPMENT,
        "reserved": RESERVED,
        "comparisons": comparisons,
        "chest_abdomen_r": reference_agreement,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "directory",
        type=Path,
        help="PhysioNet release with generated_data and SHA256SUMS.txt",
    )
    with threadpool_limits(1):
        print(
            json.dumps(benchmark(cli.parse_args().directory), indent=2, allow_nan=False)
        )
