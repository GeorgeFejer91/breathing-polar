# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.6", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Score causal feedback waveforms on recorded trials and a separate simulated rate screen."""

import argparse
from collections import defaultdict
import csv
from itertools import groupby
import json
from pathlib import Path
from statistics import mean, median

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt
from threadpoolctl import threadpool_limits

from benchmark_polar_processing import axes_for_calibration, build_filters
from polar_signal_processing import HZ, calibrate, ema, rolling_projection, trailing_mean
from reconstruct_pilot_feedback import PACKET_SAMPLES, ROOT, parse_markers, previous_indices, read_recording
from validate_pilot_breathing import load_recording


TARGET_BPM = 6
BALANCED = "Condition-balanced pilot ranking"
SYNTHETIC_RATES = (6, 10, 14)
MIN_SECONDS = 30
PHASE_EDGE = 4 * HZ
PHASE_PAD = 8 * HZ
PHASE_BAND = (0.04, 0.45)
PHASE_FILTER = butter(2, PHASE_BAND, btype="bandpass", fs=HZ, output="sos")
REFERENCE = ("Reference", "Vernier belt")
ELIGIBLE_FAMILIES = {
    "existing", "tilt", "moving baseline", "magnitude", "exponential baseline", "Butterworth", "rolling PCA",
    "recursive tangent PCA", "slope compensation", "adaptive amplitude", "adaptive demodulation",
    "refined bandpass", "calibration FIR", "refined calibration FIR",
}
NON_FEEDBACK_FAMILIES = {"paced target", "constant", "task-rate sensitivity"}
PROJECTION_FAMILY = "MesmerPrism-inspired"
ADR_COLUMNS = {
    "Chest Motion": "adr_pca_waveform_scaled",
    "Chest Motion DT": "adr_axis_mean_difference_scaled",
    "Moving-average difference": "adr_moving_average_difference_scaled",
}
CONDITIONS = ("normal", "deep", "shallow", "normal_no_feedback", "deep_no_feedback", "shallow_no_feedback")
GAINS = {"normal": 1., "deep": .5, "shallow": 1.5}


def adaptive_bounds(projected, initial):
    lower, upper = np.quantile(initial, (.05, .95))
    minimum_span = max(upper - lower, 1e-10)
    alpha = -np.expm1(-1 / (30 * HZ))
    output = np.empty(len(projected))
    for i, value in enumerate(projected):
        lower += alpha * min(value - lower, 0.)
        upper += alpha * max(value - upper, 0.)
        output[i] = .5 + (value - (lower + upper) / 2) / (1.4 * max(upper - lower, minimum_span))
    return output


def projected_candidates(axes, reference, calibration):
    """Independent adaptations of fixed PCA, rolling projection and adaptive range."""
    candidates = {}
    tracking_start = np.flatnonzero(calibration)[-1] + 1
    for label, dimensions in (("XZ", [0, 2]), ("XYZ", [0, 1, 2])):
        values = axes[:, dimensions]
        smoothed = ema(values, .4)
        anchor, _ = axes_for_calibration(smoothed, reference, calibration)
        raw_projection = smoothed @ anchor
        candidates[PROJECTION_FAMILY, f"{label} PCA, fixed quantiles"] = calibrate(
            raw_projection, reference, calibration, "range"
        )
        # The range starts adapting once the initial calibration has completed.
        adaptive = candidates[PROJECTION_FAMILY, f"{label} PCA, fixed quantiles"].copy()
        adaptive[tracking_start:] = adaptive_bounds(raw_projection[tracking_start:], raw_projection[calibration])
        candidates[PROJECTION_FAMILY, f"{label} PCA, adaptive bounds"] = adaptive

        increments = np.diff(values, axis=0, prepend=values[:1])
        projected = rolling_projection(increments, anchor, 3 * HZ).cumsum()
        tracked = ema(projected, .4) - trailing_mean(projected, 20 * HZ)
        candidates[PROJECTION_FAMILY, f"{label} rolling displacement PCA"] = calibrate(
            tracked, reference, calibration, "range"
        )
    return candidates


def feedback_candidates(recording, calibration):
    bank = build_filters(recording, calibration)
    time = recording.time[bank.first:]
    belt = recording.reference[bank.first:]
    fit = ((time >= calibration["start_s"]) & (time < calibration["end_s"])
           & recording.available[bank.first:] & np.isfinite(belt))
    unreviewed = {family for family, _ in bank.waves} - ELIGIBLE_FAMILIES - NON_FEEDBACK_FAMILIES
    if unreviewed:
        raise ValueError(f"Review feedback eligibility for {sorted(unreviewed)}")
    signals = {key: values for key, values in bank.waves.items() if key[0] in ELIGIBLE_FAMILIES}
    signals.update(projected_candidates(recording.features["axes"][bank.first:], belt, fit))
    return bank.first, signals


def read_adr(path):
    by_packet = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["polar_packet_end_s"]:
                time = float(row["polar_packet_end_s"])
                by_packet[row["recording_id"]][time] = [float(row[col] or "nan") for col in ADR_COLUMNS.values()]
    return {pilot: (np.array(sorted(rows)), np.array([rows[t] for t in sorted(rows)]))
            for pilot, rows in by_packet.items()}


def adr_candidates(packet_data, time):
    packet_time, values = packet_data
    index = previous_indices(packet_time, time)
    fresh = (index >= 0) & (time - packet_time[index] <= 1.)
    samples = np.where(fresh[:, None], values[index], np.nan)
    return {("Polar Stream Mini", label): samples[:, column] for column, label in enumerate(ADR_COLUMNS)}


def score_block(values, target_bpm):
    """Columns are target, Vernier reference, then signed candidates on a common 10 Hz grid."""
    centered = values - values.mean(axis=0)
    norms = np.linalg.norm(centered, axis=0)
    unit = np.divide(centered, norms, out=np.full_like(centered, np.nan), where=norms > 1e-10)
    padded = np.pad(centered, ((PHASE_PAD, PHASE_PAD), (0, 0)), mode="reflect")
    analytic = hilbert(sosfiltfilt(PHASE_FILTER, padded, axis=0), axis=0)
    edge = PHASE_PAD + PHASE_EDGE
    angles = np.angle(analytic[edge:-edge])
    clock = np.arange(len(angles)) / HZ
    clock -= clock.mean()
    rate = (clock @ np.unwrap(angles, axis=0)) / (clock @ clock) * (60 / (2 * np.pi))

    def locking(reference):
        result = np.abs(np.exp(1j * (angles[:, 1:] - angles[:, reference, None])).mean(axis=0))
        return np.where((norms[1:] > 1e-10) & (norms[reference] > 1e-10), result, np.nan)

    return (
        unit[:, 0] @ unit[:, 1:], locking(0), np.abs(rate[1:] - target_bpm),
        unit[:, 1] @ unit[:, 1:], locking(1), np.abs(rate[1:] - rate[1]),
    )


def tracking_ranges(recording, first):
    trial = recording.trial[first:]
    for number in np.unique(trial[trial > 0]):
        indices = np.flatnonzero(trial == number)
        yield indices, recording.condition[first + indices[0]]


def score_recording(groups, recording, calibration, cohort, target_bpm, adr=None, target_available=None):
    first, signals = feedback_candidates(recording, calibration)
    if adr is not None:
        signals.update(adr_candidates(adr, recording.time[first:]))
    methods = (REFERENCE, *signals)
    values = np.column_stack((recording.cue[first:, 0], recording.reference[first:], *signals.values()))
    available = recording.available[first:] & recording.valid[first:] & np.isfinite(values).all(axis=1)
    if target_available is not None:
        available &= target_available[first:]
    for indices, condition in tracking_ranges(recording, first):
        labels = ("All recorded trials", cohort, condition) if adr is not None else (cohort,)
        for label in labels:
            groups[label]["trials"] += 1
        valid = indices[available[indices]]
        span = max(np.split(valid, np.flatnonzero(np.diff(valid) != 1) + 1), key=len)
        if len(span) < MIN_SECONDS * HZ:
            continue
        for label in labels:
            groups[label]["scored"] += 1
        baseline = values[span]
        gain = GAINS[condition.removesuffix("_no_feedback")]
        display = baseline.copy()
        display[:, 1:] = np.clip(.5 + gain * (display[:, 1:] - .5), 0, 1)
        for mode, segment in (("display", display), ("raw", baseline)):
            scores = np.vstack(score_block(segment, target_bpm)).T
            for label in labels:
                for method, row in zip(methods, scores, strict=True):
                    if np.isfinite(row).all():
                        groups[label][mode][method].append(row)


def synthetic_recording(bpm, seed):
    rng = np.random.default_rng(seed)
    t_acc = np.arange(250 * PACKET_SAMPLES) / 100
    t_belt = np.arange(900) / HZ

    def phase(time):
        return 2 * np.pi * (.15 * np.minimum(time, 25) + bpm / 60 * np.maximum(time - 25, 0))

    breath = np.sin(phase(t_acc - .25))
    axes = np.array([0., 0., 1000.]) + breath[:, None] * np.array([24., -10. + seed, 8.])
    axes[:, 1] += 5 * np.sin(.11 * t_acc)
    axes += rng.normal(0, 1.5, axes.shape)
    belt = (5 + np.sin(phase(t_belt - .25)))[:, None]
    target = (5 + np.sin(phase(t_belt)))[:, None]
    markers = (
        "session_start", "range_cal_start", "range_cal_end", "calibration_accepted|center=5|amplitude=1",
        "trial_start|n=1|cond=normal|feedback=1", "tracking_start", "tracking_end", "trial_end",
    )
    calibration = {"start_s": 3, "end_s": 18, "center_n": 5, "display_min_n": 3, "display_max_n": 7}
    streams = {
        "Accelerometer": (t_acc, axes, 100), "Respiration": (t_belt, belt, HZ), "stim": (t_belt, target, HZ),
        "markers": (np.array([0, 2, 20, 21, 24, 25, 65, 66]), markers, 0),
    }
    return load_recording(None, {"recording_id": "simulated", "calibration": calibration}, streams=streams), calibration


def medians(rows):
    return tuple(median(column) for column in zip(*rows, strict=True))


def balanced_scores(groups, mode):
    conditions = [groups[condition][mode] for condition in CONDITIONS]
    methods = set.intersection(*(set(condition) for condition in conditions))
    scores = {}
    for method in methods:
        rows = [condition[method] for condition in conditions]
        condition_medians = [medians(trials) for trials in rows]
        scores[method] = (sum(map(len, rows)), *(mean(column) for column in zip(*condition_medians, strict=True)))
    return scores


def rank_rows(scores, indices):
    """Average ranks of the six outcomes, with coverage first and tied values sharing a rank."""
    scores = {method: (n, *(round(value, 6) for value in metrics)) for method, (n, *metrics) in scores.items()}
    ranks = defaultdict(list)
    candidates = [(method, row) for method, row in scores.items() if method != REFERENCE]
    for metric in range(1, 7):
        direction = 1 if metric in (3, 6) else -1

        def rank_key(item):
            row = item[1]
            return -row[0], direction * row[metric]

        position = 1
        for _, tied in groupby(sorted(candidates, key=rank_key), key=rank_key):
            members = list(tied)
            rank = position + (len(members) - 1) / 2
            for method, _ in members:
                ranks[method].append(rank)
            position += len(members)
    return [[indices[method], *row, round(mean(ranks[method]), 3) if method != REFERENCE else None]
            for method, row in sorted(scores.items())]


def report(data):
    groups = defaultdict(lambda: {"trials": 0, "scored": 0, "display": defaultdict(list), "raw": defaultdict(list)})
    manifest = json.loads((data / "reconstructed-feedback/reconstruction.json").read_bytes())
    paths = sorted(path.parent for path in (data / "xdf-csv").glob("*/metadata.json"))
    adr = read_adr(data / "breathing-benchmark/paired-breathing.csv")
    for number, (path, meta) in enumerate(zip(paths, manifest["recordings"], strict=True), 1):
        streams = read_recording(path)
        recording = load_recording(path, meta, streams=streams)
        origin, *_ = parse_markers(*streams["markers"][:2])
        time = recording.time + origin
        target_time = streams["stim"][0]
        target_index = previous_indices(target_time, time)
        target_available = (target_index >= 0) & (time - target_time[target_index] <= .15)
        score_recording(groups, recording, meta["calibration"], f"Pilot {number}", TARGET_BPM,
                        adr[meta["recording_id"]], target_available)
    if groups["All recorded trials"]["trials"] != 72:
        raise ValueError("Expected both pilot recordings and all 72 recorded trials")
    for bpm in SYNTHETIC_RATES:
        for seed in range(3):
            recording, calibration = synthetic_recording(bpm, seed)
            score_recording(groups, recording, calibration, f"Synthetic {bpm} breaths/min", bpm)

    methods = sorted({method for group in groups.values() for method in group["raw"]})
    indices = {method: i for i, method in enumerate(methods)}
    order = (BALANCED, "All recorded trials", "Pilot 1", "Pilot 2", *CONDITIONS,
             *(f"Synthetic {bpm} breaths/min" for bpm in SYNTHETIC_RATES))
    scopes = {}
    for label in order:
        group = groups["All recorded trials" if label == BALANCED else label]
        summary = {"trials": group["trials"], "scored": group["scored"], "balanced": label == BALANCED}
        for mode in ("display", "raw"):
            scores = (balanced_scores(groups, mode) if label == BALANCED else
                      {key: (len(rows), *medians(rows)) for key, rows in group[mode].items()})
            summary[mode] = rank_rows(scores, indices)
        scopes[label] = summary
    return {"format": "respyra-feedback-agreement-v1", "targetBpm": TARGET_BPM, "methods": methods, "groups": scopes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        result = report(args.data)
    payload = json.dumps(result, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    args.output.write_text(payload + "\n", encoding="utf-8", newline="\n")
    for name, group in result["groups"].items():
        print(f"{name}: {group['scored']}/{group['trials']} windows, {len(group['display']) - 1} Polar configurations")
