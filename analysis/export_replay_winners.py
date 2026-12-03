# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.6", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Publish the benchmark leaders on the pilot trial clock."""

import argparse
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from benchmark_feedback_agreement import BALANCED, REFERENCE, rank_rows, read_adr
from benchmark_replay_shortlist import (
    DIRECT_KEY, NO_SETUP_KEY, PACED_KEY, REPLAY_RANKING, UNCUED_KEY,
    comparison_signals, score_later_trials, tracker_mode, update_benchmark,
)
from export_waveform_reference import WAVES, trial_annotations
from export_waveform_replay import CONDITIONS, DURATION_MS, REPEATS
from reconstruct_pilot_feedback import ROOT, parse_markers, read_recording


BUILT_IN = {WAVES[column]: column for column in ("wave_calibration_fir", "wave_signed_tilt_bandpass")}
LABELS = {
    **{(PACED_KEY, f"{seconds} s"): f"Paced tilt · {seconds} s" for seconds in (10, 20, 30)},
    (NO_SETUP_KEY, "Tilt minus trailing 6 s"): "Negative-X tilt · no setup",
    (NO_SETUP_KEY, "Rolling tilt PCA, 16 s"): "Rolling tilt PCA · no setup",
    (NO_SETUP_KEY, "Recursive tangent PCA, 4/8 s"): "Recursive tilt PCA · no setup",
    (UNCUED_KEY, "30 s recursive tangent PCA"): "Uncued tilt PCA · 30 s",
    (DIRECT_KEY, "Latest negative-X tilt"): "Latest X tilt · no setup",
    (DIRECT_KEY, "Latest negative-X acceleration"): "Latest X acceleration · no setup",
    ("refined calibration FIR", "projections, 0s taps, alpha=30"): "Projection ridge · α 30",
    ("refined calibration FIR", "projections, 0.3s taps, alpha=100"): "Projection ridge · 0.3 s history",
    ("calibration FIR", "0.5s taps, alpha=100"): "Short-calibration FIR",
    ("tilt", "tilt minus circular trailing 6s ols"): "Tilt · 6 s drift removal",
    ("refined bandpass", "XYZ 0.08-0.3Hz ols"): "XYZ bandpass · 0.08–0.30 Hz",
    ("exponential baseline", "PCA minus EMA tau=3s range"): "PCA · 3 s EMA detrending",
    ("Butterworth", "calibration covariance 0-0.35Hz ols"): "Covariance · low-pass 0.35 Hz",
    ("refined bandpass", "tilt 0.08-0.3Hz ols"): "Tilt bandpass · 0.08–0.30 Hz",
    ("moving baseline", "PCA minus trailing 6s ols"): "PCA · 6 s moving baseline",
    ("refined calibration FIR", "projections, 0s taps, alpha=100"): "Projection ridge · α 100",
    ("Butterworth", "calibration covariance 0.025-0.3Hz ols"): "Covariance · 0.025–0.30 Hz",
    ("recursive tangent PCA", "gravity tau=4s, covariance tau=20s range"): "Recursive tangent PCA · range",
    ("refined bandpass", "tilt 0.065-0.22Hz ols"): "Signed tilt · 0.065–0.22 Hz",
    ("MesmerPrism-inspired", "XZ PCA, adaptive bounds"): "XZ PCA · adaptive bounds",
    ("adaptive amplitude", "bandpass PCA, RMS 15s range"): "Bandpass PCA · adaptive amplitude",
    ("adaptive demodulation", "PCA, carrier bank 0.07-0.35Hz, tau=1s ols"): "Adaptive demodulation · 1 s",
}
METRICS = {
    8: "Joint rank", 2: "Target correlation", 5: "Vernier correlation", 3: "Target phase locking",
    6: "Vernier phase locking", 4: "Target rate error", 7: "Vernier rate error",
}


def winner_catalog(benchmark):
    if benchmark.get("format") != "respyra-feedback-agreement-v1":
        raise ValueError("Unsupported feedback benchmark")
    methods = [tuple(method) for method in benchmark["methods"]]
    later = REPLAY_RANKING in benchmark["groups"]
    overall = REPLAY_RANKING if later else BALANCED
    selected = {}

    def ranked(scope, mode, metric):
        direction = 1 if metric in (4, 7, 8) else -1
        return sorted((row for row in benchmark["groups"][scope][mode] if methods[row[0]] != REFERENCE),
                      key=lambda row: (-row[1], direction * row[metric]))

    def add(row, reason):
        index = row[0]
        method = methods[index]
        column = None if later else BUILT_IN.get(method)
        entry = selected.setdefault(method, dict(id=column or f"winner_{index}", method=list(method),
                                                    label=LABELS.get(method, method[1]),
                                                    legacy=column is not None, wins=[]))
        entry["wins"].append(reason)

    for mode in ("display", "raw"):
        for metric, label in METRICS.items():
            suffix = " · calibration scale" if mode == "raw" else ""
            add(ranked(overall, mode, metric)[0], label + suffix)
        families = set()
        for row in ranked(overall, mode, 8):
            family = methods[row[0]][0]
            if family in families:
                continue
            add(row, "Leading joint family" + suffix)
            families.add(family)
            if len(families) == 3:
                break

    joint = ranked(overall, "display", 8)
    if later:
        # Include the joint leader in every setup and smoothing mode in the replay shortlist.
        for mode, label in (("paired", "Paired setup"), ("paced", "Paced setup"), ("uncued", "Uncued setup"),
                            ("none", "No setup"), ("smoothed", "Smoothed"), ("direct", "Direct sample")):
            eligible = {methods[row[0]]: tuple(row[1:8]) for row in joint if mode in tracker_mode(methods[row[0]])}
            positions = {methods[row[0]]: row[0] for row in joint if methods[row[0]] in eligible}
            rank = min(rank_rows(eligible, positions), key=lambda row: (-row[1], row[8]))
            add(rank, f"{label} joint leader")
        paced = [row for row in ranked(overall, "display", 5) if methods[row[0]][0] == PACED_KEY]
        add(paced[1], "Paced Vernier correlation runner-up")
        for row in joint:
            if len(selected) >= 16:
                break
            if methods[row[0]] not in selected:
                add(row, "Joint shortlist")
        if len(selected) != 16:
            raise ValueError(f"Expected 16 replay winners, found {len(selected)}")
    else:
        for scope in ("Pilot 1", "Pilot 2", *CONDITIONS):
            condition = scope.removesuffix("_no_feedback")
            cue = "gray target" if scope.endswith("_no_feedback") else "color target"
            label = f"{condition.capitalize()} breathing · {cue}" if scope in CONDITIONS else scope
            add(ranked(scope, "display", 8)[0], label)
    ordered = (methods[row[0]] for row in joint)
    for rank, method in enumerate((method for method in ordered if method in selected), 1):
        selected[method].update(rank=rank, group="overall" if rank <= 6 else "other")
    return sorted(selected.values(), key=lambda entry: entry["rank"])


def trial_rows(time, samples, available, start, end):
    first, stop = np.searchsorted(time, (start, end))
    elapsed = np.rint((time[first:stop] - start) * 1000).astype(int)
    stop = first + np.searchsorted(elapsed, DURATION_MS, side="right")
    times = elapsed[:stop - first].tolist()
    if not times or times[0] < 0 or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("Unexpected candidate replay timestamps")
    segment = samples[first:stop].round(6)
    valid = available[first:stop, None] & np.isfinite(segment)
    values = np.where(valid, segment.astype(object), None)
    return [[timestamp, *row] for timestamp, row in zip(times, values.tolist(), strict=True)]


def export(data, benchmark, destination):
    scores = json.loads(benchmark.read_bytes())
    scores["groups"].pop(REPLAY_RANKING, None)
    previous = [tuple(entry["method"]) for entry in winner_catalog(scores)]
    metadata = json.loads((data / "reconstructed-feedback/reconstruction.json").read_bytes())["recordings"]
    directories = sorted(path.parent for path in (data / "xdf-csv").glob("*/metadata.json"))
    if len(directories) != 2:
        raise ValueError("Expected the two pilot recordings")
    adr = read_adr(data / "breathing-benchmark/paired-breathing.csv")
    pilots = []
    for directory, meta in zip(directories, metadata, strict=True):
        streams = read_recording(directory)
        stamps, labels, _ = streams["markers"]
        origin, *_, trials = parse_markers(stamps, labels)
        recording, signals = comparison_signals(streams, meta, previous, adr[meta["recording_id"]])
        pilots.append((recording, signals, trial_annotations(trials, labels, origin)))

    update_benchmark(scores, [score_later_trials(recording, signals) for recording, signals, _ in pilots])
    catalog = winner_catalog(scores)
    groups = {name: [entry for entry in catalog if entry["group"] == name] for name in ("overall", "other")}
    tracks = {name: {} for name in groups}
    for pilot, (recording, signals, annotations) in enumerate(pilots):
        for group, entries in groups.items():
            samples = np.column_stack([signals[tuple(entry["method"])] for entry in entries])
            for trial in annotations:
                key = trial["condition"], trial["condition_repeat"], pilot
                tracks[group][key] = trial_rows(recording.time, samples, np.ones(len(recording.time), dtype=bool),
                                                trial["tracking_start_s"], trial["tracking_end_s"])

    with TemporaryDirectory(dir=destination) as folder:
        stage = Path(folder)
        for group, entries in groups.items():
            trials = [{"condition": condition, "repeat": repeat,
                       "tracks": [tracks[group][condition, repeat, pilot] for pilot in range(2)]}
                      for condition, repeat in product(CONDITIONS, REPEATS)]
            payload = {"format": "respyra-winner-traces-v1", "columns": [entry["id"] for entry in entries], "trials": trials}
            write_json(stage / f"pilot-winners-{group}.json", payload)
        write_json(stage / "pilot-winners.json", {"format": "respyra-winner-catalog-v1", "entries": catalog})
        write_json(stage / "pilot-feedback-agreement.json", scores)
        for filename in ("pilot-winners-overall.json", "pilot-winners-other.json", "pilot-winners.json",
                         "pilot-feedback-agreement.json"):
            (stage / filename).replace(destination / filename)
    print(f"Exported {len(catalog)} winners across 36 matched trials for both pilots.")


def write_json(path, payload):
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--destination", type=Path, default=ROOT / "docs/replay")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        export(args.data, ROOT / "docs/replay/pilot-feedback-agreement.json", args.destination)
