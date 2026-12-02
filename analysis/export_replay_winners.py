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

from benchmark_feedback_agreement import BALANCED, REFERENCE, adr_candidates, feedback_candidates, read_adr
from export_waveform_reference import WAVES, trial_annotations
from export_waveform_replay import CONDITIONS, DURATION_MS, REPEATS
from reconstruct_pilot_feedback import ROOT, parse_markers, read_recording
from validate_pilot_breathing import load_recording


BUILT_IN = {WAVES[column]: column for column in ("wave_calibration_fir", "wave_signed_tilt_bandpass")}
LABELS = {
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
    selected = {}

    def ranked(scope, mode, metric):
        direction = 1 if metric in (4, 7, 8) else -1
        return sorted((row for row in benchmark["groups"][scope][mode] if methods[row[0]] != REFERENCE),
                      key=lambda row: (-row[1], direction * row[metric]))

    def add(row, group, reason):
        index = row[0]
        method = methods[index]
        column = BUILT_IN.get(method)
        entry = selected.setdefault(method, dict(id=column or f"winner_{index}", method=list(method),
                                                    label=LABELS.get(method, method[1]), group=group,
                                                    legacy=column is not None, wins=[]))
        entry["wins"].append(reason)

    for mode, group in (("display", "overall"), ("raw", "other")):
        for metric, label in METRICS.items():
            suffix = " · calibration scale" if mode == "raw" else ""
            add(ranked(BALANCED, mode, metric)[0], group, label + suffix)
        families = set()
        for row in ranked(BALANCED, mode, 8):
            family = methods[row[0]][0]
            if family in families:
                continue
            add(row, "other", "Leading joint family" + suffix)
            families.add(family)
            if len(families) == 3:
                break

    for scope in ("Pilot 1", "Pilot 2", *CONDITIONS):
        condition = scope.removesuffix("_no_feedback")
        cue = "gray target" if scope.endswith("_no_feedback") else "color target"
        label = f"{condition.capitalize()} breathing · {cue}" if scope in CONDITIONS else scope
        add(ranked(scope, "display", 8)[0], "other", label)
    ordered = (methods[row[0]] for row in ranked(BALANCED, "display", 8))
    for rank, method in enumerate((method for method in ordered if method in selected), 1):
        selected[method]["rank"] = rank
    return list(selected.values())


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
    catalog = winner_catalog(json.loads(benchmark.read_bytes()))
    groups = {name: [entry for entry in catalog if entry["group"] == name and not entry["legacy"]]
              for name in ("overall", "other")}
    metadata = json.loads((data / "reconstructed-feedback/reconstruction.json").read_bytes())["recordings"]
    directories = sorted(path.parent for path in (data / "xdf-csv").glob("*/metadata.json"))
    if len(directories) != 2:
        raise ValueError("Expected the two pilot recordings")
    adr_needed = any(entry["method"][0] == "Polar Stream Mini" for entries in groups.values() for entry in entries)
    adr = read_adr(data / "breathing-benchmark/paired-breathing.csv") if adr_needed else {}
    tracks = {name: {} for name in groups}
    for pilot, (directory, meta) in enumerate(zip(directories, metadata, strict=True)):
        streams = read_recording(directory)
        stamps, labels, _ = streams["markers"]
        origin, *_, trials = parse_markers(stamps, labels)
        recording = load_recording(directory, meta, streams=streams)
        first, signals = feedback_candidates(recording, meta["calibration"])
        time = recording.time[first:]
        if adr_needed:
            signals.update(adr_candidates(adr[meta["recording_id"]], time))
        annotations = trial_annotations(trials, labels, origin)
        for group, entries in groups.items():
            samples = np.column_stack([signals[tuple(entry["method"])] for entry in entries])
            for trial in annotations:
                key = trial["condition"], trial["condition_repeat"], pilot
                tracks[group][key] = trial_rows(time, samples, recording.available[first:],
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
        for filename in ("pilot-winners-overall.json", "pilot-winners-other.json", "pilot-winners.json"):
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
