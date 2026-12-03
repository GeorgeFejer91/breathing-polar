"""Local exploratory evaluation of causal debounce and phase transitions."""

import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "analysis"))
from benchmark_polar_processing import build_filters, trained_candidates, trial_samples, write_table
from polar_signal_processing import HZ, binary_metrics, direction, taps
from validate_pilot_breathing import load_recording


def stabilize(slope, threshold, dwell):
    state = -1
    candidate = -1
    run = 0
    out = np.full(len(slope), -1, dtype=int)
    for i, value in enumerate(slope):
        next_state = 0 if value > threshold else 1 if value < -threshold else -1
        run = run + 1 if candidate == next_state else 1
        candidate = next_state
        if candidate >= 0 and run >= dwell:
            state = candidate
        out[i] = state
    return out


def changes(labels, max_gap):
    known = np.flatnonzero(np.isin(labels, (0, 1)))
    before, after = known[:-1], known[1:]
    change = (labels[before] != labels[after]) & ((after - before) <= max_gap)
    return after[change], labels[after[change]]


def match(reference, estimate, tolerance):
    actual_time, actual_label = reference
    predicted_time, predicted_label = estimate
    offsets = []
    for label in (0, 1):
        actual = actual_time[actual_label == label]
        predicted = predicted_time[predicted_label == label]
        i = j = 0
        while i < len(actual) and j < len(predicted):
            delta = predicted[j] - actual[i]
            if abs(delta) <= tolerance:
                offsets.append(delta / HZ)
                i += 1
                j += 1
            elif delta < 0:
                j += 1
            else:
                i += 1
    return offsets


def score(rec, bank, predictions, trial_ids):
    phase = rec.phase[bank.first:]
    trial = rec.trial[bank.first:]
    ready = rec.available[bank.first:]
    valid = rec.valid[bank.first:]
    phase = np.where(valid, phase, -1)
    predictions = np.where(ready, predictions, -1)
    for number, indices in trial_samples(rec, bank, trial_ids, binary=True).items():
        row = binary_metrics(phase[indices], predictions[indices])
        sample = trial == number
        ref = changes(phase[sample], max_gap=25)
        pred = changes(predictions[sample], max_gap=1)
        matches = match(ref, pred, tolerance=10)
        yield {"trial": number, **row, "reference_events": len(ref[0]), "predicted_events": len(pred[0]),
               "event_matches": len(matches), "matched_offset_sum_s": sum(matches),
               "matched_absolute_error_sum_s": sum(abs(offset) for offset in matches)}


def run():
    assert changes(np.array([0, -1, 1, 1, 0]), 2)[0].tolist() == [2, 4]
    assert stabilize(np.array([0., 1, 1, -1, 1, -1, -1]), 0.1, 2).tolist() == [-1, -1, 0, 0, 0, 0, 1]
    assert match((np.array([10, 22]), np.array([0, 1])), (np.array([12, 32]), np.array([0, 0])), 10) == [0.2]
    data = Path(__file__).resolve().parents[1]
    manifest = json.loads((data / "reconstructed-feedback/reconstruction.json").read_text(encoding="utf-8"))
    directories = sorted(p.parent for p in (data / "xdf-csv").glob("*/metadata.json"))
    scores = []
    for rec_num, (folder, info) in enumerate(zip(directories, manifest["recordings"], strict=True), start=1):
        rec = load_recording(folder, info)
        cal = info["calibration"]
        bank = build_filters(rec, cal)
        wave = bank.waves["refined calibration FIR", "projections, 0.3s taps, alpha=10"]
        slope = wave - taps(wave, (15,))[:, 0]
        time = rec.time[bank.first:]
        in_cal = (time >= cal["start_s"] + 1.5) & (time < cal["end_s"]) & rec.available[bank.first:]
        threshold = 0.10 * np.quantile(np.abs(slope[in_cal]), 0.90)
        predictions = {"ChestDT-200s, slope 0.8s": direction(rec.fixed["cal_dt"][bank.first:], 8),
                       "ChestDT-20s, slope 0.8s": direction(rec.refinements["cal_dt20"][bank.first:], 8),
                       "Calibrated slope": direction(wave, 15),
                       "Calibrated slope + deadband": stabilize(slope, threshold, 1),
                       "Calibrated slope + debounce": stabilize(slope, 0, 2),
                       "Calibrated slope + both": stabilize(slope, threshold, 2)}
        for name, estimate in predictions.items():
            for row in score(rec, bank, estimate, range(1, 37)):
                scores.append({"recording": rec_num, "split": "all", "method": name, **row})
        for stop in (12, 20, 28):
            name = "projection + XYZ, 5s taps, logistic penalty=0.01"
            desired = ("trained phase FIR", name, "binary")
            estimate = next(pred for *key, pred in trained_candidates(rec, bank, bank, range(1, stop + 1))
                            if tuple(key) == desired)
            for label, pred in (("Short-calibration slope", predictions["Calibrated slope"]), ("Session-fitted logistic FIR", estimate)):
                for row in score(rec, bank, pred, range(stop + 1, stop + 9)):
                    scores.append({"recording": rec_num, "split": "forward", "method": label, **row})
    write_table(data / "pilot-processing/phase-followup-scores.csv", scores)


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
