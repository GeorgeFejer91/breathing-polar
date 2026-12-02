# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.6", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare real-time Polar signal filters and directional decoders on the pilots."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import reconstruct_pilot_feedback as replay
from polar_signal_processing import (
    band, binary_metrics, calibrate, demodulate, direction, ema,
    recursive_tangent_projection, rolling_projection, taps, trailing_mean,
)
from validate_pilot_breathing import HZ, average, load_recording, wave_metrics, write_table
from validate_pilot_tilt import remove_tilt_baseline, signed_tilt


@dataclass
class FilterBank:
    waves: dict
    features: dict
    first: int


def axes_for_calibration(axes, target, calibration):
    centered = axes[calibration] - axes[calibration].mean(axis=0)
    _, _, vectors = np.linalg.svd(centered, full_matrices=False)
    force = target[calibration] - target[calibration].mean()
    cross = centered.T @ force
    anchor = vectors[0] * (-1 if vectors[0] @ cross < 0 else 1)
    covariance = centered.T @ centered
    weights = np.linalg.solve(covariance + np.eye(covariance.shape[0]) * max(0.15 * np.trace(covariance), 1e-10), cross)
    weights /= max(np.linalg.norm(weights), 1e-10)
    return anchor, weights


def build_filters(rec, cal):
    first = int(np.flatnonzero(rec.available)[0])
    reference = rec.reference[first:]
    calibration = ((rec.time[first:] >= cal["start_s"]) & (rec.time[first:] < cal["end_s"])
                   & rec.available[first:] & np.isfinite(reference))
    if calibration.sum() < 20 or np.any(rec.trial[first:][calibration] != 0):
        raise ValueError("Expected pretrial paired calibration")
    axes = rec.features["axes"][first:]
    orientation = rec.features["orientation"][first:]
    anchor, _ = axes_for_calibration(axes, reference, calibration)
    gravity = orientation[calibration].mean(axis=0)
    gravity /= np.linalg.norm(gravity)
    lateral = np.cross(gravity, anchor)
    lateral /= max(np.linalg.norm(lateral), 1e-10)
    tilt = signed_tilt(orientation, orientation[calibration])
    norm = np.linalg.norm(axes, axis=1)
    waves = {("existing", "ChestDT-200s"): rec.fixed["cal_dt"][first:],
             ("existing", "ChestDT-20s"): rec.refinements["cal_dt20"][first:],
             ("existing", "ChestPCA"): rec.fixed["cal_pca"][first:],
             ("existing", "calibration-only ridge"): rec.refinements["cal_ridge_15s"][first:],
             ("paced target", "recorded cue"): rec.cue[first:, 0],
             ("constant", "0.5"): np.full(len(axes), 0.5)}

    def add(family, name, values, modes=("ols", "range")):
        for mode in modes:
            waves[family, f"{name} {mode}"] = calibrate(values, reference, calibration, mode)

    add("tilt", "fixed tilt", tilt)
    for seconds in (6, 10, 20, 45):
        highpassed = axes - trailing_mean(axes, seconds * HZ)
        add("moving baseline", f"PCA minus trailing {seconds}s", highpassed @ anchor)
        add("tilt", f"tilt minus circular trailing {seconds}s", remove_tilt_baseline(tilt, seconds * HZ))
        add("magnitude", f"magnitude minus trailing {seconds}s", norm - trailing_mean(norm, seconds * HZ))
    for seconds in (1.5, 3, 6, 12):
        highpassed = axes - ema(axes, seconds)
        add("exponential baseline", f"PCA minus EMA tau={seconds}s", highpassed @ anchor)

    causal_band = band(axes, 0.04, 0.45)
    for low, high in ((0, 0.35), (0.025, 0.3), (0.04, 0.45), (0.065, 0.3), (0.075, 0.7)):
        filtered = band(axes, low, high)
        pc, regression_axis = axes_for_calibration(filtered, reference, calibration)
        for label, vector in (("calibration PCA", pc), ("calibration covariance", regression_axis)):
            add("Butterworth", f"{label} {low:g}-{high:g}Hz", filtered @ vector)
        add("tilt", f"tilt Butterworth {low:g}-{high:g}Hz", band(tilt, low, high))
    for seconds in (12, 24, 48):
        adaptive = rolling_projection(causal_band, anchor, seconds * HZ)
        add("rolling PCA", f"band 0.04-0.45Hz, {seconds}s covariance", adaptive)
    for gravity_seconds in (2, 4, 8):
        for covariance_seconds in (8, 20):
            adaptive = recursive_tangent_projection(orientation, anchor, gravity_seconds, covariance_seconds)
            add("recursive tangent PCA", f"gravity tau={gravity_seconds}s, covariance tau={covariance_seconds}s", adaptive)

    recent = (axes - trailing_mean(axes, 20 * HZ)) @ anchor
    for lp in (0.25, 0.45, 0.7):
        filtered = band(recent, 0, lp)
        derivative = (filtered - taps(filtered, (5,))[:, 0]) * HZ / 5
        for lead in (0, 0.5, 1.0, 1.5):
            add("slope compensation", f"PCA, trailing 20s, lowpass {lp}Hz, slope lead {lead}s",
                filtered + lead * derivative)
    for seconds in (15, 30, 60):
        for name, source in (("PCA trailing 20s", recent), ("bandpass PCA", causal_band @ anchor)):
            energy = np.sqrt(np.maximum(trailing_mean(source ** 2, seconds * HZ), 0))
            floor = max(0.35 * np.sqrt(np.mean(source[calibration] ** 2)), 1e-9)
            add("adaptive amplitude", f"{name}, RMS {seconds}s", source / np.maximum(floor, energy))
    for seconds in (1, 2, 4):
        add("adaptive demodulation", f"PCA, carrier bank 0.07-0.35Hz, tau={seconds}s",
            demodulate(recent, (0.07, 0.09, 0.12, 0.16, 0.22, 0.28, 0.35), seconds))
        add("task-rate sensitivity", f"PCA, 0.10Hz carrier, tau={seconds}s",
            demodulate(recent, (0.10,), seconds))

    # Targeted second pass around the first run's leading rate-neutral filters.
    for low, high in ((0.015, 0.22), (0.025, 0.22), (0.025, 0.38), (0.035, 0.3),
                      (0.05, 0.3), (0.065, 0.22), (0.065, 0.38), (0.08, 0.3)):
        filtered = band(axes, low, high)
        _, covariance_axis = axes_for_calibration(filtered, reference, calibration)
        add("refined bandpass", f"XYZ {low:g}-{high:g}Hz", filtered @ covariance_axis, ("ols",))
        add("refined bandpass", f"tilt {low:g}-{high:g}Hz", band(tilt, low, high), ("ols",))

    # All learned filters are causal FIRs on these current/past channels.
    projection = np.column_stack((recent, causal_band @ anchor, tilt - ema(tilt, 4),
                                  rec.refinements["cal_dt20"][first:]))
    aligned = (axes - trailing_mean(axes, 20 * HZ)) @ np.column_stack((anchor, lateral, gravity))
    signals = {"projections": projection, "calibration-aligned XYZ": aligned,
               "projection + XYZ": np.column_stack((projection, aligned))}
    features = {}
    for channel, source in signals.items():
        for seconds, delays in ((0.6, (0, 3, 6)), (1.5, (0, 5, 10, 15)),
                                (3, (0, 5, 10, 15, 20, 30)), (5, (0, 5, 10, 20, 30, 40, 50))):
            name = f"{channel}, {seconds}s taps"
            features[name] = taps(source, delays)
    for seconds, delays in ((0.5, (0, 5)), (1.5, (0, 5, 10, 15))):
        design = taps(projection, delays)
        scaler = StandardScaler().fit(design[calibration])
        scaled = scaler.transform(design)
        for alpha in (10, 100):
            model = Ridge(alpha=alpha).fit(scaled[calibration], reference[calibration])
            waves["calibration FIR", f"{seconds}s taps, alpha={alpha}"] = model.predict(scaled)
    tilt_band = band(tilt, 0.025, 0.3)
    enriched = np.column_stack((projection, tilt_band, band(tilt, 0.065, 0.3)))
    for name, source in (("projections", projection), ("projections + filtered tilt", enriched)):
        for seconds, delays in ((0, (0,)), (0.3, (0, 2, 3)), (0.8, (0, 4, 8))):
            design = taps(source, delays)
            scaler = StandardScaler().fit(design[calibration])
            scaled = scaler.transform(design)
            for alpha in (10, 30, 100):
                model = Ridge(alpha=alpha).fit(scaled[calibration], reference[calibration])
                waves["refined calibration FIR", f"{name}, {seconds}s taps, alpha={alpha}"] = model.predict(scaled)
    return FilterBank(waves, features, first)


def trial_samples(rec, bank, trial_ids, binary=False):
    eligible = rec.valid[bank.first:]
    if binary:
        eligible = eligible & np.isin(rec.phase[bank.first:], (0, 1))
    trials = rec.trial[bank.first:]
    return {trial: np.flatnonzero(eligible & (trials == trial)) for trial in trial_ids}


def evaluate(rec, bank, trials, predictions, outcome):
    actual = (rec.reference if outcome == "waveform" else rec.phase)[bank.first:]
    available = rec.available[bank.first:]
    for trial, indices in trials.items():
        have = available[indices]
        if outcome == "waveform":
            metrics = wave_metrics(actual[indices[have]], predictions[indices[have]])
            metrics["coverage"] = float(have.mean())
        else:
            metrics = binary_metrics(actual[indices], np.where(have, predictions[indices], -1))
        yield {"trial": int(trial), "samples": len(indices), **metrics}


def fixed_candidates(bank):
    for (family, name), waveform in bank.waves.items():
        yield family, name, "waveform", waveform
        if family != "constant":
            for delay in (2, 5, 8, 10, 15, 20):
                yield family, f"{name}, slope {delay / HZ:g}s", "binary", direction(waveform, delay)


def trained_candidates(train, train_bank, test_bank, train_trials):
    keep = np.isin(train.trial[train_bank.first:], train_trials)
    keep &= train.valid[train_bank.first:] & train.available[train_bank.first:]
    actual = train.reference[train_bank.first:][keep]
    phase = train.phase[train_bank.first:][keep]
    binary = np.isin(phase, (0, 1))
    for name, matrix in train_bank.features.items():
        scaler = StandardScaler().fit(matrix[keep])
        fit = scaler.transform(matrix[keep])
        predict = scaler.transform(test_bank.features[name])
        for penalty in (0.01, 0.10, 1.0):
            label = f"{name}, ridge={penalty:g}"
            waveform = Ridge(alpha=penalty * len(fit)).fit(fit, actual).predict(predict)
            yield "trained FIR", label, "waveform", waveform
            for delay in (2, 5, 10):
                yield "trained FIR slope", f"{label}, slope {delay / HZ:g}s", "binary", direction(waveform, delay)
        for penalty in (0.01, 0.1, 1.0):
            model = LogisticRegression(C=1 / (penalty * binary.sum()), class_weight="balanced", max_iter=250)
            model.fit(fit[binary], phase[binary])
            yield "trained phase FIR", f"{name}, logistic penalty={penalty:g}", "binary", model.predict(predict)


def score(rec, bank, trial_ids, candidates):
    groups = {outcome: trial_samples(rec, bank, trial_ids, outcome == "binary")
              for outcome in ("waveform", "binary")}
    for family, method, outcome, prediction in candidates:
        for row in evaluate(rec, bank, groups[outcome], prediction, outcome):
            yield {"family": family, "method": method, "outcome": outcome, **row}


METRICS = ("rmse", "pearson_r", "ccc", "bias", "macro_f1", "balanced_accuracy", "coverage")
METHOD = ("family", "method", "outcome")


def rank(row):
    return row["rmse"] if row["outcome"] == "waveform" else -row["macro_f1"]


def selections(scores):
    families = defaultdict(list)
    for row in average(scores, METHOD, METRICS):
        families[row["family"], row["outcome"]].append(row)
    winners = [min(rows, key=rank) for rows in families.values()]
    return {tuple(winner[key] for key in METHOD) for winner in winners}


def plot_waveforms(recordings, banks, scores, output):
    from matplotlib import pyplot as plt

    transfer = max((r for r in scores if r["regime"] == "transfer" and r["outcome"] == "waveform"
                    and r["family"] not in ("paced target", "task-rate sensitivity", "constant", "trained FIR")),
                   key=lambda r: r["ccc"])
    forward = min((r for r in scores if r["regime"] == "forward" and r["outcome"] == "waveform"
                   and r["family"] == "trained FIR"), key=rank)
    figure, panels = plt.subplots(2, 1, figsize=(8.8, 4.8), sharex=True, sharey=True, layout="constrained")
    for number, (axis, rec, bank) in enumerate(zip(panels, recordings, banks, strict=True), start=1):
        candidate = (forward["family"], forward["method"], "waveform")
        learned = next(wave for *key, wave in trained_candidates(rec, bank, bank, range(1, 29))
                       if tuple(key) == candidate)
        calibrated = bank.waves[transfer["family"], transfer["method"]]
        trial = rec.trial[bank.first:] == 29
        elapsed = rec.time[bank.first:][trial] - rec.time[bank.first:][trial][0]
        belt = np.where(rec.valid, rec.reference, np.nan)[bank.first:][trial]
        axis.plot(elapsed, belt, color="#24272b", label="Vernier", linewidth=1.7)
        ready = rec.available[bank.first:][trial]
        axis.plot(elapsed, np.where(ready, calibrated[trial], np.nan), color="#a24912",
                  linestyle="--", label="Short calibration only", linewidth=1.4)
        axis.plot(elapsed, np.where(ready, learned[trial], np.nan), color="#005988",
                  linestyle="-.", label="Fitted on earlier trials", linewidth=1.4)
        axis.set_title(f"Recording {number}", loc="left", fontsize=10)
        axis.grid(axis="y", color="#dbdde0")
        axis.spines[["top", "right"]].set_visible(False)
    handles, labels = panels[0].get_legend_handles_labels()
    figure.legend(handles, labels, frameon=False, fontsize=9, ncols=3, loc="outside lower center")
    panels[-1].set_xlabel("Time from first tracking sample (s)")
    figure.supylabel("Waveform (fraction of calibration span)")
    figure.suptitle("Real-time waveform estimates on trial 29", fontsize=13, fontweight="bold")
    figure.savefig(output, dpi=170)
    plt.close(figure)


def run(data, output):
    manifest = json.loads((data / "reconstructed-feedback/reconstruction.json").read_text(encoding="utf-8"))
    directories = sorted(path.parent for path in (data / "xdf-csv").glob("*/metadata.json"))
    recordings = [load_recording(path, meta) for path, meta in zip(directories, manifest["recordings"], strict=True)]
    banks = [build_filters(rec, meta["calibration"]) for rec, meta in zip(recordings, manifest["recordings"], strict=True)]
    if len(recordings) != 2 or any(set(rec.trial[rec.valid]) != set(range(1, 37)) for rec in recordings):
        raise ValueError("Expected both recordings with 36 valid pilot tracking trials each")
    rows = []
    for test_index, (test, test_bank) in enumerate(zip(recordings, banks, strict=True)):
        splits = [("transfer", 1 - test_index, 36, range(1, 37))]
        splits += [("forward", test_index, stop, range(stop + 1, stop + 9)) for stop in (12, 20, 28)]
        for regime, train_index, stop, test_trials in splits:
            train, train_bank = recordings[train_index], banks[train_index]
            boundary = stop * 2 // 3
            fixed = score(train, train_bank, range(boundary + 1, stop + 1), fixed_candidates(train_bank))
            learned = score(train, train_bank, range(boundary + 1, stop + 1),
                            trained_candidates(train, train_bank, train_bank, range(1, boundary + 1)))
            chosen = selections([*fixed, *learned])
            fixed = score(test, test_bank, test_trials, fixed_candidates(test_bank))
            learned = score(test, test_bank, test_trials,
                            trained_candidates(train, train_bank, test_bank, range(1, stop + 1)))
            for row in [*fixed, *learned]:
                selected = tuple(row[key] for key in METHOD) in chosen
                rows.append({"regime": regime, "recording": test.id, "training_recording": train.id,
                             "training_last_trial": stop, "inner_selected": selected, **row})
            print(f"{regime} {test_index + 1}/2, test trials {test_trials.start}-{test_trials.stop - 1}", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    write_table(output / "trial-scores.csv", rows)
    rec_scores = average(rows, ("regime", "recording", *METHOD), METRICS)
    pooled = average(rec_scores, ("regime", *METHOD), METRICS)
    write_table(output / "recording-scores.csv", rec_scores)
    write_table(output / "candidate-scores.csv", sorted(pooled, key=lambda row: (row["regime"], row["outcome"], rank(row))))
    selected = average([row for row in rows if row["inner_selected"]], ("regime", "recording", "family", "outcome"), METRICS)
    write_table(output / "inner-selected-family-scores.csv", average(selected, ("regime", "family", "outcome"), METRICS))
    plot_waveforms(recordings, banks, pooled, output / "waveform-examples.png")
    for regime in ("transfer", "forward"):
        for outcome in ("waveform", "binary"):
            matches = sorted((row for row in pooled if row["regime"] == regime and row["outcome"] == outcome), key=rank)
            seen = set()
            for row in matches:
                if row["family"] not in seen:
                    print(regime, outcome, row["family"], row["method"], f"{rank(row):.4f}")
                    seen.add(row["family"])
    print(f"{len(pooled) // 2} outcome-specific candidates, {len(rows)} trial scores, {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=replay.ROOT / "data")
    parser.add_argument("--output", type=Path, default=replay.ROOT / "data/pilot-processing")
    args = parser.parse_args()
    with threadpool_limits(1):
        run(args.data, args.output)
