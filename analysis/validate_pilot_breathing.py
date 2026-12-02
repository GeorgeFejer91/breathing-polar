# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.6", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare causal Polar respiration estimators on the existing Respyra pilots."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import platform
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
from scipy.signal import find_peaks
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

import reconstruct_pilot_feedback as replay


HZ = 10
CLASSES = ("expansion", "contraction", "plateau")
FAMILIES = ("projected", "axes", "detrend", "orientation", "motion", "history")
FAMILY_SETS = {
    "projected": ("projected",),
    "axes": ("axes",),
    "detrend": ("detrend",),
    "orientation": ("orientation",),
    "motion": ("motion",),
    "projected_history": ("projected", "history"),
    "projected_axes": ("projected", "axes", "detrend"),
    "all": FAMILIES,
    **{f"without_{name}": tuple(key for key in FAMILIES if key != name) for name in FAMILIES},
}
PRIMARY_SETS = ("projected", "axes", "detrend", "orientation", "motion", "projected_history", "projected_axes", "all")


@dataclass
class Recording:
    id: str
    time: np.ndarray
    trial: np.ndarray
    condition: np.ndarray
    reference: np.ndarray
    phase: np.ndarray
    phase_threshold: float
    valid: np.ndarray
    available: np.ndarray
    features: dict
    fixed: dict
    cue: np.ndarray
    refinements: dict


def step_back(values, count):
    return values[np.maximum(np.arange(len(values)) - count, 0)]


def phase_labels(derivative, threshold, hold_samples=8):
    labels = np.full(len(derivative), -1, dtype=int)
    labels[derivative > threshold] = 0
    labels[derivative < -threshold] = 1
    flat = np.isfinite(derivative) & (np.abs(derivative) <= threshold)
    boundaries = np.flatnonzero(np.diff(np.r_[False, flat, False]))
    for start, stop in zip(boundaries[::2], boundaries[1::2], strict=True):
        if stop - start >= hold_samples:
            labels[start:stop] = 2
    return labels


def phase_rule(wave, threshold):
    slope = (wave - step_back(wave, 6)) * HZ / 6
    labels = np.full(len(wave), -1, dtype=int)
    labels[slope > threshold] = 0
    labels[slope < -threshold] = 1
    flat = np.isfinite(slope) & (np.abs(slope) <= threshold)
    # A causal plateau can be emitted only after the eight quiet samples have arrived.
    run = np.arange(len(flat)) - np.maximum.accumulate(np.where(flat, -1, np.arange(len(flat))))
    labels[flat & (run >= 8)] = 2
    return labels


def calibrated_projection(values, bounds):
    if bounds is None:
        raise ValueError("A replay channel has no usable initial calibration")
    sign, center, lo, hi = bounds
    return 0.5 + (sign * values - center) / (hi - lo)


def load_recording(directory, info, *, streams=None, polar_clock=False):
    if streams is None:
        streams = replay.read_recording(directory)
    marker_time, labels, _ = streams["markers"]
    origin, _, _, _, _, trials = replay.parse_markers(marker_time, labels)
    belt_time, force, _ = streams["Respiration"]
    target_time, target, _ = streams["stim"]
    acc_time, accel, rate = streams["Accelerometer"]
    # Pilot packet availability was inferred and verified during reconstruction.
    packet, ema, dt = replay.polar_packet_snapshots(acc_time, accel, rate)
    cal = info["calibration"]
    cal_start, cal_end = origin + cal["start_s"], origin + cal["end_s"]
    window = (belt_time >= cal_start - 1e-8) & (belt_time < cal_end - 1e-8)
    cal_index = replay.previous_indices(packet, belt_time[window])
    age = belt_time[window] - packet[cal_index]
    ready = (cal_index >= 0) & (age <= 1)
    force = force[:, 0]
    center, axis, bounds = replay.fit_polar_calibration(force[window][ready], ema[cal_index[ready]], dt[cal_index[ready]])

    first = packet[0] if polar_clock else min(packet[0], belt_time[0])
    time = first + np.arange(int((trials[-1][-1] - first) * HZ) + 1) / HZ
    i = replay.previous_indices(packet, time)
    packet_age = time - packet[i]
    available = (i >= 0) & (packet_age <= 1)
    trial = np.zeros(len(time), dtype=int)
    condition = np.full(len(time), "", dtype="U32")
    for number, name, _, start, stop in trials:
        track = (time >= start) & (time < stop)
        trial[track], condition[track] = number, name

    span = cal["display_max_n"] - cal["display_min_n"]
    reference = 0.5 + (np.interp(time, belt_time, force) - cal["center_n"]) / span
    left = np.clip(replay.previous_indices(belt_time, time), 0, len(belt_time) - 2)
    good_belt = (time >= belt_time[0]) & (time <= belt_time[-1]) & (belt_time[left + 1] - belt_time[left] <= 0.3)
    derivative = np.gradient(gaussian_filter1d(reference, sigma=2.0), 1 / HZ)
    derivative[~minimum_filter1d(good_belt, size=19)] = np.nan
    cal_grid = (time >= cal_start) & (time < cal_end) & np.isfinite(derivative)
    threshold = max(0.01, 0.2 * float(np.quantile(np.abs(derivative[cal_grid]), 0.9)))
    phase = phase_labels(derivative, threshold)

    pca_packet = calibrated_projection((ema - center) @ axis, bounds[0])
    dt_packet = calibrated_projection(dt @ axis, bounds[1])
    pca, detrend = pca_packet[i], dt_packet[i]
    short = replay.trailing_mean(accel, round(rate * 0.2))
    local_dt = (short - replay.trailing_mean(accel, round(rate * 20)))[replay.PACKET_SAMPLES - 1::replay.PACKET_SAMPLES]
    local_projected = local_dt @ axis
    calibration_indices = cal_index[ready]
    local_pairs = local_projected[calibration_indices]
    belt_pairs = force[window][ready]
    sign = -1 if (belt_pairs - belt_pairs.mean()) @ (local_pairs - local_pairs.mean()) < 0 else 1
    lo, hi = replay.trimmed_range(sign * local_pairs)
    pad = 0.2 * (hi - lo)
    if hi - lo <= 1e-6:
        raise ValueError("The 20-second projection has no usable calibration range")
    local_wave = calibrated_projection(local_projected, (sign, (lo + hi) / 2, lo - pad, hi + pad))
    local_design = np.column_stack((pca_packet, dt_packet, local_wave))
    local_model = make_pipeline(StandardScaler(), Ridge(alpha=30.0))
    local_model.fit(local_design[calibration_indices], 0.5 + (belt_pairs - cal["center_n"]) / span)
    refinements = {"cal_dt20": local_wave[i], "cal_ridge_15s": local_model.predict(local_design[i])}
    norm = np.maximum(np.linalg.norm(ema, axis=1), 1e-9)
    tilt = ema / norm[:, None]
    raw = accel.reshape(-1, replay.PACKET_SAMPLES, 3)
    motion_energy = np.sqrt(np.mean(np.sum((raw - raw.mean(axis=1, keepdims=True)) ** 2, axis=2), axis=1))
    jerk = np.linalg.norm(ema - step_back(ema, 1), axis=1)
    projected = np.column_stack((pca, detrend, calibrated_projection(local_dt @ axis, bounds[1])[i]))
    history = np.column_stack(tuple(step_back(projected, k) for k in (3, 7, 15)) +
                              tuple(projected - step_back(projected, k) for k in (3, 10)))
    features = {
        "projected": projected,
        "axes": ema[i] / 1000,
        "detrend": np.column_stack((local_dt[i], dt[i])) / 1000,
        "orientation": tilt[i],
        "motion": np.column_stack((norm[i], motion_energy[i], jerk[i])) / 1000,
        "history": history,
    }
    available = (time - first >= 1.5) & minimum_filter1d(available, size=16, origin=7, mode="constant", cval=0)
    target_index = replay.previous_indices(target_time, time)
    cue_value = 0.5 + (target[target_index, 0] - cal["center_n"]) / span
    cue = np.column_stack([step_back(cue_value, k) for k in (0, 3, 7, 15)])
    return Recording(info["recording_id"], time - origin, trial, condition, reference, phase, threshold,
                     (trial > 0) & good_belt, available, features,
                     {"cal_pca": pca, "cal_dt": detrend}, cue, refinements)


def wave_metrics(actual, estimate):
    am, em = actual - actual.mean(), estimate - estimate.mean()
    variance = np.mean(am ** 2) + np.mean(em ** 2)
    covariance = np.mean(am * em)
    scale = np.std(actual) * np.std(estimate)
    concordance = variance + (actual.mean() - estimate.mean()) ** 2
    return {"rmse": float(np.sqrt(np.mean((actual - estimate) ** 2))),
            "bias": float(np.mean(estimate - actual)),
            "pearson_r": float(covariance / scale) if scale > 1e-14 else np.nan,
            "ccc": float(2 * covariance / concordance) if concordance > 1e-14 else np.nan}


def phase_metrics(actual, predictions):
    values = confusion_matrix(actual, np.where(predictions < 0, 3, predictions), labels=[0, 1, 2, 3])
    denominators = values.sum(axis=0)[:3] + values.sum(axis=1)[:3]
    f1 = np.divide(2 * np.diag(values)[:3], denominators, out=np.zeros(3), where=denominators > 0)
    direction = values[:2]
    direction_den = direction.sum(axis=0)[:2] + direction.sum(axis=1)
    direction_f1 = np.divide(2 * np.diag(values)[:2], direction_den, out=np.zeros(2), where=direction_den > 0)
    total_hold = int(values[2].sum())
    predicted_hold = int(values[:, 2].sum())
    return {"direction_f1": float(direction_f1.mean()), "macro_f1": float(f1.mean()),
            "plateau_f1": float(f1[2]), "plateau_recall": float(values[2, 2] / total_hold) if total_hold else np.nan,
            "plateau_precision": float(values[2, 2] / predicted_hold) if predicted_hold else np.nan}, values


def by_trial(rec, mask, actual, prediction, outcome):
    rows = []
    for trial in np.unique(rec.trial[mask]):
        trial_mask = mask & (rec.trial == trial)
        eligible = actual[trial_mask]
        estimate = prediction[trial_mask]
        if outcome == "waveform":
            present = np.isfinite(estimate)
            if present.sum() < 3:
                continue
            metrics = wave_metrics(eligible[present], estimate[present])
            metrics["coverage"] = float(present.mean())
        else:
            present = estimate >= 0
            metrics, matrix = phase_metrics(eligible, estimate)
            metrics["coverage"] = float(present.mean())
            metrics["plateau_support"] = int(matrix[2].sum())
        rows.append({"trial": int(trial), "condition": rec.condition[trial_mask][0], "samples": len(eligible), **metrics})
    return rows


def main_score(rows, outcome):
    key = "rmse" if outcome == "waveform" else "direction_f1"
    return np.mean([row[key] for row in rows]) * (-1 if outcome == "waveform" else 1)


def matrix(rec, name):
    if name == "cue":
        return rec.cue
    if name == "cue_plus_projected":
        return np.column_stack((rec.cue, rec.features["projected"]))
    return np.column_stack([rec.features[k] for k in FAMILY_SETS[name]])


def candidate_specs():
    return {**{name: (name, False) for name in FAMILY_SETS}, "nonlinear_all": ("all", True), "cue": ("cue", False)}


def fitted_prediction(train, test, keep, outcome, features, nonlinear, param):
    use_polar = features != "cue"
    features_train = matrix(train, features)
    features_test = features_train if train is test else matrix(test, features)
    fit_mask = keep & train.valid & (train.available if use_polar else True)
    available = test.available if use_polar else np.ones(len(test.time), dtype=bool)
    if outcome == "waveform":
        response = train.reference
        model = (HistGradientBoostingRegressor(max_iter=90, max_leaf_nodes=9, l2_regularization=1,
                                              early_stopping=False, random_state=37) if nonlinear
                 else make_pipeline(StandardScaler(), Ridge(alpha=param)))
        missing = np.nan
    else:
        response = train.phase
        fit_mask &= response >= 0
        model = (HistGradientBoostingClassifier(max_iter=90, max_leaf_nodes=9, l2_regularization=1,
                                               early_stopping=False, random_state=37) if nonlinear
                 else make_pipeline(StandardScaler(), LogisticRegression(C=param, max_iter=500)))
        missing = -1
    x_train, y_train = features_train[fit_mask], response[fit_mask]
    if outcome == "phase" and len(np.unique(y_train)) < 2:
        raise ValueError("Training fold has fewer than two reference phase classes")
    kwargs = {}
    if outcome == "phase":
        kwargs["sample_weight" if nonlinear else "logisticregression__sample_weight"] = compute_sample_weight("balanced", y_train)
    model.fit(x_train, y_train, **kwargs)
    prediction = np.full(len(test.time), missing)
    predict_mask = available & test.valid
    prediction[predict_mask] = model.predict(features_test[predict_mask])
    return prediction


def train_and_evaluate(train, test, outer_train, outer_test, outcome):
    actual = test.reference if outcome == "waveform" else test.phase
    train_actual = train.reference if outcome == "waveform" else train.phase
    eligible = outer_test & test.valid & ((actual >= 0) if outcome == "phase" else True)
    trials = np.unique(train.trial[outer_train])
    groups = np.array_split(trials, 3)
    inner = [(np.isin(train.trial, np.concatenate(groups[:i])), np.isin(train.trial, groups[i]) & train.valid)
             for i in (1, 2)]
    regularization = (1., 30.) if outcome == "waveform" else (0.05, 0.5)
    outputs, selection, best_params = {}, {}, {}
    for name, (feature_set, nonlinear) in candidate_specs().items():
        scores = {}
        for parameter in ((None,) if nonlinear else regularization):
            fold_scores = []
            for tr, va in inner:
                pred = fitted_prediction(train, train, tr, outcome, feature_set, nonlinear, parameter)
                if outcome == "phase":
                    va = va & (train_actual >= 0)
                fold_scores.append(main_score(by_trial(train, va, train_actual, pred, outcome), outcome))
            scores[parameter] = float(np.mean(fold_scores))
        parameter = max(scores, key=scores.get)
        best_params[name] = parameter
        if name in PRIMARY_SETS or name == "nonlinear_all":
            selection[name] = scores[parameter]
        outputs[name] = fitted_prediction(train, test, outer_train, outcome, feature_set, nonlinear, parameter)
    fixed = test.fixed
    if outcome == "phase":
        fixed = {name: phase_rule(pred, test.phase_threshold) for name, pred in fixed.items()}
    for name, prediction in fixed.items():
        outputs[name] = np.where(test.available, prediction, np.nan if outcome == "waveform" else -1)
    if outcome == "waveform":
        outputs["constant"] = np.full(len(test.trial), train.reference[outer_train & train.valid].mean())
    else:
        common = Counter(train.phase[outer_train & train.valid & (train.phase >= 0)]).most_common(1)[0][0]
        outputs["constant"] = np.full(len(test.trial), common)
    winner = max(selection, key=selection.get)
    outputs["inner_selected"] = outputs[winner]
    metrics, confusion = [], []
    for method, prediction in outputs.items():
        metrics.extend({"method": method, **row} for row in by_trial(test, eligible, actual, prediction, outcome))
        if outcome == "phase":
            _, counts = phase_metrics(actual[eligible], prediction[eligible])
            confusion.extend({"method": method, "reference": real, "predicted": guess, "count": int(counts[i, j])}
                             for i, real in enumerate(CLASSES) for j, guess in enumerate((*CLASSES, "unknown")))
    return metrics, confusion, {"family": winner, "inner_score": selection[winner], "parameters": best_params}


def frame_scores(path):
    grouped = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = row["recording_id"], row["trial_number"], row["condition"], row["feedback_gain"]
            grouped[key].append([float(row[key]) for key in replay.COLUMNS[-3:]])
    result = []
    for (recording, trial, condition, gain), measurements in grouped.items():
        array = np.array(measurements)
        for index, method in enumerate(("cal_pca", "cal_dt"), start=1):
            eligible = np.isfinite(array[:, 0])
            ok = eligible & np.isfinite(array[:, index])
            result.append({"recording": recording, "trial": int(trial), "condition": condition, "gain": float(gain),
                           "method": method, "samples": int(ok.sum()), "coverage": float(ok.sum() / eligible.sum()),
                           **wave_metrics(array[ok, 0], array[ok, index])})
    return result


def transfer_refinement(train, test):
    """Post-result sensitivity checks on the same held-out recording directions."""
    rows = []
    for outcome in ("waveform", "phase"):
        actual = test.reference if outcome == "waveform" else test.phase
        eligible = test.valid if outcome == "waveform" else test.valid & (actual >= 0)
        param = 30. if outcome == "waveform" else 0.05
        outputs = {name: fitted_prediction(train, test, train.trial > 0, outcome, name, False, param)
                   for name in ("cue", "cue_plus_projected")}
        for name, values in test.refinements.items():
            outputs[name] = (np.where(test.available, values, np.nan) if outcome == "waveform"
                             else np.where(test.available, phase_rule(values, test.phase_threshold), -1))
        for name, predictions in outputs.items():
            rows.extend({"recording": test.id, "outcome": outcome, "method": name, **row}
                        for row in by_trial(test, eligible, actual, predictions, outcome))
    return rows


def cue_rates(recordings):
    rows = []
    for rec in recordings:
        for block in np.unique(rec.trial[rec.valid]):
            mask = rec.valid & (rec.trial == block)
            peaks, _ = find_peaks(rec.cue[mask, 0], distance=HZ * 2, prominence=0.025)
            intervals = np.diff(rec.time[mask][peaks])
            if len(intervals):
                rows.append({"recording": rec.id, "trial": int(block),
                             "cue_breaths_per_min": float(60 / np.median(intervals)),
                             "minimum_interval_s": float(intervals.min()), "maximum_interval_s": float(intervals.max())})
    return rows


def write_table(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def average(rows, keys, metrics):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(row)
    result = []
    for group, data in grouped.items():
        reduced = {}
        for metric in metrics:
            values = [row[metric] for row in data if metric in row and np.isfinite(row[metric])]
            if values:
                reduced[metric] = float(np.mean(values))
        result.append({**dict(zip(keys, group)), "groups": len(data), **reduced})
    return result


def figure(out, summary, trace):
    methods = ("cal_pca", "cal_dt", "cue", "projected", "projected_history", "all", "nonlinear_all", "inner_selected")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), layout="constrained")
    for column, (outcome, measure, title) in enumerate((
        ("waveform", "rmse", "Waveform error (normalized display spans)"),
        ("phase", "direction_f1", "Expansion/contraction macro-F1"),
    )):
        axis = axes[0, column]
        for index, (rec, marker, color) in enumerate((("pilot-01", "o", "#006b9a"), ("pilot-02", "^", "#a84713"))):
            rows = {row["method"]: row for row in summary if row["mode"] == "transfer" and row["outcome"] == outcome and row["recording"] == rec}
            axis.scatter([rows[name][measure] for name in methods], np.arange(len(methods)) + (index - .5) * .20,
                         marker=marker, c=color, label=rec)
        axis.set_yticks(range(len(methods)), [x.replace("_", " ") for x in methods])
        axis.invert_yaxis()
        axis.set_xlabel(title)
        axis.grid(axis="x", alpha=.2)
        if column == 0:
            axis.legend(frameon=False)
        else:
            axis.set_xlim(0, 1)
    limits = np.concatenate([series for measures in trace.values() for series in measures[1:]])
    lo, hi = np.nanmin(limits), np.nanmax(limits)
    padding = (hi - lo) * .05
    for col, (rec, series) in enumerate(trace.items()):
        axis = axes[1, col]
        t, ref, pred, base = series
        axis.plot(t, ref, color="#242424", label="Vernier", linewidth=1.7)
        axis.plot(t, pred, color="#006b9a", label="Projection ridge", linewidth=1.3)
        axis.plot(t, base, color="#a84713", label="Calibration ChestDT", linestyle="--", linewidth=1)
        axis.set(title=f"{rec}, first tracking trial", xlabel="Time in trial (s)", ylabel="Normalized force / estimate")
        axis.set_ylim(lo - padding, hi + padding)
        axis.grid(alpha=.2)
        if col == 0:
            axis.legend(frameon=False, fontsize=8)
    fig.suptitle("Respyra pilot replay | held-out recording estimates", fontsize=14)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def run(input_dir, replay_dir, output):
    manifest = json.loads((replay_dir / "reconstruction.json").read_text(encoding="utf-8"))
    frame_path = replay_dir / "pilot-feedback-reconstructed.csv"
    if hashlib.sha256(frame_path.read_bytes()).hexdigest() != manifest["csv_sha256"]:
        raise ValueError("The replay CSV does not match its checked provenance manifest")
    directories = sorted(path.parent for path in input_dir.glob("*/metadata.json"))
    a, b = (load_recording(d, item) for d, item in zip(directories, manifest["recordings"], strict=True))
    trial_scores, phase_counts, selections, trace, support = [], [], [], {}, []
    for rec in (a, b):
        for condition in np.unique(rec.condition[rec.valid]):
            keep = rec.valid & (rec.condition == condition)
            support.append({"recording": rec.id, "condition": condition, "frames": int(keep.sum()),
                            "polar_available": int((keep & rec.available).sum()),
                            "derivative_threshold": rec.phase_threshold,
                            **{label: int((keep & (rec.phase == i)).sum()) for i, label in enumerate(CLASSES)},
                            "indeterminate": int((keep & (rec.phase < 0)).sum())})
    for mode, train, test in (("transfer", a, b), ("transfer", b, a), ("forward", a, a), ("forward", b, b)):
        splits = ((0, train.trial > 0, test.trial > 0),) if mode == "transfer" else tuple(
            (stop, (train.trial > 0) & (train.trial <= stop), (test.trial > stop) & (test.trial <= stop + 8))
            for stop in (12, 20, 28)
        )
        for fold, tr, te in splits:
            for outcome in ("waveform", "phase"):
                scores, cm, selection = train_and_evaluate(train, test, tr, te, outcome)
                scope = {"mode": mode, "fold": fold, "recording": test.id, "outcome": outcome}
                trial_scores.extend({**scope, **row} for row in scores)
                phase_counts.extend({**scope, **row} for row in cm)
                selections.append({**scope, **selection})
                if mode == "transfer" and outcome == "waveform":
                    prediction = fitted_prediction(train, test, tr, outcome, "projected", False,
                                                   selection["parameters"]["projected"])
                    first = (test.trial == 1) & test.valid
                    x = test.time[first]
                    trace[test.id] = (x - x[0], test.reference[first], prediction[first], test.fixed["cal_dt"][first])
            print(f"{mode} {train.id} → {test.id}, training cutoff {fold or 'other recording'}", flush=True)
    metrics = ("rmse", "bias", "pearson_r", "ccc", "coverage", "direction_f1", "macro_f1", "plateau_f1", "plateau_precision", "plateau_recall")
    summary = average(trial_scores, ("mode", "outcome", "method", "recording"), metrics)
    combined = average(summary, ("mode", "outcome", "method"), metrics)
    frames = frame_scores(frame_path)
    refinement = transfer_refinement(a, b) + transfer_refinement(b, a)
    output.mkdir(parents=True, exist_ok=True)
    write_table(output / "trial-scores.csv", trial_scores)
    write_table(output / "recording-scores.csv", summary)
    write_table(output / "model-scores.csv", combined)
    write_table(output / "frame-waveform.csv", frames)
    write_table(output / "phase-confusion.csv", phase_counts)
    write_table(output / "phase-label-support.csv", support)
    write_table(output / "frame-gain-summary.csv", average(frames, ("recording", "method", "gain"), metrics))
    write_table(output / "refinement-scores.csv", average(refinement, ("recording", "outcome", "method"), metrics))
    write_table(output / "target-rates.csv", cue_rates((a, b)))
    figure(output / "method-comparison.png", summary, dict(sorted(trace.items())))
    metadata = {"scope": "exploratory pilot replay", "replay_csv_sha256": manifest["csv_sha256"],
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "replay_code_sha256": hashlib.sha256(Path(replay.__file__).read_bytes()).hexdigest(),
                "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
                "families": FAMILY_SETS, "selections": selections,
                "exploratory_refinement": "Local DT20/15-second ridge and cue+Polar sensitivity added after the first pilot run"}
    (output / "analysis-run.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    root = replay.ROOT / "data"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=root / "xdf-csv")
    parser.add_argument("--replay-dir", type=Path, default=root / "reconstructed-feedback")
    parser.add_argument("--output-dir", type=Path, default=root / "pilot-validation")
    args = parser.parse_args()
    with threadpool_limits(1):
        run(args.input_dir, args.replay_dir, args.output_dir)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
