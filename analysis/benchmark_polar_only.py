# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.6", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Replay Polar-only breathing trackers. Keep raw observations and scores local."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
from statistics import median, mean

import numpy as np
import scipy
from scipy.signal import lfilter
import sklearn
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from benchmark_feedback_agreement import CONDITIONS
from benchmark_polar_processing import build_filters
from polar_signal_processing import (
    HZ, band, binary_metrics, demodulate, ema, recursive_tangent_projection,
    rolling_projection, taps, trailing_mean,
)
from reconstruct_pilot_feedback import PACKET_SAMPLES, ROOT, parse_markers, previous_indices, read_recording
from validate_pilot_breathing import load_recording, wave_metrics, write_table

MAX_AGE = 0.75
SETUP_SECONDS = (5, 10, 15, 30)
ANCHORS = {"X+": np.eye(3)[0], "Y+": np.eye(3)[1], "Z+": np.eye(3)[2],
           "X-": -np.eye(3)[0], "Y-": -np.eye(3)[1], "Z-": -np.eye(3)[2]}
FIXED_SPAN = .04  # g or approximately radians for normalized tilt
MIN_SPAN = .005
DIRECTION_SAMPLES = 5
ENDPOINT_WEIGHTS = np.array([1., 2., 4.]) @ np.linalg.pinv(
    np.polynomial.polynomial.polyvander(-np.arange(9), 2)
)
MEASURES = ("pearson_r", "unsigned_r", "balanced_accuracy", "rmse", "ccc", "coverage", "clip_fraction",
            "lag_s", "abs_lag_s", "lag_at_limit", "shape_r_first_10s", "coverage_first_10s")
PAIRED = {
    ("calibration FIR", "0.5s taps, alpha=100"): "Short FIR, 0.5 s, alpha=100",
    ("refined calibration FIR", "projections, 0s taps, alpha=30"): "Projection ridge, alpha=30",
    ("tilt", "tilt minus circular trailing 6s ols"): "Signed tilt minus trailing 6 s",
}


def packet_grid(packet, xyz, time, max_age=MAX_AGE):
    index = previous_indices(packet, time)
    fresh = (index >= 0) & (time - packet[np.maximum(index, 0)] <= max_age)
    updates = fresh & (index != np.r_[-1, index[:-1]])
    return np.where(fresh[:, None], xyz[index], 0.), fresh, updates


def align_packets(times, raw, rate):
    packet_times = times.reshape(-1, PACKET_SAMPLES)
    if not np.allclose(np.diff(packet_times, axis=1), 1 / rate, rtol=0, atol=1e-6):
        raise ValueError("Invalid Polar packet timestamp grouping")
    end = packet_times[:, -1]
    if np.any(np.diff(end) <= 0) or not np.isfinite(raw).all():
        raise ValueError("Expected finite Polar samples and strictly increasing packet ends")
    # Use only the most recent 120 ms inside the packet. Raw H10 units are mg.
    values = raw.reshape(-1, PACKET_SAMPLES, 3)[:, -round(.12 * rate):].mean(axis=1) / 1000
    return end, values


def spans(mask):
    boundaries = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return (slice(a, b) for a, b in zip(boundaries[::2], boundaries[1::2], strict=True))


def unit(values):
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-12)


def signals(xyz):
    smooth = ema(xyz, .2)
    orient = unit(smooth)
    linear = smooth - trailing_mean(smooth, 12 * HZ)
    tilt = orient - trailing_mean(orient, 12 * HZ)
    return orient, linear, tilt


def project(xyz, setup):
    orient, linear, tilt = signals(xyz)
    vector_sources = {
        "ACC minus trailing 12 s": linear,
        "Tilt minus trailing 12 s": tilt,
        "Tilt minus trailing 6 s": orient - trailing_mean(orient, 6 * HZ),
        "Tilt minus trailing 20 s": orient - trailing_mean(orient, 20 * HZ),
        "Tilt EMA HP 3 s": orient - ema(orient, 3),
        "Tilt bandpass .04-.45 Hz": band(orient, .04, .45),
    }
    projected = {
        (label, axis): values @ anchor for label, values in vector_sources.items()
        for axis, anchor in ANCHORS.items()
    }
    # For magnitude, try either direction because magnitude has no anatomical sign.
    magnitude = np.linalg.norm(ema(xyz, .2), axis=1)
    magnitude -= trailing_mean(magnitude, 12 * HZ)
    projected.update({("Magnitude minus trailing 12 s", axis): sign * magnitude
                      for axis, sign in (("+", 1), ("-", -1))})
    filtered = band(orient, .04, .45)
    # Update orientation once a second to avoid following individual packet jumps.
    for axis, anchor in ANCHORS.items():
        projected["Rolling tilt PCA, 16 s", axis] = rolling_projection(filtered, anchor, 16 * HZ)
        projected["Recursive tangent PCA, 4/8 s", axis] = recursive_tangent_projection(orient, anchor, 4, 8)
        wave = projected["Tilt minus trailing 12 s", axis]
        projected["Tilt plus .35 s slope", axis] = wave + .35 * (wave - taps(wave, (3,))[:, 0]) * HZ / 3
        # A degree-2 endpoint polynomial uses the past 0.8 s to predict 0.2 s ahead.
        projected["Tilt endpoint polynomial", axis] = wave[0] + lfilter(ENDPOINT_WEIGHTS, [1.], wave - wave[0])
        projected["Tilt carrier bank, 1 s", axis] = demodulate(wave, (.07, .09, .12, .16, .22, .28, .35), 1)
    if setup is not None:
        _, setup_linear, setup_tilt = signals(setup)
        for label, values, example in (("Setup ACC axis", linear, setup_linear),
                                       ("Setup tilt axis", tilt, setup_tilt)):
            _, _, basis = np.linalg.svd(example - example.mean(axis=0), full_matrices=False)
            for axis, anchor in ANCHORS.items():
                sign = -1 if basis[0] @ anchor < 0 else 1
                projected[label, axis] = sign * (values @ basis[0])
    return projected


def waveform_bank(xyz, fresh, setup=None, keys=None):
    """Runtime inputs are current/past ACC plus optional completed setup ACC."""
    outputs = {}
    ranges = {}
    if setup is not None:
        for key, wave in project(setup, setup).items():
            low, high = np.quantile(wave, (.05, .95))
            ranges[key] = max((high - low) * 1.4, MIN_SPAN)
    for segment in spans(fresh):
        for key, wave in project(xyz[segment], setup).items():
            gain_modes = ("fixed", "RMS 15 s") if setup is None else ("fixed", "RMS 15 s", "setup range")
            for mode in gain_modes:
                name = (*key, mode)
                if keys is not None and name not in keys:
                    continue
                if mode == "fixed":
                    level = wave / FIXED_SPAN
                elif mode == "RMS 15 s":
                    scale = np.maximum(4 * np.sqrt(ema(wave ** 2, 15)), MIN_SPAN)
                    level = wave / scale
                else:
                    level = wave / ranges[key]
                if name not in outputs:
                    outputs[name] = np.full(len(xyz), np.nan)
                outputs[name][segment] = level + .5
    return outputs


def fir_features(xyz, fresh, lags):
    features = np.full((len(xyz), 3 * len(lags)), np.nan)
    for segment in spans(fresh):
        _, _, tilt = signals(xyz[segment])
        features[segment] = taps(tilt, lags)
    return features


def fit_transfer(train, response, mask, penalty):
    keep = mask & np.isfinite(train).all(axis=1)
    # The per-axis physical scale stays fixed. Ridge strength is relative to sample count.
    model = Ridge(alpha=penalty * keep.sum())
    return model.fit(train[keep] / FIXED_SPAN, response[keep])


def predict_transfer(model, features):
    valid = np.isfinite(features).all(axis=1)
    output = np.full(len(features), np.nan)
    if valid.any():
        output[valid] = model.predict(features[valid] / FIXED_SPAN)
    return output


def cued_waveforms(xyz, fresh, cue, setup):
    """Fit on an instructed interval, then freeze. The cue is never used again."""
    outputs = {}
    keep = setup & fresh & np.isfinite(cue)
    if keep.sum() < 5 * HZ:
        raise ValueError("The paced setup needs at least five seconds of simultaneous cue and ACC")
    target = cue[keep] - cue[keep].mean()
    if np.ptp(target) < 1e-8:
        raise ValueError("The paced setup cue must change within the chosen window")
    for label, delays in (("Tilt projection", (0,)), ("Tilt projection with 0.6 s history", (0, 3, 6))):
        matrix = fir_features(xyz, fresh, delays)
        design = matrix[keep] - matrix[keep].mean(axis=0)
        covariance = design.T @ target
        if len(delays) == 1:
            for name, anchor in (("X sign", ANCHORS["X-"]), ("Tangent PCA sign", None)):
                if anchor is None:
                    _, _, basis = np.linalg.svd(design, full_matrices=False)
                    anchor = basis[0]
                signed = anchor * (-1 if anchor @ covariance < 0 else 1)
                signal = matrix @ signed
                span = max(1.4 * np.ptp(np.quantile(signal[keep], (.05, .95))), MIN_SPAN)
                outputs[name, "paced", "fixed"] = .5 + signal / FIXED_SPAN
                outputs[name, "paced", "setup range"] = .5 + signal / span
        for penalty in (.01, .1):
            covariance_matrix = design.T @ design
            weight = np.linalg.solve(
                covariance_matrix + max(np.trace(covariance_matrix) * penalty, 1e-10) * np.eye(len(covariance)),
                covariance,
            )
            signal = matrix @ unit(weight)
            span = max(1.4 * np.ptp(np.quantile(signal[keep], (.05, .95))), MIN_SPAN)
            for headroom in (1, 1.5, 2):
                gain = "setup range" if headroom == 1 else f"setup range x{headroom:g} span"
                outputs[label, f"ridge {penalty:g}", gain] = .5 + signal / (span * headroom)
    ready = fresh & (np.arange(len(fresh)) > np.flatnonzero(setup)[-1])
    return {key: np.where(ready, wave, np.nan) for key, wave in outputs.items()}


def correlation(x, y):
    x, y = x - x.mean(), y - y.mean()
    scale = np.linalg.norm(x) * np.linalg.norm(y)
    return float((x @ y) / scale) if scale > 1e-12 else 0.


def lag_diagnostic(reference, signal, keep):
    run = max(spans(keep), key=lambda s: s.stop - s.start, default=slice(0, 0))
    limit = 2 * HZ
    if run.stop - run.start < 15 * HZ or np.ptp(signal[run]) < 1e-9:
        return np.nan
    offsets = sorted(range(-limit, limit + 1), key=abs)
    center = reference[run.start + limit:run.stop - limit]
    # Positive lag describes an estimate arriving after a comparable belt change.
    windows = np.lib.stride_tricks.sliding_window_view(signal[run], len(center))
    comparison = windows[np.asarray(offsets) + limit]
    comparison -= comparison.mean(axis=1, keepdims=True)
    centered = center - center.mean()
    scale = np.linalg.norm(comparison, axis=1) * np.linalg.norm(centered)
    matching = np.divide(comparison @ centered, scale, out=np.zeros(len(offsets)), where=scale > 1e-12)
    return offsets[np.argmax(matching)] / HZ


def score(reference, phase, waveform, good):
    available = good & np.isfinite(waveform)
    if available.sum() >= 10 * HZ:
        measures = wave_metrics(reference[available], waveform[available])
        r = measures["pearson_r"] if np.isfinite(measures["pearson_r"]) else 0.
        rmse, ccc = measures["rmse"], measures["ccc"]
        clipped = float(np.mean((waveform[available] < 0) | (waveform[available] > 1)))
    else:
        r, rmse, ccc, clipped = 0., np.nan, np.nan, np.nan
    directional = good & np.isin(phase, (0, 1))
    difference = waveform - taps(waveform, (DIRECTION_SAMPLES,))[:, 0]
    predicted = np.where(difference > 1e-7, 0, np.where(difference < -1e-7, 1, -1))
    ba = binary_metrics(phase[directional], predicted[directional])["balanced_accuracy"] if directional.any() else 0.
    lag = lag_diagnostic(reference, waveform, available)
    first = available[:10 * HZ]
    first_r = correlation(reference[:10 * HZ][first], waveform[:10 * HZ][first]) if first.sum() >= 5 * HZ else 0.
    return (
        r, abs(r), ba, rmse, ccc, float(available.sum() / good.sum()), clipped,
        lag, abs(lag), float(abs(lag) == 2) if np.isfinite(lag) else np.nan,
        first_r, float(first.sum() / max(good[:10 * HZ].sum(), 1)),
    )


def evaluate(rec, wave, trial_ids=None):
    for trial in np.unique(rec.trial[rec.trial > 0]) if trial_ids is None else trial_ids:
        indices = rec.trial == trial
        good = rec.valid[indices]
        if good.sum() < 20 * HZ:
            continue
        condition = rec.condition[indices][0]
        yield int(trial), condition, score(rec.reference[indices], rec.phase[indices], wave[indices], good)


def summarize(rows, all_conditions=True):
    groups = defaultdict(list)
    for _, condition, metrics in rows:
        groups[condition].append(metrics)
    if not groups or (all_conditions and set(groups) != set(CONDITIONS)):
        raise ValueError("Expected scoreable trials in all requested conditions")
    result = {}
    for i, key in enumerate(MEASURES):
        reduce = mean if key == "lag_at_limit" else median
        medians = [reduce(vals) for group in groups.values()
                   if (vals := [metrics[i] for metrics in group if np.isfinite(metrics[i])])]
        result[key] = mean(medians) if medians else None
    result.update(trials=sum(map(len, groups.values())), conditions=len(groups))
    return result


def selection_score(summary):
    return .5 * summary["pearson_r"] + summary["balanced_accuracy"] - .5


def ranking(summary):
    # A positive constant gain preserves shape and sign. Prefer absolute fit on ties.
    rmse = summary["rmse"] if summary["rmse"] is not None else np.inf
    return round(selection_score(summary), 9), -rmse


def setup_window(packet, xyz, start, end, seconds):
    # The marked interval includes operator time. Centering is based solely on markers
    # and is a retrospective proxy for a timed, dedicated setup of this duration.
    if end - start < seconds:
        raise ValueError("The marked setup is shorter than the proposed window")
    left = (start + end - seconds) / 2
    time = left + np.arange(round(seconds * HZ)) / HZ
    grid, fresh, updates = packet_grid(packet, xyz, time)
    if not fresh.all() or updates.sum() < 2 * seconds:
        raise ValueError(f"Too few fresh Polar packets in the {seconds}s setup")
    return grid


def read_pilots(data):
    manifest = json.loads((data / "reconstructed-feedback/reconstruction.json").read_bytes())
    folders = sorted(path.parent for path in (data / "xdf-csv").glob("*/metadata.json"))
    pilots = []
    for path, meta in zip(folders, manifest["recordings"], strict=True):
        streams = read_recording(path)
        rec = load_recording(path, meta, streams=streams, polar_clock=True)
        origin, start, stop, _, _, trials = parse_markers(*streams["markers"][:2])
        packet, xyz = align_packets(*streams["Accelerometer"])
        first = packet >= trials[0][-2]
        grid, fresh, _ = packet_grid(packet[first], xyz[first], rec.time + origin)
        setup = {n: setup_window(packet, xyz, start, stop, n) for n in SETUP_SECONDS}
        paired = build_filters(rec, meta["calibration"])
        pairs = {}
        for key, label in PAIRED.items():
            value = np.full(len(grid), np.nan)
            value[paired.first:] = paired.waves[key]
            pairs[(label, "paired", "paired")] = np.where(fresh, value, np.nan)
        target_t, target, _ = streams["stim"]
        i = previous_indices(target_t, rec.time + origin)
        cue = np.where((i >= 0) & (rec.time + origin - target_t[i] <= .15), target[i, 0], np.nan)
        pilots.append((rec, grid, fresh, setup, pairs, packet, xyz, origin, trials, cue))
    if len(pilots) != 2 or sum(len(pilot[8]) for pilot in pilots) != 72:
        raise ValueError("Expected 72 tracking trials in the two pilot recordings")
    return pilots


def cold_start(pilot, key, setup):
    rec, _, _, _, _, packet, xyz, origin, trials, _ = pilot
    wave = np.full(len(rec.time), np.nan)
    starts = {num: start for num, _, _, start, _ in trials}
    for num in np.unique(rec.trial[rec.trial > 0]):
        mask = rec.trial == num
        start = np.searchsorted(packet, starts[num])
        end = np.searchsorted(packet, rec.time[mask][-1] + origin, side="right")
        if end > start:
            grid, fresh, _ = packet_grid(packet[start:end], xyz[start:end], rec.time[mask] + origin)
            values = waveform_bank(grid, fresh, setup, keys={key})
            if key in values:
                wave[mask] = values[key]
    return summarize(list(evaluate(rec, wave)))


def rate_screen(key, setup_seconds, paced=False):
    """Engineering-only check of rate steps, polarity inversion, and quiet holds."""
    rng = np.random.default_rng(42)
    packet = np.arange(.36, 124, .36)
    time = np.arange(1240) / HZ
    rows = []
    for bpm in (6, 10, 14):
        for polarity in (1, -1):
            def cycle(t):
                dynamic = np.clip(t - 20, 0, 76)
                return 2 * np.pi * (.17 * np.minimum(t, 20) + bpm / 60 * dynamic)

            wiggle = np.sin(cycle(packet))
            gravity = unit(np.array([.22, -.82, .53]))
            flex = np.array([-.62, -.08, .73])
            flex -= gravity * (gravity @ flex)
            xyz = gravity + polarity * wiggle[:, None] * flex * .025
            xyz += rng.normal(0, .0012, xyz.shape)
            have = (packet < 67) | (packet >= 68.5)
            grid, fresh, _ = packet_grid(packet[have], xyz[have], time)
            angle = cycle(time)
            reference = .5 + .21 * np.sin(angle)
            if paced:
                wave = cued_waveforms(grid, fresh, reference, time < setup_seconds)[key]
            else:
                setup = grid[10:10 + setup_seconds * HZ] if setup_seconds else None
                wave = waveform_bank(grid, fresh, setup, keys={key})[key]
            bounds = (time >= 36) & (time < 96)
            phase = np.where(np.cos(angle) > .15, 0, np.where(np.cos(angle) < -.15, 1, -1))
            metrics = score(reference[bounds], phase[bounds], wave[bounds], np.ones(bounds.sum(), dtype=bool))
            hold = wave[time >= 115]
            rows.append({"bpm": bpm, "flex_polarity": polarity, **dict(zip(MEASURES, metrics, strict=True)),
                         "hold_excursion_p95": float(np.nanquantile(np.abs(hold - .5), .95))})
    return rows


def generate(pilots, output):
    results, score_tables, parameters = {}, {}, {}
    wave_banks = []
    for rec, grid, fresh, setups, paired, _, _, origin, trials, cue in pilots:
        banks = {"No setup": waveform_bank(grid, fresh), "Paired Vernier": paired}
        for seconds, setup in setups.items():
            ranges = {"Tilt minus trailing 12 s", "ACC minus trailing 12 s", "Recursive tangent PCA, 4/8 s"}
            banks[f"Polar {seconds} s"] = {
                key: wave for key, wave in waveform_bank(grid, fresh, setup).items()
                if key[0].startswith("Setup ") or (key[2] == "setup range" and key[0] in ranges)
            }
        for seconds in (10, 20, 30):
            first = (rec.trial == trials[0][0]) & (rec.time + origin < trials[0][-2] + seconds)
            banks[f"Paced Polar {seconds} s"] = cued_waveforms(grid, fresh, cue, first)
        wave_banks.append(banks)
    for i, (rec, *_) in enumerate(pilots, 1):
        held_trials = np.unique(rec.trial[rec.trial > 1])
        for group, methods in wave_banks[i - 1].items():
            score_tables[f"Pilot {i}", group] = {
                key: summarize(list(evaluate(rec, wave, held_trials))) for key, wave in methods.items()
            }

    # Reserved chronological donor blocks choose and refit the transfer model.
    # Opposite-recording evaluation is run with that donor's fitted state only.
    for test_index, (test, grid, fresh, *_rest) in enumerate(pilots):
        train, train_grid, train_fresh, *_ = pilots[1 - test_index]
        training = train.valid & (train.trial <= 24)
        validation = np.unique(train.trial[train.trial > 24])
        trials = []
        parameters_for_fold = {}
        for lags in ((0,), (0, 2, 5), (0, 2, 5, 10, 20)):
            train_fir = fir_features(train_grid, train_fresh, lags)
            for penalty in (.001, .01, .1):
                model = fit_transfer(train_fir, train.reference, training, penalty)
                estimate = predict_transfer(model, train_fir)
                val = summarize(list(evaluate(train, estimate, validation)), all_conditions=False)
                trials.append((selection_score(val), lags, penalty, val))
        _, lags, penalty, val = max(trials, key=lambda trial: trial[0])
        model = fit_transfer(fir_features(train_grid, train_fresh, lags), train.reference, train.valid, penalty)
        estimate = predict_transfer(model, fir_features(grid, fresh, lags))
        parameters_for_fold["FIR"] = {"lags_samples": lags, "penalty": penalty, "donor_validation": val,
                                     "intercept": float(model.intercept_), "coef_per_g": (model.coef_ / FIXED_SPAN).tolist()}

        held_out = f"Pilot {test_index + 1}"
        held_trials = np.unique(test.trial[test.trial > 1])
        results[held_out] = {"Donor FIR": {"selected": ["Transfer FIR", "XYZ tilt", "trained gain"],
                                         "scores": summarize(list(evaluate(test, estimate, held_trials)))}}
        for group in wave_banks[test_index]:
            donor = score_tables[f"Pilot {2 - test_index}", group]
            chosen = max(donor, key=lambda key: ranking(donor[key]))
            results[held_out][group] = {"selected": chosen, "donor": donor[chosen],
                                        "scores": score_tables[held_out, group][chosen]}
        parameters[held_out] = parameters_for_fold

    combined = []
    for group in wave_banks[0]:
        left, right = (score_tables[f"Pilot {i}", group] for i in (1, 2))
        for key in left.keys() & right.keys():
            summary = {metric: mean(values) if all(value is not None for value in values) else None
                       for metric in MEASURES if (values := (left[key][metric], right[key][metric]))}
            combined.append({"regime": group, "method": key[0], "anchor": key[1],
                             "gain": key[2], "min_pilot_r": min(left[key]["pearson_r"], right[key]["pearson_r"]),
                             **summary, "score": selection_score(summary)})
    combined.sort(key=lambda row: (row["regime"], *(-value for value in ranking(row)),
                                   row["method"], row["anchor"], row["gain"]))
    write_table(output / "exploratory-leaderboard.csv", combined)
    finalists = [
        next(row for row in combined if row["regime"] == "No setup"),
        max((row for row in combined if row["regime"].startswith("Polar ")), key=ranking),
        max((row for row in combined if row["regime"].startswith("Paced Polar ")), key=ranking),
    ]
    diagnostics = {}
    for finalist in finalists:
        group = finalist["regime"]
        key = tuple(finalist[field] for field in ("method", "anchor", "gain"))
        seconds = int(group.split()[-2]) if group != "No setup" else 0
        diagnostics[group] = {
            "candidate": finalist,
            "per_pilot": {f"Pilot {i}": score_tables[f"Pilot {i}", group][key] for i in (1, 2)},
            "simulation": rate_screen(key, seconds, paced=group.startswith("Paced")),
        }
        if not group.startswith("Paced"):
            diagnostics[group].update(
                reset_each_trial={f"Pilot {i}": cold_start(pilot, key, pilot[3].get(seconds))
                                  for i, pilot in enumerate(pilots, 1)},
            )
        if group == "No setup":
            diagnostics[group]["first_trial"] = {
                f"Pilot {i}": dict(zip(MEASURES, next(evaluate(pilot[0], bank[group][key], [1]))[2], strict=True))
                for i, (pilot, bank) in enumerate(zip(pilots, wave_banks, strict=True), 1)
            }
    return results, combined, parameters, diagnostics


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def run(data, output):
    output.mkdir(parents=True, exist_ok=True)
    inputs = [data / "reconstructed-feedback/reconstruction.json"]
    for path in sorted((data / "xdf-csv").glob("*/metadata.json")):
        inputs.extend(candidate for candidate in sorted(path.parent.iterdir())
                      if candidate.suffix in (".csv", ".json"))
    manifest = {"status": "started", "start_utc": datetime.now(timezone.utc).isoformat(),
                "python": platform.python_version(), "script_sha256": digest(Path(__file__)),
                "packages": {"numpy": np.__version__, "scipy": scipy.__version__, "scikit-learn": sklearn.__version__},
                "inputs": {}}
    try:
        manifest["inputs"] = {str(path.relative_to(data)): digest(path) for path in inputs}
        results, leaderboard, parameters, diagnostics = generate(read_pilots(data), output)
        summary = {"held_out": results, "model_parameters": parameters, "diagnostics": diagnostics}
        (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        manifest["status"] = "passed"
        manifest["outputs"] = {name: digest(output / name) for name in ("summary.json", "exploratory-leaderboard.csv")}
        for group in results["Pilot 1"]:
            for name, result in results.items():
                entry = result[group]
                print(name, group, " / ".join(entry["selected"]), entry["scores"])
        print(f"{len(leaderboard)} configurations, outputs in {output}")
    except Exception as error:
        manifest.update(status="failed", error=str(error))
        raise
    finally:
        manifest["end_utc"] = datetime.now(timezone.utc).isoformat()
        (output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    with threadpool_limits(1):
        run(args.data, args.output or args.data / "polar-only-tracking")
