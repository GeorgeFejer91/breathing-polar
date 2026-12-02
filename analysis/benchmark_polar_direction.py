# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.6", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Benchmark causal breathing-direction rules on the Polar-only pilot replay."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import pairwise, product
import json
from pathlib import Path
import platform
from statistics import mean, median
import sys

import numpy as np
from scipy.signal import lfilter
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from benchmark_polar_only import (
    HZ, ROOT, cued_waveforms, digest, read_pilots, spans, waveform_bank,
)
from benchmark_polar_processing import build_filters
from polar_signal_processing import binary_metrics, ema, trailing_mean
from validate_pilot_breathing import write_table


NO_SETUP = "No setup, fixed mounting"
PACED = "Paced Polar only"
PAIRED_BASE = "Earlier paired 0.3 s FIR + 1.5 s slope"
FORWARD_BASE = "Earlier same-session paired logistic FIR"
OLD_PACED = "Previous paced landmark"
OLD_FIXED = "Previous zero-setup landmark"
BASE_RULE = ("difference", 5, 0, 0., 1, 0, 0)
OLD_PACED_KEY = ("Tilt projection with 0.6 s history", "ridge 0.01", "setup range x2 span")
MAX_EVENT_ERROR = 2 * HZ
LATER = range(2, 37)
FORWARD = range(13, 37)


@dataclass
class Ref:
    labels: np.ndarray
    valid: np.ndarray
    transitions: list


def runs(labels):
    cuts = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, len(labels)]
    return ((int(a), int(b), int(labels[a])) for a, b in zip(cuts[:-1], cuts[1:], strict=True) if b > a)


def events(labels, minimum, gap, midpoint):
    """Report a switch only after two qualifying runs of opposite directions."""
    sequence = [(a, b, label) for a, b, label in runs(labels) if label >= 0 and b - a >= minimum]
    return [
        ((first_end + start) / 2 if midpoint else start, second)
        for (_, first_end, first), (start, _, second) in zip(sequence[:-1], sequence[1:], strict=True)
        if first != second and start - first_end <= gap
    ]


def decode(evidence, threshold, dwell, lock, idle):
    """Emit the new direction when trailing evidence passes the rule, without backdating."""
    tags = np.where(evidence > threshold, 0, np.where(evidence < -threshold, 1, -1))
    available = np.isfinite(evidence)
    if idle:
        index = np.arange(len(tags))
        last_strong = np.maximum.accumulate(np.where(tags >= 0, index, -idle))
        available &= index - last_strong < idle
    output = np.full(len(tags), -1, dtype=np.int8)
    for segment in spans(available):
        changes, states = [], []
        previous, last_change = -1, -lock
        for start, end, tag in runs(tags[segment]):
            if tag < 0 or tag == previous:
                continue
            current = max(start + dwell - 1, last_change + lock)
            if current < end:
                changes.append(current)
                states.append(tag)
                previous, last_change = tag, current
        for (start, end), state in zip(pairwise([*changes, segment.stop - segment.start]), states, strict=True):
            output[segment.start + start:segment.start + end] = state
    return output


def trend(wave, kind, n, smoothing):
    result = np.full(len(wave), np.nan)
    for segment in spans(np.isfinite(wave)):
        values = wave[segment]
        if kind == "median difference":
            # Pad only with the initial sample. Every median ends at the current sample.
            trailing = np.lib.stride_tricks.sliding_window_view(
                np.pad(values, (smoothing - 1, 0), mode="edge"), smoothing
            )
            values = np.median(trailing, axis=1)
        elif smoothing:
            values = trailing_mean(values, smoothing)
        if kind in ("difference", "median difference"):
            # Use two real timestamps before emitting a direction.
            result[segment.start + n:segment.stop] = (values[n:] - values[:-n]) * HZ / n
        elif len(values) >= n:
            time = (np.arange(n) - (n - 1) / 2) / HZ
            result[segment.start + n - 1:segment.stop] = lfilter(time[::-1] / (time @ time), [1.], values)[n - 1:]
    return result


def noise_scale(evidence):
    scale = np.full(len(evidence), np.inf)
    for segment in spans(np.isfinite(evidence)):
        # Prefix-count mean handles a cold start without borrowing later samples.
        scale[segment] = np.maximum(np.sqrt(trailing_mean(evidence[segment] ** 2, 12 * HZ)), .005)
    return scale


def rules():
    yield BASE_RULE
    # Compare smoothing alone, a relative slope threshold, and a short dwell.
    for (kind, n), smooth in product(
        (("difference", 3), ("difference", 5), ("difference", 8), ("difference", 12),
         ("difference", 15), ("difference", 20), ("linear", 6), ("linear", 10),
         ("linear", 15), ("linear", 21)), (0, 3, 5),
    ):
        for threshold, dwell, lock, idle in (
            (0., 1, 0, 0), (0., 2, 0, 0), (0., 3, 0, 0),
            (.15, 2, 0, 0), (.3, 2, 0, 0), (.15, 3, 0, 0),
            (.15, 2, 8, 0), (.15, 2, 0, 15),
        ):
            recipe = kind, n, smooth, threshold, dwell, lock, idle
            if recipe != BASE_RULE:
                yield recipe
    for width, smooth in product((3, 5, 8, 12), (3, 5, 7)):
        for threshold, dwell in ((0., 1), (.15, 2), (.15, 3)):
            yield "median difference", width, smooth, threshold, dwell, 0, 0


def predictions(wave, recipes):
    trends = {}
    for recipe in recipes:
        kind, width, smooth, threshold, dwell, lock, idle = recipe
        key = kind, width, smooth
        if key not in trends:
            evidence = trend(wave, *key)
            trends[key] = evidence, noise_scale(evidence)
        evidence, scale = trends[key]
        deadband = threshold * scale if threshold else np.zeros(len(wave))
        yield recipe, decode(evidence, deadband, dwell, lock, idle)


def legacy_direction(wave, width):
    """Replicate the previous sample-spacing rule, including its initial padding."""
    lagged = wave[np.maximum(np.arange(len(wave)) - width, 0)]
    delta = wave - lagged
    return np.where(delta > 1e-7, 0, np.where(delta < -1e-7, 1, -1))


def match_events(reference, predicted, tolerance=MAX_EVENT_ERROR):
    candidates = sorted(
        (abs(found - expected), target, estimate, (found - expected) / HZ)
        for target, (expected, direction) in enumerate(reference)
        for estimate, (found, detected) in enumerate(predicted)
        if direction == detected and abs(found - expected) <= tolerance
    )
    used_reference, used_predictions, delays = set(), set(), []
    for _, target, estimate, delay in candidates:
        if target not in used_reference and estimate not in used_predictions:
            used_reference.add(target)
            used_predictions.add(estimate)
            delays.append(delay)
    return delays


def reference_events(labels, valid):
    return [(t + span.start, tag) for span in spans(valid)
            for t, tag in events(labels[span], minimum=5, gap=12, midpoint=True)]


def rate_transition_metrics(ref, predicted, tolerance=MAX_EVENT_ERROR):
    observed, brief = [], 0
    for segment in spans(ref.valid):
        segment_labels = predicted[segment]
        observed.extend((t + segment.start, tag) for t, tag in events(segment_labels, 1, 8, False))
        episodes = list(runs(segment_labels))
        brief += sum(0 < end - start <= 8 and tag >= 0 and before >= 0 and before == after != tag
                     for (_, _, before), (start, end, tag), (_, _, after)
                     in zip(episodes, episodes[1:], episodes[2:]))
    delays = match_events(ref.transitions, observed, tolerance)
    return {"reference": len(ref.transitions), "predicted": len(observed), "matched": len(delays),
            "brief": brief, "seconds": float(ref.valid.sum()) / HZ, "delays": delays}


def score(direction, trials, tolerance=MAX_EVENT_ERROR):
    groups = defaultdict(list)
    for trial, condition, segment, ref in trials:
        predicted = direction[segment]
        directional = ref.valid & np.isin(ref.labels, (0, 1))
        actual, guess = ref.labels[directional], predicted[directional]
        sample = binary_metrics(actual, guess)
        # An inverted score is diagnostic only. It never flips output or contributes to ranking.
        inverted = binary_metrics(actual, np.where(guess >= 0, 1 - guess, -1))
        row = {**sample, **rate_transition_metrics(ref, predicted, tolerance), "trial": trial,
               "inverted_balanced_accuracy": inverted["balanced_accuracy"]}
        groups[condition].append(row)
    summary = defaultdict(list)
    for rows in groups.values():
        reference = sum(r["reference"] for r in rows)
        predicted = sum(r["predicted"] for r in rows)
        matched = sum(r["matched"] for r in rows)
        delays = [d for r in rows for d in r["delays"]]
        seconds = sum(r["seconds"] for r in rows)
        for metric in ("balanced_accuracy", "macro_f1", "coverage", "inverted_balanced_accuracy"):
            summary[metric].append(median(r[metric] for r in rows))
        summary["event_f1"].append(2 * matched / max(reference + predicted, 1))
        summary["event_recall"].append(matched / max(reference, 1))
        summary["event_precision"].append(matched / max(predicted, 1))
        summary["extra_per_min"].append(60 * (predicted - matched) / seconds)
        summary["brief_per_min"].append(60 * sum(r["brief"] for r in rows) / seconds)
        if delays:
            summary["signed_delay_s"].append(median(delays))
            summary["abs_delay_s"].append(median(map(abs, delays)))
    return {**{key: mean(values) for key, values in summary.items()},
            "trials": sum(map(len, groups.values())), "conditions": len(groups),
            "reference_turns": sum(r["reference"] for rows in groups.values() for r in rows)}


def trial_references(rec, eligible):
    references = []
    for trial in eligible:
        indices = np.flatnonzero(rec.trial == trial)
        if len(indices) < 20 * HZ:
            continue
        segment = slice(indices[0], indices[-1] + 1)
        valid, labels = rec.valid[segment], rec.phase[segment]
        if valid.sum() < 20 * HZ or not np.any(valid & np.isin(labels, (0, 1))):
            continue
        references.append((trial, rec.condition[indices[0]], segment,
                           Ref(labels, valid, reference_events(labels, valid))))
    return references


def source_bank(pilot):
    rec, grid, fresh, _, _, _, _, origin, trials, cue = pilot
    fixed = {name: wave for (name, axis, gain), wave in waveform_bank(grid, fresh).items()
             if axis == "X-" and gain == "fixed" and name != "Tilt carrier bank, 1 s"}
    sources = {NO_SETUP: fixed, PACED: {}}
    for seconds in (10, 20, 30):
        setup = (rec.trial == trials[0][0]) & (rec.time + origin < trials[0][-2] + seconds)
        cued = cued_waveforms(grid, fresh, cue, setup)
        for (name, penalty, gain), wave in cued.items():
            if (penalty == "paced" and gain == "setup range") or gain == "setup range x2 span":
                sources[PACED][f"{seconds} s | {name} | {penalty}"] = wave
    return sources


def paired_direction(pilot, metadata):
    rec, _, fresh, *_ = pilot
    bank = build_filters(rec, metadata["calibration"])
    first = bank.first
    wave = np.full(len(rec.time), np.nan)
    key = "refined calibration FIR", "projections, 0.3s taps, alpha=10"
    wave[first:] = np.where(fresh[first:] & rec.available[first:], bank.waves[key], np.nan)
    direction = np.full(len(rec.time), -1, dtype=np.int8)
    features = bank.features["projection + XYZ, 5s taps"]
    phase = rec.phase[first:]
    for stop in (12, 20, 28):
        train = (rec.valid & rec.available)[first:] & np.isin(phase, (0, 1)) & (rec.trial[first:] <= stop)
        test = (rec.trial[first:] > stop) & (rec.trial[first:] <= stop + 8) & (rec.available & fresh)[first:]
        scaler = StandardScaler().fit(features[train])
        model = LogisticRegression(C=1 / (.01 * train.sum()), class_weight="balanced", max_iter=250)
        model.fit(scaler.transform(features[train]), phase[train])
        direction[first:][test] = model.predict(scaler.transform(features[test]))
    return legacy_direction(wave, 15), direction


def rank(metrics):
    return (
        round((metrics["balanced_accuracy"] + metrics["event_f1"]) / 2, 8),
        -metrics["extra_per_min"], -metrics.get("abs_delay_s", 3.), -metrics["brief_per_min"],
    )


def metrics_mean(left, right):
    return {key: mean((left[key], right[key])) for key in left.keys() & right.keys()
            if key not in ("trials", "conditions", "reference_turns")}


def rule_label(recipe):
    kind, width, smoothing, threshold, dwell, lock, idle = recipe
    return {"trend": kind, "width": width, "smoothing": smoothing, "threshold_rms": threshold,
            "dwell": dwell, "lock": lock, "idle": idle}


def winner(source, rule, *scores):
    return {"source": source, "rule": rule_label(rule),
            "pilot_1": scores[0], "pilot_2": scores[1], "pooled": metrics_mean(*scores)}


def jitter_screen(rule):
    """Compare decoders on the same simulated waveforms with imposed vibration."""
    rng = np.random.default_rng(42)
    time = np.arange(120 * HZ) / HZ
    rows = []
    for bpm in (6, 10, 14):
        angle = 2 * np.pi * bpm / 60 * time
        clean = .5 + .18 * np.sin(angle)
        speed = np.cos(angle)
        labels = np.where(speed > .16, 0, np.where(speed < -.16, 1, -1))
        valid = time >= 5
        ref = Ref(labels, valid, reference_events(labels, valid))
        trials = [(1, "simulation", slice(None), ref)]
        for level in (.006, .018):
            wave = clean + rng.normal(0, level, len(time))
            for center, sign in zip(np.arange(7, 116, 4), rng.choice((-1, 1), 28), strict=True):
                wave += sign * .07 * np.exp(-.5 * ((time - center) / .16) ** 2)
            for name, direction in (
                ("previous raw slope", legacy_direction(wave, 5)),
                ("selected rule", next(predictions(wave, [rule]))[1]),
            ):
                rows.append({"bpm": bpm, "noise_sd": level, "method": name, **score(direction, trials, HZ)})
    return rows


def benchmark(data, output):
    pilots = read_pilots(data)
    previous = json.loads((data / "reconstructed-feedback/reconstruction.json").read_bytes())
    all_scores, stored, references, baselines = [], [], [], []
    settings = list(rules())
    for i, (pilot, metadata) in enumerate(zip(pilots, previous["recordings"], strict=True), 1):
        rec = pilot[0]
        all_trials, later_trials = trial_references(rec, LATER), trial_references(rec, FORWARD)
        if len(all_trials) != 35 or len(later_trials) != 24:
            raise ValueError("Both comparisons require all later trials from each pilot")
        sources = source_bank(pilot)
        fixed = sources[NO_SETUP]["Tilt minus trailing 6 s"]
        paced_key = f"10 s | {OLD_PACED_KEY[0]} | {OLD_PACED_KEY[1]}"
        paired, forward = paired_direction(pilot, metadata)
        baseline = {OLD_FIXED: legacy_direction(fixed, 5),
                    OLD_PACED: legacy_direction(sources[PACED][paced_key], 5), PAIRED_BASE: paired}
        baselines.append({"main": {name: score(direction, all_trials) for name, direction in baseline.items()},
                          "forward": {name: score(direction, later_trials)
                                      for name, direction in {**baseline, FORWARD_BASE: forward}.items()},
                          "within_one_second": {name: score(direction, all_trials, HZ)
                                                for name, direction in baseline.items()}})
        references.append((all_trials, later_trials))
        group_scores = {}
        for regime, waves in sources.items():
            candidates = {}
            for name, wave in waves.items():
                for recipe, estimate in predictions(wave, settings):
                    metrics = score(estimate, all_trials)
                    candidates[name, recipe] = metrics
                    all_scores.append({"pilot": i, "regime": regime, "source": name, **rule_label(recipe), **metrics})
            group_scores[regime] = candidates
        stored.append((sources, group_scores))
        print(f"Pilot {i}: {sum(map(len, group_scores.values()))} directions, {len(all_trials)} trials", flush=True)

    result = {
        "baselines": {window: {name: {"pilot_1": baselines[0][window][name], "pilot_2": baselines[1][window][name],
                                     "pooled": metrics_mean(baselines[0][window][name], baselines[1][window][name])}
                               for name in baselines[0][window]} for window in
                      ("main", "forward", "within_one_second")},
        "regimes": {},
    }
    for regime in (NO_SETUP, PACED):
        scores = [item[1][regime] for item in stored]
        shared = sorted(scores[0].keys() & scores[1].keys())
        best = max(shared, key=lambda key: rank(metrics_mean(scores[0][key], scores[1][key])))
        finalists = [max(donor, key=lambda key: rank(donor[key])) for donor in scores[: : -1]]
        primary_source = "Tilt minus trailing 6 s" if regime == NO_SETUP else paced_key
        fixed_source_best = max((key for key in shared if key[0] == primary_source),
                                key=lambda key: rank(metrics_mean(scores[0][key], scores[1][key])))
        name, rule = best
        selected = winner(name, rule, scores[0][best], scores[1][best])
        optimized, forward, swapped_polarity, raw, strict_timing = [], [], [], [], []
        for i, ((sources, _), (all_trials, later_trials)) in enumerate(zip(stored, references, strict=True)):
            wave = sources[regime][name]
            estimate = next(predictions(wave, [rule]))[1]
            raw.append(score(legacy_direction(wave, 5), all_trials))
            forward.append(score(estimate, later_trials))
            strict_timing.append(score(estimate, all_trials, HZ))
            swapped_polarity.append(score(next(predictions(1 - wave, [rule]))[1], all_trials))
            transfer_name, transfer_rule = finalists[i]
            metrics = scores[i][finalists[i]]
            optimized.append({"source": transfer_name, "rule": rule_label(transfer_rule), "scores": metrics})
        result["regimes"][regime] = {
            "pooled_winner": selected, "opposite_recording": optimized,
            "opposite_recording_mean": metrics_mean(*(fold["scores"] for fold in optimized)),
            "winner_raw_rule": metrics_mean(*raw), "winner_forward_window": metrics_mean(*forward),
            "winner_reversed_sign": metrics_mean(*swapped_polarity),
            "winner_within_one_second": metrics_mean(*strict_timing),
            "jitter_simulation": jitter_screen(rule),
            "previous_source_best_rule": winner(*fixed_source_best, scores[0][fixed_source_best], scores[1][fixed_source_best]),
            "configurations": len(shared),
        }

    write_table(output / "configurations.csv", all_scores)
    result["reference_turns"] = sum(len(ref.transitions) for trials, _ in references for *_, ref in trials)
    result["main_trials"] = sum(len(trials) for trials, _ in references)
    return result


def run(data, output):
    output.mkdir(parents=True, exist_ok=True)
    metadata = Path(__file__).with_name("benchmark_polar_only.py")
    manifest = {"status": "started", "utc": datetime.now(timezone.utc).isoformat(),
                "python": platform.python_version(), "command": sys.argv,
                "code": {path.name: digest(path) for path in (Path(__file__), metadata,
                          metadata.with_name("validate_pilot_breathing.py"),
                          metadata.with_name("benchmark_polar_processing.py"),
                          metadata.with_name("polar_signal_processing.py"))}}
    try:
        paths = sorted(path for path in (data / "xdf-csv").glob("*/*") if path.suffix in (".csv", ".json"))
        paths.append(data / "reconstructed-feedback/reconstruction.json")
        manifest["inputs"] = {str(path.relative_to(data)): digest(path) for path in paths}
        result = benchmark(data, output)
        (output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        manifest.update(status="passed", output={name: digest(output / name) for name in ("configurations.csv", "summary.json")})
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
        run(args.data, args.output or args.data / "polar-only-direction")
