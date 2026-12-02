# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.6", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare low-lag causal direction observers with the published Polar incumbents."""

import argparse
from datetime import datetime, timezone
from itertools import product
import json
from pathlib import Path
import platform
import sys

import numpy as np
from scipy.signal import lfilter
from threadpoolctl import threadpool_limits

from benchmark_polar_direction import (
    LATER, NO_SETUP, PACED, Ref, decode, events, metrics_mean, noise_scale, predictions,
    reference_events, score, source_bank, trend, trial_references,
)
from benchmark_polar_only import HZ, ROOT, digest, read_pilots, spans
from polar_signal_processing import ema, trailing_mean
from validate_pilot_breathing import write_table


FIXED_SOURCE = "Rolling tilt PCA, 16 s"
PACED_SOURCE = "10 s | Tilt projection with 0.6 s history | ridge 0.01"
INCUMBENTS = {
    NO_SETUP: (FIXED_SOURCE, ("difference", 3, 0, .15, 2, 8, 0)),
    PACED: (PACED_SOURCE, ("difference", 12, 0, .15, 2, 8, 0)),
}
SOURCES = {
    NO_SETUP: (FIXED_SOURCE, "Tilt minus trailing 6 s", "Tilt minus trailing 12 s",
               "Recursive tangent PCA, 4/8 s", "Tilt EMA HP 3 s", "Polar tilt blend"),
    PACED: (PACED_SOURCE, "10 s | Tilt projection with 0.6 s history | ridge 0.1",
            "10 s | Tilt projection | ridge 0.01", "10 s | Tangent PCA sign | paced",
            "20 s | Tilt projection with 0.6 s history | ridge 0.01", "Paced tilt blend"),
}
FREQUENCIES = np.array([.06, .08, .105, .13, .16, .20, .25, .31])
GATES = ((.12, 2, 8, 0), (.22, 2, 8, 0), (.35, 2, 8, 0), (.22, 1, 8, 0),
         (.18, 1, 10, 0), (.12, 2, 12, 0), (.20, 2, 12, 0), (.2, 2, 8, 15),
         (.12, 1, 12, 0), (.28, 1, 14, 0))


def endpoint_speed(values, width, degree, lead):
    """Degree-2/3 local derivative evaluated at the current sample or extrapolated."""
    time = -np.arange(width) / HZ
    basis = np.polynomial.polynomial.polyvander(time, degree)
    derivative = np.r_[0., np.arange(1, degree + 1) * lead ** np.arange(degree)]
    weights = derivative @ np.linalg.pinv(basis)
    out = lfilter(weights, [1.], values)
    out[:width - 1] = np.nan
    return out


def observer_speed(values, alpha, beta, ceiling):
    """Track position and speed and bound the correction from an isolated outlier."""
    noise = np.diff(values, prepend=values[0])
    limit = np.maximum(ceiling * np.sqrt(ema(noise ** 2, 2.0)), .012)
    output = np.full(len(values), np.nan)
    position, per_sample_speed = values[0], 0.
    for i, value in enumerate(values[1:], 1):
        next_position = position + per_sample_speed
        error = min(limit[i], max(-limit[i], value - next_position))
        position = next_position + alpha * error
        per_sample_speed = .995 * per_sample_speed + beta * error
        output[i] = HZ * per_sample_speed
    return output


def oscillator_speed(values, seconds, lead):
    """Blend current phase evidence across a fixed broad bank, with causal weights."""
    time = np.arange(len(values)) / HZ
    angular = 2 * np.pi * FREQUENCIES
    carriers = np.exp(1j * time[:, None] * angular)
    centered = values - ema(values, 5.)
    coeffs = 2 * ema(centered[:, None] * carriers.conj(), seconds)
    signal = coeffs * carriers
    # Combine channels relative to current historical spectral power. No target rate is used.
    power = ema(np.abs(coeffs) ** 2, 2 * seconds)
    safe = np.maximum(power.max(axis=1, keepdims=True), 1e-10)
    weight = (power / safe) ** 3
    derivative = -(signal * np.exp(1j * lead * angular)).imag * angular
    speed = (weight * derivative).sum(axis=1) / np.maximum(weight.sum(axis=1), 1e-12)
    speed[:2 * HZ] = np.nan
    return speed


def segmentwise(wave, operation, *params):
    output = np.full(len(wave), np.nan)
    for segment in spans(np.isfinite(wave)):
        values = wave[segment]
        output[segment] = operation(values - values[0], *params)
    return output


def evidence_bank(wave):
    for width, degree, lead in product((10, 15, 20, 25), (2, 3), (0., .2)):
        yield ("local polynomial", width, degree, lead), segmentwise(wave, endpoint_speed, width, degree, lead)
    for alpha, beta in ((.12, .012), (.18, .018), (.25, .035), (.35, .065)):
        for ceiling in (1.8, 3.):
            yield ("bounded observer", alpha, beta, ceiling), segmentwise(wave, observer_speed, alpha, beta, ceiling)
    for seconds, lead in product((.8, 1.3, 2.0), (0., .3)):
        observed = segmentwise(wave, oscillator_speed, seconds, lead)
        yield ("oscillator", seconds, lead), observed
        direct = trend(wave, "difference", 6, 0)
        yield ("oscillator blend", seconds, lead), .6 * observed + .4 * direct
    fast = trend(wave, "difference", 3, 0)
    for width, weight in product((8, 12, 17), (.35, .65)):
        slow = trend(wave, "difference", width, 0)
        prediction = fast + weight * (fast - slow)
        # Limit the emphasis on the newest samples by using a clipped correction.
        scale = np.minimum(noise_scale(fast), noise_scale(slow))
        yield ("bounded slope lead", width, weight), slow + np.clip(prediction - slow, -scale, scale)
        yield ("dual slope blend", width, weight), weight * fast + (1 - weight) * slow


def guarded(evidence, gate, scale=None):
    threshold, dwell, lock, idle = gate
    if scale is None:
        scale = noise_scale(evidence)
    return decode(evidence, threshold * scale, dwell, lock, idle)


def blend(first, second):
    def normalized(values):
        centered = values - trailing_mean(values, 12 * HZ)
        return centered / np.maximum(4 * np.sqrt(trailing_mean(centered ** 2, 12 * HZ)), .05)
    output = np.full(len(first), np.nan)
    for segment in spans(np.isfinite(first) & np.isfinite(second)):
        output[segment] = .5 + .55 * normalized(first[segment]) + .45 * normalized(second[segment])
    return output


def inputs(pilot):
    sources = source_bank(pilot)
    fixed, paced = sources[NO_SETUP], sources[PACED]
    fixed["Polar tilt blend"] = blend(fixed[FIXED_SOURCE], fixed["Tilt minus trailing 6 s"])
    paced["Paced tilt blend"] = blend(paced[PACED_SOURCE], paced["10 s | Tilt projection | ridge 0.01"])
    return sources


def score_both(predicted, trials):
    result = score(predicted, trials)
    strict = score(predicted, trials, tolerance=HZ)
    result.update(f1_1s=strict["event_f1"], recall_1s=strict["event_recall"])
    return result


def qualifies(row, base):
    """Require a meaningful early-turn gain with limits on regressions elsewhere."""
    return (
        row["f1_1s"] >= base["f1_1s"] + .01
        and row["event_f1"] >= base["event_f1"] - .015
        and row["balanced_accuracy"] >= base["balanced_accuracy"] - .02
        and row["brief_per_min"] <= base["brief_per_min"] + .5
        and row["extra_per_min"] <= base["extra_per_min"] * 1.10
        and row["coverage"] >= .95
    )


def rank(row):
    return (.45 * row["f1_1s"] + .30 * row["balanced_accuracy"] + .25 * row["event_f1"],
            -row["brief_per_min"], -row.get("abs_delay_s", 3.))


def predict(wave, recipe):
    return guarded(dict(evidence_bank(wave))[recipe[1]], recipe[2])


def describe(key):
    source, method, guard = key
    return {"source": source, "method": method, "guard": guard}


def stress(incumbent, candidate):
    """Simulated packet holds, rate changes, a breath hold, and a 1.4-s dropout."""
    rng = np.random.default_rng(42)
    time = np.arange(110 * HZ) / HZ
    packet_t = np.arange(0., time[-1], .36)
    slope = np.select((time < 35., time < 65., time < 77.), (6, 10, 0), default=14)
    phase = (2 * np.pi / (60 * HZ)) * np.cumsum(slope)
    clean = .5 + .18 * np.sin(phase)
    packet_w = np.interp(packet_t, time, clean) + rng.normal(0, .008, len(packet_t))
    for center, sign in ((20., 1), (44., -1), (85., 1), (99., -1)):
        packet_w += sign * .07 * np.exp(-.5 * ((packet_t - center) / .16) ** 2)
    last = np.searchsorted(packet_t, time, side="right") - 1
    wave = packet_w[last]
    gap = (time >= 49) & (time < 50.4)
    wave[gap] = np.nan
    labels = np.where((slope > 0) & (np.cos(phase) > .16), 0,
                      np.where((slope > 0) & (np.cos(phase) < -.16), 1, -1))
    valid = time >= 5
    trials = [(1, "simulation", slice(None), Ref(labels, valid, reference_events(labels, valid)))]
    result = {}
    for kind in ("published", "candidate"):
        if kind == "published":
            prediction = next(predictions(wave, [incumbent]))[1]
        else:
            prediction = predict(wave, candidate)
        row = score_both(prediction, trials)
        row.update(unknown_during_gap=bool((prediction[gap] == -1).all()),
                   hold_turns=len(events(prediction[(time >= 67) & (time < 77)], 1, 8, False)))
        result[kind] = row
    return result


def finalist(pipelines, reports, refs, regime, key):
    scores = [report[regime][key] for report in reports]
    sign_error = []
    for pipeline, trials in zip(pipelines, refs, strict=True):
        wave = pipeline[regime][key[0]]
        sign_error.append(score_both(predict(1 - wave, key), trials))
    return {"recipe": describe(key), "pilots": scores, "pooled": metrics_mean(*scores),
            "reversed_sign": metrics_mean(*sign_error), "stress": stress(INCUMBENTS[regime][1], key)}


def run_benchmark(data, output):
    pilots = read_pilots(data)
    pipelines, refs, reports, baseline, rows = [], [], [], [], []
    for i, pilot in enumerate(pilots, 1):
        sources = inputs(pilot)
        references = trial_references(pilot[0], LATER)
        if len(references) != 35:
            raise ValueError(f"Expected 35 comparable trials in pilot {i}")
        pipelines.append(sources)
        refs.append(references)
        base_scores, new_scores = {}, {}
        for regime, (old_source, old_rule) in INCUMBENTS.items():
            published = next(predictions(sources[regime][old_source], [old_rule]))[1]
            base_scores[regime] = score_both(published, references)
            candidates = {}
            for name in SOURCES[regime]:
                wave = sources[regime][name]
                for method, evidence in evidence_bank(wave):
                    scale = noise_scale(evidence)
                    for gate in GATES:
                        directions = guarded(evidence, gate, scale)
                        key = name, method, gate
                        metrics = score_both(directions, references)
                        candidates[key] = metrics
                        rows.append({"pilot": i, "regime": regime, **describe(key), **metrics})
            new_scores[regime] = candidates
            print(f"Pilot {i} {regime}: {len(candidates)} candidates on 35 trials", flush=True)
        baseline.append(base_scores)
        reports.append(new_scores)

    results = {}
    for regime in INCUMBENTS:
        base_scores = [b[regime] for b in baseline]
        pooled_base = metrics_mean(*base_scores)
        scores = [group[regime] for group in reports]
        shared = sorted(scores[0].keys() & scores[1].keys())
        pooled = {key: metrics_mean(scores[0][key], scores[1][key]) for key in shared}
        eligible = [key for key, metrics in pooled.items() if qualifies(metrics, pooled_base)]
        folds = []
        for i in range(len(pilots)):
            donor = 1 - i
            donor_eligible = [key for key in scores[donor] if qualifies(scores[donor][key], base_scores[donor])]
            selected = max(donor_eligible, key=lambda key: rank(scores[donor][key]), default=None)
            folds.append({"recipe": describe(selected) if selected else "Published incumbent",
                          "metrics": scores[i][selected] if selected else base_scores[i]})
        selected = max(eligible, key=lambda key: rank(pooled[key]), default=None)
        best_tradeoff = max(shared, key=lambda key: rank(pooled[key]))
        results[regime] = {
            "baseline": {"pilots": base_scores, "pooled": pooled_base},
            "screened": len(shared), "qualified": len(eligible),
            "winner": finalist(pipelines, reports, refs, regime, selected) if selected else None,
            "unconstrained": {"recipe": describe(best_tradeoff), "pooled": pooled[best_tradeoff]},
            "transfer": {"pilots": folds, "pooled": metrics_mean(*(fold["metrics"] for fold in folds))},
        }
    write_table(output / "refinement-configurations.csv", rows)
    return results


def run(data, output):
    output.mkdir(parents=True, exist_ok=True)
    source = Path(__file__)
    tools = ("benchmark_polar_direction.py", "benchmark_polar_only.py",
             "validate_pilot_breathing.py", "polar_signal_processing.py", "reconstruct_pilot_feedback.py")
    manifest = {"status": "started", "utc": datetime.now(timezone.utc).isoformat(),
                "python": platform.python_version(), "command": sys.argv,
                "code": {path.name: digest(path) for path in (source, *(source.with_name(name) for name in tools))}}
    try:
        paths = sorted(path for path in (data / "xdf-csv").glob("*/*") if path.suffix in (".csv", ".json"))
        paths.append(data / "reconstructed-feedback/reconstruction.json")
        manifest["inputs"] = {str(path.relative_to(data)): digest(path) for path in paths}
        results = run_benchmark(data, output)
        (output / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        manifest.update(status="passed", output={name: digest(output / name) for name in
                                                 ("summary.json", "refinement-configurations.csv")})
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
        run(args.data, args.output or args.data / "polar-direction-refinement")
