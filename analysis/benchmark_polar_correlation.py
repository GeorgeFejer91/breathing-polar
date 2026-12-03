# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0", "threadpoolctl==3.6.0"]
# ///
"""Causal waveform search on the numbered Polar H10 replay projections."""

import argparse
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
from polar_paced_tracker import (
    HZ,
    HarmonicReadout,
    PolarTiltViews,
    harmonic_state,
    paced_setup_cue,
    setup_fit,
)
from scipy.signal import butter, lfilter, sosfilt
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = tuple(base + suffix for suffix in ("", "_no_feedback") for base in ("normal", "deep", "shallow"))
INPUTS = {
    "paced10": "winner_176",
    "paced20": "winner_177",
    "directX": "winner_180",
    "fixedX": "winner_183",
    "uncuedPCA": "winner_184",
    "pairedFIR": "winner_49",
    "pairedTilt": "winner_105",
    "pairedRidge": "winner_125",
    "pairedPCA": "winner_78",
}
BLENDS = {
    "paced pair": ("paced10", "paced20"),
    "fixed pair": ("directX", "fixedX"),
    "paired median": ("pairedFIR", "pairedTilt", "pairedRidge", "pairedPCA"),
    "paced and fixed": ("paced10", "paced20", "fixedX"),
}
NAMES = [*INPUTS, *BLENDS]


def spans(mask):
    starts, stops = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2).T
    return zip(starts, stops, strict=True)


@dataclass
class Trial:
    pilot: int
    number: int
    condition: str
    repeat: int
    elapsed_ms: np.ndarray
    inputs: np.ndarray
    references: np.ndarray
    score_span: slice
    replay: dict[str, np.ndarray]


def load_trials(directory, include_setup=False):
    def read(name):
        return json.loads((directory / f"pilot-{name}.json").read_bytes())

    original = read("original-replay")["recordings"]
    belt = {(v["condition"], v["repeat"]): v["tracks"] for v in read("waveform-replay")["trials"]}
    groups = [read(f"winners-{group}") for group in ("overall", "other")]
    tracks = [{(v["condition"], v["repeat"]): v["tracks"] for v in g["trials"]} for g in groups]
    columns = groups[0]["columns"] + groups[1]["columns"]
    ids = [columns.index(column) for column in INPUTS.values()]
    trials = []
    for pilot, recording in enumerate(original):
        for number, slot in enumerate(recording, 1):
            if number == 1 and not include_setup:
                continue
            key = slot["condition"], slot["repeat"]
            parts = [np.asarray(t[key][pilot], dtype=float) for t in tracks]
            time = parts[0][:, 0]
            if not np.array_equal(time, parts[1][:, 0]) or np.any(np.diff(time) != 100):
                raise ValueError("Polar estimates must share the original 10 Hz inference clock")
            replay = np.column_stack([a[:, 1:] for a in parts])
            inputs = replay[:, ids]
            index = list(INPUTS).index
            blends = [np.median(inputs[:, list(map(index, names))], axis=1) for names in BLENDS.values()]
            inputs = np.column_stack([inputs, *blends])

            # Only the scorer receives these signals. Use original target emissions
            # and interpolate the two bracketing measured, calibration-scaled belt rows.
            frame = np.asarray(slot["frames"], dtype=float)
            prev = np.searchsorted(frame[:, 0], time, side="right") - 1
            # The later-trials benchmark holds the last emitted target position.
            target = np.where(prev >= 0, frame[prev, 1], np.nan)
            force = np.asarray(belt[key][pilot], dtype=float)
            ft = force[:, 0]
            j = np.searchsorted(ft, time, side="right")
            left, right = np.maximum(0, j - 1), np.minimum(len(ft) - 1, j)
            reference = np.interp(time, ft, force[:, 1], left=np.nan, right=np.nan)
            reference[(ft[right] - ft[left] > 300) & (time != ft[left])] = np.nan
            references = np.column_stack((target, reference))
            common = np.isfinite(inputs).all(axis=1) & np.isfinite(references).all(axis=1)
            a, b = max(spans(common), key=lambda p: p[1] - p[0], default=(0, 0))
            if number != 1 and b - a < 30 * HZ:
                raise ValueError(f"Under 30 shared seconds for pilot {pilot + 1}, trial {number}")
            trials.append(
                Trial(
                    pilot + 1,
                    number,
                    *key,
                    time,
                    inputs,
                    references,
                    slice(a, b),
                    dict(zip(columns, replay.T, strict=True)),
                )
            )
    if len(trials) != (72 if include_setup else 70):
        raise ValueError("Expected 35 post-setup trials in each recording")
    return trials


def setup_features(trial, names, rate, memory, limit, adaptive):
    """Quadratures of the available Polar projections, independent of all references."""
    channels = [NAMES.index(name) for name in names]
    samples = trial.inputs[:, channels]
    features = np.full((len(samples), 2 * len(names)), np.nan)
    for a, b in spans(np.isfinite(samples).all(axis=1)):
        level = samples[a:b] - 0.5
        if limit:
            level = limit * np.tanh(level / limit)
        x = level - level[:1]
        if adaptive:
            rates = np.array([4, 5, 6, 8, 10, 12, 14, 18, 22]) / 60
            states = [harmonic_state(x, f, memory) for f in rates]
            cos, sin, power = (np.stack(array, axis=-1) for array in zip(*states, strict=True))
            strongest = np.argmax(power.mean(axis=1), axis=-1)[:, None, None]
            c, s = (np.take_along_axis(v, strongest, axis=-1)[..., 0] for v in (cos, sin))
        else:
            c, s, _ = harmonic_state(x, rate, memory)
        features[a:b] = np.column_stack((c, s))
    return features


def setup_search(trials, setup):
    groups = {
        "x": ("fixedX",),
        "paced pair": ("paced10", "paced20"),
        "uncued": ("fixedX", "uncuedPCA"),
        "mixed": ("paced10", "paced20", "fixedX", "uncuedPCA"),
        "paired": ("pairedPCA", "pairedFIR", "pairedTilt", "pairedRidge"),
        "all views": ("paced10", "paced20", "fixedX", "uncuedPCA", "pairedFIR", "pairedTilt", "pairedPCA"),
    }
    scores, keys = [], []
    for name, names in groups.items():
        for memory, limit, adaptive in product((1.5, 3.0, 6.0, 12.0, 20.0), (None, 0.20), (False, True)):
            matrices = [setup_features(t, names, 0.1, memory, limit, adaptive) for t in setup]
            tests = [setup_features(t, names, 0.1, memory, limit, adaptive)[t.score_span] for t in trials]
            for seconds, penalty in product((10, 20, 30, 40), (0.003, 0.03, 0.3)):
                weights = [
                    setup_fit(m, paced_setup_cue(t.elapsed_ms / 1000), seconds * HZ, penalty)
                    for m, t in zip(matrices, setup, strict=True)
                ]
                if any(w is None for w in weights):
                    continue
                block = []
                for t, matrix in zip(trials, tests, strict=True):
                    w = weights[t.pilot - 1]
                    wave = matrix @ w
                    c, s = np.hsplit(matrix, 2)
                    wc, ws = np.split(w, 2)
                    quadrature = s @ wc - c @ ws
                    compressed = 0.20 * wave / np.maximum(0.10, np.hypot(wave, quadrature))
                    block.append(correlations(np.column_stack((wave, compressed)), t.references[t.score_span]))
                for j, kind in enumerate(("level", "compressed")):
                    keys.append(
                        (
                            name,
                            "setup adaptive" if adaptive else "setup paced",
                            seconds,
                            memory,
                            limit,
                            penalty,
                            kind,
                        )
                    )
                    scores.append(np.asarray(block)[:, j])
    return keys, np.stack(scores, axis=1)


def delay_features(trial, names, delays):
    """Finite impulse response features in a fixed mounting or a paced setup."""
    data = trial.inputs[:, [NAMES.index(n) for n in names]]
    matrix = np.full((len(data), len(names) * len(delays)), np.nan)
    decay = np.exp(-1 / (6 * HZ))
    for a, b in spans(np.isfinite(data).all(axis=1)):
        x = data[a:b] - data[a]
        x -= lfilter([1 - decay], [1, -decay], x, axis=0)
        index = np.arange(len(x))
        matrix[a:b] = np.column_stack([x[np.maximum(0, index - lag)] for lag in delays])
    return matrix


def extended_setup(recordings):
    """Fit on 1, 2 or 3 chronological calibration trials; always evaluate trials 4–36."""
    namesets = {
        "X": ("directX", "fixedX"),
        "paced tilt": ("paced10", "paced20"),
        "Polar views": ("directX", "paced10", "paced20", "uncuedPCA"),
        "paired views": ("pairedPCA", "pairedFIR", "pairedTilt", "pairedRidge", "paced10", "paced20"),
    }
    later = [t for t in recordings if t.number > 3]
    keys, output = [], []
    for name, names in namesets.items():
        features = [
            (("FIR", delays), [delay_features(t, names, delays) for t in recordings])
            for delays in ((0, 3, 6), (0, 4, 10, 20, 35, 50), tuple(range(0, 151, 10)))
        ]
        for memory in (3.0, 8.0, 20.0):
            features.append(
                (("harmonic", memory), [setup_features(t, names, 0.1, memory, None, False) for t in recordings])
            )
        for feature, matrices in features:
            for count, penalty in product((1, 2, 3), (0.003, 0.03, 0.3)):
                weights = []
                for pilot in (1, 2):
                    fit = [
                        (m, paced_setup_cue(t.elapsed_ms / 1000))
                        for m, t in zip(matrices, recordings, strict=True)
                        if t.pilot == pilot and t.number <= count
                    ]
                    design, cue = (np.concatenate(v) for v in zip(*fit, strict=True))
                    valid = np.isfinite(design).all(axis=1) & np.isfinite(cue)
                    x = design[valid] - design[valid].mean(axis=0)
                    scale = np.maximum(0.01, np.sqrt(np.mean(x * x, axis=0)))
                    x /= scale
                    gram = x.T @ x
                    weights.append(
                        np.linalg.solve(
                            gram + max(1e-8, penalty * np.trace(gram)) * np.eye(len(scale)),
                            x.T @ (cue[valid] - cue[valid].mean()),
                        )
                        / scale
                    )
                block = []
                for m, t in zip(matrices, recordings, strict=True):
                    if t.number <= 3:
                        continue
                    w = weights[t.pilot - 1]
                    m = m[t.score_span]
                    wave = m @ w
                    measures = [wave]
                    if feature[0] == "harmonic":
                        c, s = np.hsplit(m, 2)
                        wc, ws = np.split(w, 2)
                        measures.append(0.20 * wave / np.maximum(0.10, np.hypot(wave, s @ wc - c @ ws)))
                    block.append(correlations(np.column_stack(measures), t.references[t.score_span]))
                for j, kind in enumerate(("level", "compressed")[: len(measures)]):
                    keys.append((name, *feature, count, penalty, kind))
                    output.append(np.asarray(block)[:, j])
    return later, keys, np.stack(output, axis=1)


def smooth_bank(levels):
    """Yield candidate displacements for a fresh span. Inputs are solely Polar levels."""
    yield ("identity",), levels - 0.5
    x = levels - levels[0]
    for lo, hi in product((0.025, 0.055, 0.08), (0.16, 0.24, 0.38)):
        filtered = sosfilt(butter(1, (lo, hi), fs=HZ, btype="bandpass", output="sos"), x, axis=0)
        velocity = np.diff(filtered, axis=0, prepend=filtered[:1]) * HZ
        for lead in (0.0, 0.4, 0.8):
            yield ("bandpass", lo, hi, lead), filtered + lead * velocity

    # Separated by prior: fixed protocol rate, or signal-selected 4–22 breaths/min.
    rates = np.array([4, 5, 6, 8, 10, 12, 14, 18, 22]) / 60
    for limit in (None, 0.20):
        signal = (
            x
            if limit is None
            else limit * (np.tanh((levels - 0.5) / limit) - np.tanh((levels[:1] - 0.5) / limit))
        )
        for memory in (1.5, 3.0, 5.0, 8.0, 12.0, 20.0):
            states = [harmonic_state(signal, f, memory) for f in rates]
            c, s, power = (np.stack(array, axis=-1) for array in zip(*states, strict=True))
            strongest = np.argmax(power, axis=-1)[..., None]
            for lead in (-0.6, -0.3, 0.0, 0.3, 0.6, 0.9, 1.2):
                phase = 2 * np.pi * rates * lead
                forecast = c * np.cos(phase) - s * np.sin(phase)
                for mode in ("paced", "adaptive"):
                    if mode == "paced":
                        wave = forecast[..., 2]
                        amplitude = np.hypot(c[..., 2], s[..., 2])
                    else:
                        wave = np.take_along_axis(forecast, strongest, axis=-1)[..., 0]
                        amplitude = np.take_along_axis(np.hypot(c, s), strongest, axis=-1)[..., 0]
                    yield (mode, memory, limit, lead, "level"), wave
                    # Compress amplitude variations with a finite floor to retain quiet holds.
                    yield (mode, memory, limit, lead, "compressed"), 0.20 * wave / np.maximum(0.10, amplitude)

    for seconds in (0.3, 0.7, 1.2):
        decay = np.exp(-1 / (seconds * HZ))
        base = lfilter([1 - decay], [1, -decay], x, axis=0)
        for cycle, retention in product((9.5, 10.0, 10.5), (0.35, 0.65, 0.85)):
            denominator = np.r_[1.0, np.zeros(round(cycle * HZ) - 1), -retention]
            yield (
                ("cycle average", seconds, cycle, retention),
                lfilter([1 - retention], denominator, base, axis=0),
            )


def trial_bank(inputs):
    # Each projection has its own freshness mask. Never reset a tracker on a
    # reference gap, or propagate filter memory across an unavailable Polar span.
    by_span = defaultdict(list)
    for col in range(inputs.shape[1]):
        for bounds in spans(np.isfinite(inputs[:, col])):
            by_span[bounds].append(col)
    blocks = [(a, b, cols, smooth_bank(inputs[a:b, cols])) for (a, b), cols in by_span.items()]
    for batch in zip(*(block[3] for block in blocks), strict=True):
        result = np.full(inputs.shape, np.nan)
        key = batch[0][0]
        for (a, b, cols, _), (name, wave) in zip(blocks, batch, strict=True):
            if name != key:
                raise AssertionError("Inconsistent candidate order")
            result[a:b, cols] = wave
        yield key, result


def correlations(waves, references):
    waves = waves - waves.mean(axis=0)
    ref = references - references.mean(axis=0)
    denom = np.linalg.norm(waves, axis=0)[:, None] * np.linalg.norm(ref, axis=0)
    # A flat output cannot earn correlation or silently drop a difficult trial.
    return np.divide(waves.T @ ref, denom, out=np.zeros_like(denom), where=denom > 1e-12)


def balanced(values, trials, indices):
    cells = []
    for pilot in sorted({trials[i].pilot for i in indices}):
        for condition in CONDITIONS:
            cell = [i for i in indices if trials[i].pilot == pilot and trials[i].condition == condition]
            if not cell:
                raise ValueError("Selection split lacks a pilot-condition cell")
            cells.append(np.median(values[cell], axis=0))
    return np.mean(cells, axis=0)


def search(trials):
    candidates = []
    trial_scores, belt = [], []
    for t in trials:
        refs = t.references[t.score_span]
        belt.append(correlations(refs[:, 1:], refs)[0, 0])
        rows, keys = [], []
        for spec, output in trial_bank(t.inputs):
            rows.extend(correlations(output[t.score_span], refs))
            keys.extend((name, *spec) for name in NAMES)
        if trial_scores and keys != candidates:
            raise AssertionError("Candidate order differs by trial")
        candidates = keys
        trial_scores.append(rows)
    values, belt = np.asarray(trial_scores), np.asarray(belt)
    return candidates, values, belt


def summarize(trials, keys, values, belt):
    def describe(indices, selected):
        score = balanced(values[:, selected], trials, indices)
        comparator = balanced(belt, trials, indices)
        return {
            "n": len(indices),
            "recipe": keys[selected],
            "target_r": score[0],
            "belt_r": score[1],
            "vernier_target_r": comparator,
            "gap": comparator - score[0],
            "trials_at_90": int(np.sum(values[indices, selected, 0] >= 0.9)),
        }

    indices = np.arange(len(trials))
    folds = []
    selectors = {
        "all": lambda k: True,
        "no paired belt setup": lambda k: not k[0].startswith("paired") and k[0] != "all views",
        "no setup": lambda k: k[0] in ("directX", "fixedX", "fixed pair") and not k[1].startswith("setup"),
        "rate agnostic": lambda k: k[1] in ("identity", "adaptive", "bandpass", "setup adaptive", "FIR"),
    }
    splits = [
        (
            f"transfer to pilot {pilot}",
            [i for i, t in enumerate(trials) if t.pilot != pilot],
            [i for i, t in enumerate(trials) if t.pilot == pilot],
        )
        for pilot in (1, 2)
    ]
    splits.append(
        (
            "reserved repetitions",
            [i for i, t in enumerate(trials) if t.repeat <= 4],
            [i for i, t in enumerate(trials) if t.repeat >= 5],
        )
    )
    for label, train, test in splits:
        donor = balanced(values, trials, train)[:, 0]
        for regime, eligible in selectors.items():
            allowed = [i for i, k in enumerate(keys) if eligible(k)]
            selected = max(allowed, key=donor.__getitem__)
            folds.append(
                dict(
                    split=label,
                    regime=regime,
                    **describe(test, selected),
                    by_pilot=[
                        describe([i for i in test if trials[i].pilot == p], selected)
                        for p in sorted({trials[i].pilot for i in test})
                    ],
                )
            )
    all_scores = balanced(values, trials, indices)
    best = int(np.argmax(all_scores[:, 0]))
    dev, test = splits[-1][1:]
    belt_selected = int(np.argmax(balanced(values, trials, dev)[:, 1]))
    return {
        "candidates": len(keys),
        "eligible_counts": {
            regime: sum(eligible(key) for key in keys) for regime, eligible in selectors.items()
        },
        "samples": int(sum(t.score_span.stop - t.score_span.start for t in trials)),
        "incumbent": describe(indices, keys.index(("paced10", "identity"))),
        "exploratory_best": describe(indices, best),
        "belt_selected_reserved": describe(test, belt_selected),
        "folds": folds,
    }


def harmonic_trials(recordings, motion_guard, rate_fallback=False):
    """Fit on each pilot's initial setup and replay the remaining trials."""
    cols = [NAMES.index(n) for n in ("fixedX", "uncuedPCA")]
    for pilot in (1, 2):
        setup = next(t for t in recordings if t.pilot == pilot and t.number == 1)
        tracker = HarmonicReadout(motion_guard=motion_guard, rate_fallback=rate_fallback)
        tracker.fit_paced(setup.inputs[:200, cols], first_tick_s=setup.elapsed_ms[0] / 1000)
        for t in recordings:
            if t.pilot != pilot or t.number == 1:
                continue
            tracker.reset()
            yield t, np.array([tracker.step(row) for row in t.inputs[:, cols]]), tracker.weights


def frozen_diagnostics(recordings, motion_guard, rate_fallback=False):
    """Score the streaming implementation directly and challenge the paced prior."""
    results = []
    for t, wave, weights in harmonic_trials(recordings, motion_guard, rate_fallback):
        if not motion_guard and not rate_fallback:
            matrix = setup_features(t, ("fixedX", "uncuedPCA"), 0.1, 20.0, 0.20, False)
            c, s = np.hsplit(matrix, 2)
            wc, ws = np.split(weights, 2)
            projected = matrix @ weights
            expected = 0.5 + 0.20 * projected / np.maximum(0.10, np.hypot(projected, s @ wc - c @ ws))
            np.testing.assert_allclose(wave, expected, rtol=0, atol=1e-10)
        scores = correlations(wave[t.score_span, None], t.references[t.score_span])[0]
        results.append((t, scores, wave[t.score_span]))

    def summary(rows):
        trials, scores, _ = zip(*rows, strict=True)
        values = balanced(np.asarray(scores), trials, np.arange(len(trials)))
        return {
            "n": len(trials),
            "target_r": values[0],
            "belt_r": values[1],
            "trials_at_90": sum(int(s[0] >= 0.9) for s in scores),
        }

    # Drive a clean sinusoid for 60 s, then freeze both ACC projections for 60 s.
    # Evaluate a new, offline synthetic receiver setup using the same readout.
    t = np.arange(1200) / HZ
    phase = 2 * np.pi * 0.1 * t + 0.73
    levels = 0.5 + 0.2 * np.column_stack((np.sin(phase), np.cos(phase)))
    tracker = HarmonicReadout(motion_guard=motion_guard, rate_fallback=rate_fallback)
    tracker.fit_paced(levels[:200])
    levels[600:] = levels[599]
    wave = np.array([tracker.step(row) for row in levels]) - 0.5

    def hold_peak(seconds):
        start = (60 + seconds) * HZ
        return float(np.max(np.abs(wave[start : start + 10 * HZ])))

    reserved = [r for r in results if r[0].repeat >= 5]
    paired_checks = []
    for t, _, w in reserved:
        other = next(
            x
            for x, _, _ in reserved
            if x.pilot == t.pilot and x.condition == t.condition and x.repeat != t.repeat
        )
        elapsed = t.elapsed_ms[t.score_span]
        own = t.references[t.score_span, 1]
        swapped = np.interp(
            elapsed,
            other.elapsed_ms[other.score_span],
            other.references[other.score_span, 1],
            left=np.nan,
            right=np.nan,
        )
        matched = np.isfinite(swapped)
        comparison = correlations(w[matched, None], np.column_stack((own[matched], swapped[matched])))[0]
        phase = 2 * np.pi * 0.1 * elapsed / 1000
        basis = np.column_stack((np.ones(len(w)), np.cos(phase), np.sin(phase)))
        pair = np.column_stack((w, own))
        residual = pair - basis @ np.linalg.lstsq(basis, pair, rcond=None)[0]
        residual_r = correlations(residual[:, :1], residual[:, 1:])[0, 0]
        paired_checks.append([*comparison, residual_r])
    matched, swapped, residual = balanced(
        np.asarray(paired_checks), [r[0] for r in reserved], np.arange(len(reserved))
    )
    hold_excursions = np.flatnonzero(np.abs(wave[600:]) > 0.02)
    return {
        "all": summary(results),
        "reserved": summary(reserved),
        "pilot_reserved": [
            summary([r for r in results if r[0].pilot == p and r[0].repeat >= 5]) for p in (1, 2)
        ],
        "belt_checks_reserved": {
            "same_trial": matched,
            "different_repeat": swapped,
            "after_removing_paced_cycle": residual,
        },
        "conditions_reserved": {
            co: np.mean(
                [
                    np.median([s for t, s, _ in reserved if t.pilot == p and t.condition == co], axis=0)
                    for p in (1, 2)
                ],
                axis=0,
            ).tolist()
            for co in CONDITIONS
        },
        "flat_hold_last_excursion_s": float(hold_excursions[-1] / HZ) if hold_excursions.size else None,
        "hold_peak_by_decade": {str(s): hold_peak(s) for s in range(0, 60, 10)},
    }


def packet_challenge():
    """Engineering screen from 100 Hz synthetic XYZ, including sensor noise on a hold."""
    rng = np.random.default_rng(42)
    g = np.array([-0.31, 0.75, 0.58])
    g /= np.linalg.norm(g)
    tangent = np.array([-1.0, 0.0, 0.0]) + g[0] * g
    tangent /= np.linalg.norm(tangent)
    result = []
    for bpm, noise_mg in product((6, 10, 14), (0.2, 2.0)):
        native = np.arange(14400) / 100

        # 30 s uncued then 20 s paced. After setup the new trial has a different phase.
        def movement(t, trial_bpm):
            base = np.where(t < 30.36, 2 * np.pi * t / 7, 2 * np.pi * (t - 30.36) / 10)
            trial = np.minimum(t - 50.36, 40)
            return np.sin(np.where(t < 50.36, base, 1.13 + 2 * np.pi * (trial_bpm / 60) * trial))

        theta = 0.025 * movement(native, bpm)
        raw = 1000 * (np.cos(theta)[:, None] * g + np.sin(theta)[:, None] * tangent)
        raw += rng.normal(0, noise_mg, raw.shape)
        packets = raw.reshape(-1, 36, 3)
        clock = 0.36 + np.arange(1400) / HZ
        ends = native[35::36]
        index = np.searchsorted(ends, clock, side="right") - 1
        age = clock - ends[index]
        views = PolarTiltViews()
        views.fit_uncued(packets[index[:300], -12:].mean(axis=1) / 1000)
        levels = np.array([views.step(packets[i], a) for i, a in zip(index[300:], age[300:], strict=True)])
        target = 0.5 + 0.2 * movement(clock, bpm)
        for guard, fallback in ((False, False), (True, False), (True, True)):
            tracker = HarmonicReadout(motion_guard=guard, rate_fallback=fallback)
            tracker.fit_paced(levels[:200])
            wave = np.array([tracker.step(row) for row in levels[200:]])
            r = correlations(wave[:400, None], target[500:900, None])[0, 0]
            result.append(
                {
                    "bpm": bpm,
                    "noise_mg": noise_mg,
                    "guard": guard,
                    "fallback": fallback,
                    "target_r": r,
                    "hold_peak_20_to_40s": float(np.max(np.abs(wave[600:800] - 0.5))),
                }
            )
    return result


def deviation_transfer(recordings):
    """Try to recover deviations from the pacer with a short learned ACC correction."""
    data = []
    for pilot in (1, 2):
        setup = next(t for t in recordings if t.pilot == pilot and t.number == 1)
        tracker = HarmonicReadout()
        cols = [NAMES.index(n) for n in ("fixedX", "uncuedPCA")]
        tracker.fit_paced(setup.inputs[:200, cols], first_tick_s=setup.elapsed_ms[0] / 1000)
        for t in recordings:
            if t.pilot != pilot or t.number <= 3:
                continue
            tracker.reset()
            base = np.array([tracker.step(row) for row in t.inputs[:, cols]])[t.score_span]
            matrix = delay_features(t, ("fixedX", "uncuedPCA", "paced10"), (0, 3, 8, 15))[t.score_span]
            clock = 2 * np.pi * 0.1 * t.elapsed_ms[t.score_span] / 1000
            basis = np.column_stack((np.ones(len(base)), np.cos(clock), np.sin(clock)))
            belt = t.references[t.score_span, 1]
            # Only the donor fit and the evaluator can use whole-trial residuals.
            residual = belt - basis @ np.linalg.lstsq(basis, belt, rcond=None)[0]
            data.append((t, base, matrix, residual, basis))
    rows = []
    for pilot in (1, 2):
        donor = [(m, y) for t, _, m, y, _ in data if t.pilot != pilot and t.repeat <= 4]
        x, y = (np.concatenate(vector) for vector in zip(*donor, strict=True))
        mean = x.mean(axis=0)
        scale = np.maximum(0.01, x.std(axis=0))
        x = (x - mean) / scale
        gram = x.T @ x
        w = np.linalg.solve(gram + 0.05 * np.trace(gram) * np.eye(len(scale)), x.T @ y)
        for t, base, matrix, residual, basis in data:
            if t.pilot != pilot or t.repeat < 5:
                continue
            corrected = base + ((matrix - mean) / scale) @ w
            innovation = corrected - basis @ np.linalg.lstsq(basis, corrected, rcond=None)[0]
            scores = correlations(corrected[:, None], t.references[t.score_span])[0]
            rows.append((t, [*scores, correlations(innovation[:, None], residual[:, None])[0, 0]]))
    trials, scores = zip(*rows, strict=True)
    target, belt, residual = balanced(np.asarray(scores), trials, np.arange(len(trials)))
    return {"n": len(trials), "target_r": target, "belt_r": belt, "residual_r": residual}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    cli.add_argument("--output", type=Path, default=ROOT / "data/polar-correlation")
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        recordings = load_trials(args.replay, include_setup=True)
        trials = [t for t in recordings if t.number != 1]
        keys, values, belt = search(trials)
        setup_keys, setup_scores = setup_search(trials, [t for t in recordings if t.number == 1])
        keys += setup_keys
        values = np.concatenate((values, setup_scores), axis=1)
        report = summarize(trials, keys, values, belt)
        report["setup_trials_excluded"] = 2
        later, extended_keys, extended = extended_setup(recordings)
        later_index = [i for i, t in enumerate(trials) if t.number > 3]
        ext_report = summarize(
            later,
            keys + extended_keys,
            np.concatenate((values[later_index], extended), axis=1),
            belt[later_index],
        )
        ext_report.update(setup_trials_excluded=6, additional_candidates=len(extended_keys))
        report["extended_setup_comparison"] = ext_report
        report["frozen_candidate"] = frozen_diagnostics(recordings, motion_guard=False)
        report["motion_guard"] = frozen_diagnostics(recordings, motion_guard=True)
        report["rate_fallback"] = frozen_diagnostics(recordings, motion_guard=True, rate_fallback=True)
        report["synthetic_xyz"] = packet_challenge()
        report["donor_deviation_correction"] = deviation_transfer(recordings)
    files = ("original-replay", "waveform-replay", "winners-overall", "winners-other")
    report["input_sha256"] = {
        f"pilot-{name}.json": hashlib.sha256((args.replay / f"pilot-{name}.json").read_bytes()).hexdigest()
        for name in files
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    np.savez_compressed(
        args.output / "scores.npz",
        scores=values,
        vernier=belt,
        recipes=[json.dumps(key) for key in keys],
        trial=[(t.pilot, t.number) for t in trials],
    )
    np.savez_compressed(
        args.output / "extended.npz",
        scores=extended,
        recipes=[json.dumps(k) for k in extended_keys],
        trial=[(t.pilot, t.number) for t in later],
    )
    print(ext_report["candidates"], "configurations compared on", len(later), "later trials")
    for label in ("frozen_candidate", "motion_guard", "rate_fallback"):
        print(label, report[label]["reserved"])
