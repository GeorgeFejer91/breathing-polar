# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Fit one timing strength from a wearer's Polar setup and audit its limits against Vernier."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_polar_correlation import balanced
from benchmark_quiet_components import DIRECT, NORMAL, score_direct_variants
from reconstruct_pilot_feedback import ROOT
from threadpoolctl import threadpool_limits

PRIMARY = "timing strength from second normal trial"
RETEST = "timing strength from third normal trial"
METHODS = (NORMAL, DIRECT, PRIMARY, RETEST)


def fit_strength(direct, timing, cue):
    """Choose one gain from two complete 10 s setup breaths. Center each only for fitting."""
    data = np.asarray([direct, timing, cue], dtype=float)
    if data.shape != (3, 200) or not np.isfinite(data).all():
        raise ValueError("Expected two complete 10 Hz setup breaths")
    cycles = data.reshape(3, 2, 100)
    d, t, y = cycles - cycles.mean(axis=2, keepdims=True)
    power = np.sum(t * t, axis=1)
    cross = np.sum(t * (y - d), axis=1)

    def gain(xy, xx):
        return float(np.clip(xy / xx, 0, 1)) if xx > 1e-14 else 1.0

    return {
        "strength": gain(cross.sum(), power.sum()),
        "by_breath": [gain(xy, xx) for xy, xx in zip(cross, power, strict=True)],
    }


def best_correlations(direct, timing, belt):
    """Supremum of signed Pearson r for D+aT, first on [0,1] and then on the real line."""
    data = np.asarray([direct, timing, belt], dtype=float)
    if data.ndim != 2 or data.shape[1] < 2 or not np.isfinite(data).all():
        raise ValueError("Need aligned finite level, timing and belt samples")
    shifted = data - data[:, :1]
    d, t, y = shifted - shifted.mean(axis=1, keepdims=True)
    if np.linalg.norm(y) == 0:
        raise ValueError("A constant belt has no defined correlation")
    y = y / np.linalg.norm(y)

    def corr_at(a):
        # A positive rescaling preserves signed r and avoids overflow for large optima.
        wave = d + a * t if abs(a) <= 1 else d / abs(a) + np.sign(a) * t
        norm = np.linalg.norm(wave)
        return np.clip(y @ wave / norm, -1, 1) if norm > 0 else -np.inf

    yd, yt = y @ d, y @ t
    cross = d @ t
    # The derivative numerator of r(a) is linear, so there is at most one stationary point.
    denominator = yd * (t @ t) - yt * cross
    bounded = max(corr_at(0), corr_at(1))
    unrestricted = bounded
    if denominator != 0:
        optimum = (yt * (d @ d) - yd * cross) / denominator
        if np.isfinite(optimum):
            candidate = corr_at(optimum)
            if 0 <= optimum <= 1:
                bounded = max(bounded, candidate)
            unrestricted = max(unrestricted, candidate)
    if not np.isfinite(bounded):
        raise ValueError("Constant estimates have no defined correlation")
    if np.linalg.norm(t) > 0:
        # The two limits as a tends to positive and negative infinity have opposite signs.
        unrestricted = max(unrestricted, min(1.0, abs(yt) / np.linalg.norm(t)))
    return float(bounded), float(unrestricted)


def setup_variants(timeline, waves):
    """Freeze gains at two disjoint setups. Each derived stream begins after its own setup."""
    normal = [w for w in timeline.windows if w[1] == "normal"]
    if len(normal) < 3 or not (
        normal[0][-1] <= normal[1][-2] < normal[1][-1] <= normal[2][-2]
    ):
        raise ValueError("Expected three ordered normal/color trials")
    direct = waves[DIRECT]
    timing = waves[NORMAL] - direct
    setup = {}
    result = dict(waves)
    for name, window in zip((PRIMARY, RETEST), normal[1:3], strict=True):
        number, _, _, start, end = window
        elapsed = timeline.clock - start
        samples = (elapsed >= 0) & (elapsed < 20)
        if end - start < 20 or not np.allclose(
            np.diff(elapsed[samples]), 0.1, atol=1e-6, rtol=0
        ):
            raise ValueError("Setup requires twenty continuous seconds")
        cue = 0.5 + 0.25 * np.sin(0.2 * np.pi * elapsed[samples])
        fit = fit_strength(direct[samples], timing[samples], cue)
        setup[name] = {"trial": number, **fit}
        result[name] = np.where(
            timeline.clock >= end, direct + fit["strength"] * timing, np.nan
        )
    return result, setup


def report(data, replay):
    setups = {}

    def adapt(timeline, pilot, waves):
        result, setups[pilot] = setup_variants(timeline, waves)
        return result

    results, trials, attempts = score_direct_variants(data, replay, METHODS, adapt)
    bounds = []
    for tr in trials:
        waves = attempts[tr.pilot, tr.number]
        score = tr.score_span
        if not all(np.isfinite(waves[name][score]).all() for name in METHODS):
            raise ValueError("Reserved comparison requires every tracker after setup")
        d = waves[DIRECT][score]
        bounds.append(
            best_correlations(d, waves[NORMAL][score] - d, tr.references[score, 1])
        )
    values = np.asarray(bounds)
    results["setups"] = setups
    results["hindsight"] = {}
    for label, pilots in (("pilot_1", (1,)), ("pilot_2", (2,)), ("both", (1, 2))):
        ix = [i for i, t in enumerate(trials) if t.pilot in pilots]
        corr = balanced(values, trials, ix)
        results["hindsight"][label] = {
            name: {
                "r": float(corr[j]),
                "at_090": int(sum(values[ix, j] >= 0.9)),
                "trials": len(ix),
            }
            for j, name in enumerate(("bounded", "unrestricted"))
        }
    results["hindsight_trials"] = [
        {"pilot": t.pilot, "trial": t.number, "bounded": a, "unrestricted": b}
        for t, (a, b) in zip(trials, bounds, strict=True)
    ]
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
