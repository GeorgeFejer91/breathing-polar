# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Can a fixed increasing display-height calibration recover the measured breathing waveform?"""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_polar_correlation import balanced
from benchmark_quiet_components import DIRECT, NORMAL, score_direct_variants
from export_control_replay import static_packet_readout
from polar_stage_centers import limit_timing_to_packet, pause_setup_readout
from reconstruct_pilot_feedback import ROOT
from scipy.optimize import isotonic_regression
from threadpoolctl import threadpool_limits

FIVE = "five quantiles"
RETEST = "five quantiles repeated"
AFFINE = "single slope"
GAIN_ONLY = "single slope with original setup midpoint"
STATIC = "latest packet static"
LIMITED = "limited timing"
QUANTILES = (0.1, 0.3, 0.5, 0.7, 0.9)
METHODS = (NORMAL, DIRECT, STATIC, LIMITED, FIVE, RETEST, AFFINE, GAIN_ONLY)


def gain_curve(level, cue, *, affine=False):
    """Anchor a monotone curve on two complete setup cycles. Continue both tails with unit slope."""
    data = np.asarray([level, cue], dtype=float)
    if data.shape != (2, 200) or not np.isfinite(data).all():
        raise ValueError("Expected two complete normal setup breaths at 10 Hz")
    x, y = np.quantile(data.reshape(2, 2, 100), QUANTILES, axis=2).mean(axis=2).T
    gap = np.diff(x)
    if min(gap) <= 1e-10:
        raise ValueError("Setup breaths did not separate the five measured heights")
    if affine:
        slope = float(np.clip(np.ptp(y) / np.ptp(x), 0.5, 2))
        return {"x": [float(x[2])], "y": [float(y[2])], "tail_slope": slope}
    heights = np.r_[0, np.cumsum(gap * np.clip(np.diff(y) / gap, 0.5, 2))]
    return {
        "x": x.tolist(),
        "y": (y[2] + heights - heights[2]).tolist(),
        "tail_slope": 1.0,
    }


def apply_curve(level, fit):
    x, y, slope = np.array(fit["x"]), np.array(fit["y"]), fit["tail_slope"]
    return np.interp(level, x, y) + slope * (level - np.clip(level, x[0], x[-1]))


def fit_normal_breaths(clock, parent, window, *, affine=False):
    """Use only the first two complete breathing cycles of the specified setup bout."""
    _, condition, _, start, end = window
    elapsed = clock - start
    use = (elapsed >= 0) & (elapsed < 20)
    if (
        condition != "normal"
        or end - start < 20
        or not np.allclose(np.diff(elapsed[use]), 0.1, atol=1e-6, rtol=0)
    ):
        raise ValueError("Incomplete 20 s normal/color setup")
    return gain_curve(
        parent[use], 0.5 + 0.25 * np.sin(0.2 * np.pi * elapsed[use]), affine=affine
    )


def monotone_ceiling(level, reference):
    """Highest signed r over nonconstant nondecreasing functions of one scalar readout."""
    x, y = np.asarray(level, dtype=float), np.asarray(reference, dtype=float)
    if x.ndim != 1 or x.shape != y.shape or not np.isfinite([x, y]).all():
        raise ValueError("Expected finite aligned vectors")
    knots, index, weights = np.unique(x, return_inverse=True, return_counts=True)
    if len(knots) < 2 or np.ptp(y) == 0:
        raise ValueError("Correlation requires varying level and reference")
    y = (y - y[0]) - np.mean(y - y[0])
    means = np.bincount(index, weights=y) / weights
    # Equal input levels share one output. Weighted projection onto the ordered
    # cone maximizes signed correlation when the projection is nonconstant.
    iso = isotonic_regression(means, weights=weights).x[index]
    if np.ptp(iso) > np.finfo(float).eps * np.ptp(y) * 8:
        return float(np.corrcoef(iso, y)[0, 1])
    # Every increasing sequence is a nonnegative sum of ascending steps. When all
    # their inner products are nonpositive, the best individual step attains the
    # supremum by the triangle inequality. This retains a possible negative sign.
    count = np.cumsum(weights[::-1])[:-1]
    dot = np.cumsum((means * weights)[::-1])[:-1]
    return float(
        np.max(dot / np.sqrt(count * (len(y) - count) / len(y))) / np.linalg.norm(y)
    )


def report(data, replay):
    setups = {}

    def adapt(t, pilot, waves):
        stage = (
            t.packet,
            t.xyz,
            t.range_setup,
            t.clock,
            t.periods["pre_baseline"],
            t.windows[0][-2],
        )
        parent = waves[NORMAL]
        static = static_packet_readout(stage, pause_setup_readout(*stage), parent)
        out = {**waves, STATIC: static, LIMITED: limit_timing_to_packet(parent, static)}
        normal = [w for w in t.windows if w[1] == "normal"]
        if (
            len(normal) < 3
            or normal[0][-1] > normal[1][-2]
            or normal[1][-1] > normal[2][-2]
        ):
            raise ValueError("Need three ordered normal/color bouts")
        setups[pilot] = {}
        for name, window in (
            (FIVE, normal[1]),
            (RETEST, normal[2]),
            (AFFINE, normal[1]),
        ):
            number, _, _, _, end = window
            fit = fit_normal_breaths(t.clock, parent, window, affine=name == AFFINE)
            out[name] = np.where(t.clock >= end, apply_curve(parent, fit), np.nan)
            setups[pilot][name] = {"trial": number, **fit}
            if name == AFFINE:
                # Isolate gain from the accompanying change in baseline. Preserve
                # the original Polar height at the middle of these setup breaths.
                gain_only = {**fit, "y": fit["x"]}
                out[GAIN_ONLY] = np.where(
                    t.clock >= end, apply_curve(parent, gain_only), np.nan
                )
                setups[pilot][GAIN_ONLY] = {"trial": number, **gain_only}
        return out

    summary, trials, attempts = score_direct_variants(data, replay, METHODS, adapt)
    summary["setups"] = setups
    summary["monotone_bounds"] = {}
    summary["trial_bounds"] = {}
    for name in (STATIC, LIMITED, NORMAL):
        values = np.array(
            [
                monotone_ceiling(
                    attempts[t.pilot, t.number][name][t.score_span],
                    t.references[t.score_span, 1],
                )
                for t in trials
            ]
        )
        summary["trial_bounds"][name] = [
            {"pilot": t.pilot, "trial": t.number, "r": float(v)}
            for t, v in zip(trials, values, strict=True)
        ]
        summary["monotone_bounds"][name] = {}
        for label, pilots in (("pilot_1", (1,)), ("pilot_2", (2,)), ("both", (1, 2))):
            ix = [i for i, t in enumerate(trials) if t.pilot in pilots]
            summary["monotone_bounds"][name][label] = {
                "r": float(balanced(values, trials, ix)),
                "at_090": int(sum(values[ix] >= 0.9)),
                "trials": len(ix),
            }
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
