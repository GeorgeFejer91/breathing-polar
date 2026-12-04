# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Decompose Polar height errors at the original Vernier peaks and troughs on reserved trials."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_paired_breaths import STAGE_COMPARISON
from benchmark_paired_deviations import released_estimates
from benchmark_polar_correlation import ROOT, balanced, load_trials
from benchmark_volitional_feedback import belt_extrema, belt_turn_indices

DIRECT = (
    "vernier_peak",
    "vernier_trough",
    "polar_peak",
    "polar_trough",
    "peak_mae",
    "trough_mae",
)
PAIRS = ("rise", "fall", "combined")


def paired_errors(belt, waves, high, low):
    """Keep the original levels and time order. High and low refer to the belt in either direction."""
    if not len(high) or len(high) != len(low):
        raise ValueError("Expected complete eligible high/low pairs on the trial")
    e_hi = waves[high] - belt[high, None]
    e_lo = waves[low] - belt[low, None]
    midpoint, half = (e_hi + e_lo) / 2, (e_hi - e_lo) / 2
    power = (e_hi**2 + e_lo**2) / 2
    if not np.allclose(power, midpoint**2 + half**2, atol=1e-14, rtol=1e-13):
        raise ValueError(
            "Paired endpoint squared errors must add to midpoint and half-depth powers"
        )
    return np.stack((power, midpoint**2, half**2, midpoint, half), axis=-1).mean(axis=0)


def decompose(values):
    """Take roots and the fraction only after averaging trial mean squares."""
    power, mid_power, half_power, mid_bias, half_bias = values
    if not np.isclose(power, mid_power + half_power, atol=1e-14, rtol=1e-13):
        raise ValueError(
            "Balanced endpoint power does not equal the sum of its components"
        )
    return {
        "endpoint_rmse": np.sqrt(power),
        "midpoint_rmse": np.sqrt(mid_power),
        "half_depth_rmse": np.sqrt(half_power),
        "midpoint_share": mid_power / power if power > 0 else None,
        "signed_midpoint": mid_bias,
        "signed_half_depth": half_bias,
    }


def assess_trial(belt, waves):
    span = np.ptp(np.quantile(belt, [0.05, 0.95]))
    peak, trough = belt_extrema(belt, span)
    if (
        not np.isfinite(belt).all()
        or not np.isfinite(waves).all()
        or not len(peak)
        or not len(trough)
    ):
        raise ValueError(
            "Expected complete comparison samples and detected Vernier turns"
        )
    # These are exactly the two absolute error metrics in extrema_scores (all detected landmarks).
    direct = np.column_stack(
        (
            np.full(waves.shape[1], np.mean(belt[peak])),
            np.full(waves.shape[1], np.mean(belt[trough])),
            np.mean(waves[peak], axis=0),
            np.mean(waves[trough], axis=0),
            np.mean(abs(waves[peak] - belt[peak, None]), axis=0),
            np.mean(abs(waves[trough] - belt[trough, None]), axis=0),
        )
    )
    rise_low, rise_high = belt_turn_indices(belt, trough, peak, 0.10 * span, 1)
    fall_high, fall_low = belt_turn_indices(belt, peak, trough, 0.10 * span, -1)
    pairs = (
        (rise_high, rise_low),
        (fall_high, fall_low),
        (np.r_[rise_high, fall_high], np.r_[rise_low, fall_low]),
    )
    counts = [len(peak), len(trough), len(rise_high), len(fall_high)]
    return (
        direct,
        np.stack([paired_errors(belt, waves, hi, lo) for hi, lo in pairs]),
        counts,
    )


def report(replay):
    trials = [t for t in load_trials(replay) if t.repeat in (5, 6)]
    if len(trials) != 24:
        raise ValueError(
            "Expected the two repetitions of each condition from each wearer"
        )
    waves, labels = released_estimates(replay, trials)
    columns = [labels.index(m) for m in STAGE_COMPARISON]
    observed = [
        assess_trial(
            t.references[t.score_span, 1],
            waves[t.pilot, t.number][t.score_span][:, columns],
        )
        for t in trials
    ]
    raw_direct, raw_paired, raw_counts = (
        np.asarray(field) for field in zip(*observed, strict=True)
    )
    result = {
        "method": "Each trial averages squared errors over the eligible directional pairs. Apply the replay's median across two repeats, then equal condition and wearer weights, before taking the square root or the midpoint fraction. Combined uses both directions within each trial, so adjacent pairs can share a landmark.",
        "groups": {},
    }
    for label, pilots in (("pilot1", (1,)), ("pilot2", (2,)), ("both", (1, 2))):
        idx = [i for i, t in enumerate(trials) if t.pilot in pilots]
        direct, pairs = (
            balanced(raw_direct, trials, idx),
            balanced(raw_paired, trials, idx),
        )
        counts = dict(
            zip(
                ("peaks", "troughs", "rise", "fall"),
                raw_counts[idx].sum(axis=0).tolist(),
                strict=True,
            )
        )
        counts["combined"] = counts["rise"] + counts["fall"]
        result["groups"][label] = {
            "trials": len(idx),
            "counts": counts,
            "methods": {
                m: {
                    "all_turns": dict(zip(DIRECT, direct[j], strict=True)),
                    **{k: decompose(pairs[i, j]) for i, k in enumerate(PAIRS)},
                }
                for j, m in enumerate(STAGE_COMPARISON)
            },
        }
    metadata = json.loads((replay / "pilot-control-scores.json").read_bytes())["scores"]
    for method in STAGE_COMPARISON:
        direct = result["groups"]["both"]["methods"][method]["all_turns"]
        reference = metadata[method]
        # Replay coordinates are rounded to six decimal places after scoring.
        if not np.allclose(
            [direct["peak_mae"], direct["trough_mae"]],
            [
                reference["upper_mae_at_vernier_peak"],
                reference["lower_mae_at_vernier_trough"],
            ],
            rtol=0,
            atol=5.1e-7,
        ):
            raise ValueError(
                f"{method} endpoint MAEs disagree with the published replay aggregate"
            )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    print(json.dumps(report(cli.parse_args().replay), indent=2, allow_nan=False))
