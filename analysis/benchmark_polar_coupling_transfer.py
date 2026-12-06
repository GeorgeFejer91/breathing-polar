# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "matplotlib==3.10.8", "numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5",
#     "scikit-learn==1.8.0", "scipy==1.17.1", "threadpoolctl==3.6.0",
# ]
# ///
"""Test calibration agreement and the hindsight range of a fixed Polar correction."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import METRICS, read_pilots, summarize
from benchmark_packet_coupling import pace_in_pilot_rests
from benchmark_polar_directional_path import (
    HALF_STEP_METHOD,
    branch_fraction,
    coupling_weight,
    fit_path,
    pilot_path_observations,
    rest_coupling,
)
from benchmark_polar_inverse_path import recover_height, simulation
from benchmark_quiet_levels import PRIMARY
from benchmark_volitional_feedback import OUTCOMES
from polar_repeat_setup import HZ
from reconstruct_pilot_feedback import ROOT
from threadpoolctl import threadpool_limits

WIDTH = 0.24
FRACTIONS = np.linspace(-1, 1, 121)
CALIBRATIONS = (
    "pooled rest",
    "repeated setup breaths",
    "both rest halves agree",
    "pooled rest and setup agree",
    "both rest halves and setup agree",
)
MEASURED = (HALF_STEP_METHOD, *CALIBRATIONS)
METHODS = (*MEASURED, *(f"hindsight grid {fraction:+.6f}" for fraction in FRACTIONS))


def agreed_coupling(*values):
    """Use only the correction magnitude supported by every calibration segment."""
    low, high = min(values), max(values)
    if low > 0:
        return low
    if high < 0:
        return high
    return 0.0


def best_columns(correlation):
    """Allow one Vernier-selected coefficient per wearer or per trial in hindsight."""
    return int(np.argmax(correlation.mean(axis=0))), np.argmax(correlation, axis=1)


def setup_values(height, residual, setup, rest, path):
    pooled_rest = rest_coupling(height[rest], residual[rest], path)
    halves = np.array_split(np.arange(rest.start, rest.stop), 2)
    early, late = (rest_coupling(height[w], residual[w], path) for w in halves)
    context = np.column_stack((height[setup], residual[setup])).reshape(2, -1, 2)
    difference = context[1] - context[0]
    typical = np.median(difference.reshape(-1, HZ, 2), axis=1)
    repeats = coupling_weight(*typical.T, path)
    fixed = (
        pooled_rest,
        repeats,
        agreed_coupling(early, late),
        agreed_coupling(pooled_rest, repeats),
        agreed_coupling(early, late, repeats),
    )
    return fixed, (early, late)


def build_levels(streams, timeline, parent, tracker, settings, diagnostics):
    base, height, side, setup, rest = pilot_path_observations(
        streams, timeline, parent, tracker, settings
    )
    branch = branch_fraction(height, WIDTH)
    path = fit_path(height[setup], branch[setup], side[setup], "offset", WIDTH)
    residual = side - path.expected(height, branch)
    fixed, halves = setup_values(height, residual, setup, rest, path)
    limit = min(3.0, 0.75 / path.max_slope()) if path.max_slope() else 3.0
    grid = FRACTIONS * limit
    diagnostics.append(
        {
            "couplings": dict(zip(CALIBRATIONS, fixed, strict=True)),
            "rest_halves": halves,
            "hindsight_grid_limit": limit,
        }
    )
    out = [base]
    ready = np.arange(len(base)) >= setup.stop
    for value in (*fixed, *grid):
        if value == 0:
            out.append(base)
            continue
        delta = recover_height(height, side, path, value) - height
        anchored = delta - np.nanmedian(delta[rest])
        use = ready & np.isfinite(anchored)
        out.append(base + np.where(use, anchored, 0))
    return np.column_stack(out)


def summarize_choices(trials):
    metrics = np.mean(trials, axis=0)
    return {
        **{key: float(metrics[OUTCOMES.index(key)]) for key in METRICS},
        "trials_at_r_0_90": int((trials[:, OUTCOMES.index("r")] >= 0.9).sum()),
    }


def score_hindsight(pilots, diagnostics):
    """Choose replay weights with access to reserved reference data."""
    frozen, per_trial = [], []
    start = len(MEASURED)
    for (paced, rests), audit in zip(pilots, diagnostics, strict=True):
        score = np.array([s[start:] for repeat, s in paced if repeat >= 5])
        if len(score) != 12:
            raise ValueError("Expected twelve reserved trials for each pilot")
        fixed, by_trial = best_columns(score[:, :, OUTCOMES.index("r")])
        quiet = np.concatenate(
            [
                (block["motion"][:, start:] <= PRIMARY)
                & (block["errors"][:, start:] <= PRIMARY)
                for block in rests
                if block["name"] != "9"
            ]
        )
        weights = audit["hindsight_grid_limit"] * FRACTIONS
        audit["hindsight"] = {
            "one_coupling_for_all_reserved_trials": float(weights[fixed]),
            "per_trial_coupling_range": [
                float(weights[by_trial].min()),
                float(weights[by_trial].max()),
            ],
            "quiet_windows": len(quiet),
            "quiet_passes_with_waveform_selected_coupling": int(quiet[:, fixed].sum()),
            "quiet_passes_if_chosen_separately_for_each_window": int(
                quiet.any(axis=1).sum()
            ),
        }
        frozen.append(score[:, fixed])
        per_trial.append(score[np.arange(len(score)), by_trial])
    return {
        "best_fixed_coupling_per_wearer": summarize_choices(np.concatenate(frozen)),
        "best_coupling_per_trial": summarize_choices(np.concatenate(per_trial)),
    }


def report(data, replay):
    diagnostics = []

    def build(streams, timeline, parent, tracker, settings):
        return build_levels(streams, timeline, parent, tracker, settings, diagnostics)

    pilots = read_pilots(
        data, replay, build, chronological=True, fixed_columns=range(len(METHODS))
    )
    earlier, _ = summarize(pilots, True, names=METHODS)
    later, rests = summarize(pilots, False, names=METHODS)
    for index, name in enumerate(MEASURED):
        error = np.concatenate([rest["errors"][:, index] for rest in rests])
        movement = np.concatenate([rest["motion"][:, index] for rest in rests])
        later[name]["quiet_height_and_motion_pass"] = int(
            ((error <= PRIMARY) & (movement <= PRIMARY)).sum()
        )
        later[name]["uncued_pace"] = pace_in_pilot_rests(rests, index)
    trials = np.asarray(
        [s for paced, _ in pilots for repeat, s in paced if repeat >= 5]
    )
    for name, column in zip(
        MEASURED, trials[:, : len(MEASURED)].transpose(1, 0, 2), strict=True
    ):
        later[name]["trials_at_r_0_90"] = int(
            (column[:, OUTCOMES.index("r")] >= 0.9).sum()
        )
    hindsight = score_hindsight(pilots, diagnostics)
    cases = (
        ("agreement around true coupling", 1, agreed_coupling(0.35, 0.65), 0),
        ("agreement above true coupling", 1, agreed_coupling(0.65, 0.80), 0),
        ("conflicting calibration signs", 1, agreed_coupling(-0.35, 0.65), 0),
    )
    outcomes = simulation(cases)
    return {
        "development_trials": sum(
            repeat < 5 for paced, _ in pilots for repeat, _ in paced
        ),
        "reserved_trials": len(trials),
        "earlier": {name: earlier[name] for name in MEASURED},
        "reserved": {name: later[name] for name in MEASURED},
        "calibration_by_pilot": diagnostics,
        "hindsight_coupling_values_per_wearer": len(FRACTIONS),
        "hindsight": hindsight,
        "simulation": {name: outcomes[name] for name, *_ in cases},
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
