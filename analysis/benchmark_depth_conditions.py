# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare measured breathing excursions across the deep, normal and shallow pilot trials."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_cue_control import METHODS, MIN_TICKS
from benchmark_paired_breaths import difference_scores
from benchmark_paired_deviations import CYCLE_MS, DEPTH_FLOOR, released_estimates
from benchmark_polar_correlation import ROOT, load_trials

CONDITIONS = ("deep", "normal", "shallow")


def cycle_excursions(time_ms, values):
    """Keep simultaneous finite ticks. Each column keeps its own fixed setup scale."""
    valid = np.isfinite(values).all(axis=1)
    depths = np.full((4, values.shape[1]), np.nan)
    for cycle in range(4):
        use = (time_ms // CYCLE_MS == cycle) & valid
        if use.sum() < MIN_TICKS or not np.all(np.diff(time_ms[use]) == 100):
            continue
        low, high = np.quantile(values[use], (0.1, 0.9), axis=0)
        depths[cycle] = high - low
    return depths


def compare_conditions(cycles):
    """Take trial medians over the same cue-cycle numbers in all three trials."""
    bank = np.stack([cycles[c] for c in CONDITIONS])
    common = np.isfinite(bank).all(axis=(0, 2))
    if common.sum() < 3:
        raise ValueError("At least three comparable ten-second slots are required")
    depth = np.median(bank[:, common], axis=1)
    return common, depth


def report(replay):
    available_trials = load_trials(replay)
    trials = [t for t in available_trials if t.repeat in (5, 6)]
    probes = [
        t
        for t in available_trials
        if t.repeat == 1 and t.condition in ("deep_no_feedback", "shallow_no_feedback")
    ]
    waves, labels = released_estimates(replay, [*trials, *probes])
    indices = [labels.index(m) for m in METHODS]
    names = ("Vernier", *METHODS)
    groups = {}
    for trial in trials:
        feedback = "gray" if trial.condition.endswith("_no_feedback") else "color"
        condition = trial.condition.removesuffix("_no_feedback")
        key = (trial.pilot, trial.repeat, feedback)
        by_condition = groups.setdefault(key, {})
        if condition in by_condition:
            raise ValueError("Duplicate condition in a pilot, repetition and display")
        region = trial.score_span
        values = np.column_stack(
            (trial.references[:, 1], waves[trial.pilot, trial.number][:, indices])
        )
        by_condition[condition] = cycle_excursions(
            trial.elapsed_ms[region], values[region]
        )
    if len(groups) != 8 or any(set(g) != set(CONDITIONS) for g in groups.values()):
        raise ValueError("Expected 24 reserved trials in eight complete triplets")
    rows = []
    for (pilot, repeat, display), cycles in sorted(groups.items()):
        available, depth = compare_conditions(cycles)
        rows.append(
            {
                "pilot": pilot,
                "repeat": repeat,
                "display": display,
                "common_slots": np.flatnonzero(available).tolist(),
                "depth": {
                    key: dict(zip(CONDITIONS, col.tolist(), strict=True))
                    for key, col in zip(names, depth.T, strict=True)
                },
                "deep_minus_shallow": dict(
                    zip(names, (depth[0] - depth[2]).tolist(), strict=True)
                ),
            }
        )

    def summary(group):
        differences = np.array(
            [[r["deep_minus_shallow"][k] for k in names] for r in group]
        )
        return {
            key: difference_scores(differences[:, 0], col, DEPTH_FLOOR, DEPTH_FLOOR)
            for key, col in zip(METHODS, differences.T[1:], strict=True)
        }

    checks = []
    for pilot in (1, 2):
        early = {t.condition: t for t in probes if t.pilot == pilot}
        if len(early) != 2 or max(t.number for t in early.values()) >= min(
            t.number for t in trials if t.pilot == pilot
        ):
            raise ValueError("Both early depth checks must precede all reserved trials")
        probe_depth = {}
        for condition, trial in early.items():
            idx = trial.score_span
            levels = np.column_stack(
                (
                    trial.references[:, 1],
                    waves[pilot, trial.number][
                        :, labels.index("control_projection_matched")
                    ],
                )
            )
            slots = cycle_excursions(trial.elapsed_ms[idx], levels[idx])[:2]
            if not np.isfinite(slots).all():
                raise ValueError("Incomplete first two cycles of the early depth check")
            probe_depth[condition] = np.median(slots, axis=0)
        change = probe_depth["deep_no_feedback"] - probe_depth["shallow_no_feedback"]
        checks.append(
            {
                "pilot": pilot,
                "trial_numbers": {c: t.number for c, t in early.items()},
                "vernier_change": float(change[0]),
                "matched_timing_change": float(change[1]),
            }
        )
    return {
        "minimum_change": DEPTH_FLOOR,
        "groups": rows,
        "methods": summary(rows),
        "by_pilot": {
            f"pilot{p}": summary([r for r in rows if r["pilot"] == p]) for p in (1, 2)
        },
        "earlier_gray_check": checks,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    print(json.dumps(report(cli.parse_args().replay), indent=2, allow_nan=False))
