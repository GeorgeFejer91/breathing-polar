# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Estimate a frozen timing correction from movement shared across two Polar setup breaths."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_curved_setup import block_changes, summarize
from benchmark_motion_agreement import METRICS, paced_scores
from benchmark_paired_deviations import evaluate
from benchmark_pilot_baselines import measure, prepare_baselines
from benchmark_polar_correlation import load_trials
from benchmark_quiet_levels import PRIMARY, TICKS, group_quiet, level_windows
from benchmark_rest_breaks import rest_breaks
from benchmark_uncued_breaths import score as score_uncued
from polar_repeat_setup import (
    DELAYS,
    HZ,
    MATCHED_TIMING,
    RepeatSetupTracker,
    two_cycle_scale,
)
from polar_stage_centers import StageCenterTracker, components
from reconstruct_pilot_feedback import ROOT, read_recording
from threadpoolctl import threadpool_limits

PARENT = "rest-adjusted tilt, paced midpoint"
POOL = "ordinary fit on matched phases"
WEIGHTED = "fourfold disagreement penalty"
IV = "regularized cross-breath instrument"
METHODS = (MATCHED_TIMING, PARENT, POOL, WEIGHTED, IV)


def timing_coefficients(history, residual):
    """Fit the same 80 phases per breath. Residual is the setup cue minus measured static tilt."""
    cycle = 10 * HZ
    if history.shape != (2 * cycle, 2 * len(DELAYS)) or residual.shape != (2 * cycle,):
        raise ValueError(
            "Expected 200 setup ticks and one two-coordinate difference per lag"
        )
    if not np.isfinite(history).all() or not np.isfinite(residual).all():
        raise ValueError("Both setup breaths require continuous data")

    def contrasts(values):
        breaths = values.reshape((2, cycle) + values.shape[1:])[:, max(DELAYS) :]
        first, second = breaths - breaths.mean(axis=1, keepdims=True)
        return (first + second) / 2, (first - second) / 2

    shared, difference = contrasts(history)
    y_shared, y_difference = contrasts(residual)
    common = shared.T @ shared
    discordant = difference.T @ difference
    rhs = shared.T @ y_shared
    delta = difference.T @ y_difference
    ridge = max(1e-10, 0.03 * np.trace(common + discordant))
    penalty = ridge * np.eye(len(common))
    # Symmetric opposite-breath cross-products can have negative or weak directions.
    # Tikhonov damping bounds their influence without assuming a positive Gram matrix.
    values, vectors = np.linalg.eigh(common - discordant)
    inverse = values / (values**2 + ridge**2)
    return {
        POOL: np.linalg.solve(common + discordant + penalty, rhs + delta),
        WEIGHTED: np.linalg.solve(common + 4 * discordant + penalty, rhs + 4 * delta),
        IV: vectors @ (inverse * (vectors.T @ (rhs - delta))),
    }


def timing_readouts(packet, xyz, range_setup, clock, rest_period, cue_start):
    """Fit before tracking; subsequent outputs use only measured tilt and its past differences."""
    inputs = packet, xyz, range_setup, clock
    stage = StageCenterTracker.fit(*inputs, rest_period, cue_start)
    points, history = components(stage, packet, xyz, clock)
    direct = points @ stage.direction
    cued = (clock >= cue_start) & (clock < cue_start + 20)
    expected = 0.25 * np.sin(2 * np.pi * 0.1 * (clock[cued] - cue_start))
    fits = timing_coefficients(history[cued], expected - direct[cued])

    def level(raw, gain, midpoint):
        if gain is None:
            return np.full_like(raw, np.nan)
        return np.where(clock >= cue_start + 20, 0.5 + gain * (raw - midpoint), np.nan)

    matched = RepeatSetupTracker.fit(*inputs, cue_start, projection_matched=True)
    prior = matched.projection_matched_parameters()
    raw = points @ [1, prior["sideways_weight"]] + history @ prior["coefficients"]
    waves = {
        MATCHED_TIMING: level(raw, prior["gain"], prior["center"]),
        PARENT: level(
            direct + history @ stage.coefficients, stage.gain, stage.cue_center
        ),
    }
    for name, coefficients in fits.items():
        raw = direct + history @ coefficients
        gain, midpoint = two_cycle_scale(raw[cued], expected)
        waves[name] = level(raw, gain, midpoint)
    return waves


def benchmark(
    data, replay, readouts=timing_readouts, methods=METHODS, *, metrics=METRICS
):
    def timeline_waves(tl, pilot):
        return readouts(
            tl.packet,
            tl.xyz,
            tl.range_setup,
            tl.clock,
            tl.periods["pre_baseline"],
            tl.windows[0][-2],
        )

    return score_timelines(data, replay, timeline_waves, methods, metrics=metrics)


def score_timelines(
    data, replay, timeline_waves, methods, *, metrics, reserved_only=False
):
    """Score frozen readouts on the original paced repetitions, uncued breaks and final rest."""
    trials = load_trials(replay)
    splits = {"development": (3, 4), "reserved": (5, 6)}
    parts = {k: [t for t in trials if t.repeat in reps] for k, reps in splits.items()}
    files = sorted(data.glob("*/metadata.json"))
    if len(files) != 2 or any(len(part) != 24 for part in parts.values()):
        raise ValueError("Expected 24 trials in each split across two pilot recordings")
    windows = {split: {} for split in splits}
    changes = {split: [] for split in splits}
    attempts, final_rest, free_pace = {}, {}, {}
    for pilot, file in enumerate(files, 1):
        streams = read_recording(file.parent)
        tl, belt = prepare_baselines(streams)
        waves = timeline_waves(tl, pilot)
        for n, ix in tl.trial_indices(
            t for t in trials if t.pilot == pilot and t.repeat >= 3
        ).items():
            attempts[pilot, n] = {name: wave[ix] for name, wave in waves.items()}
        breaks = rest_breaks(*streams["markers"][:2], tl.windows, streams["stim"][0])
        periods = [(n, a, b) for n, a, b, _ in breaks]
        bank = np.column_stack([waves[k] for k in methods])
        for marker, start, end in [*periods, ("final", *tl.periods["post_baseline"])]:
            use = (tl.clock >= start) & (tl.clock < end)
            split = "development" if marker == 9 else "reserved"
            changes[split].extend(
                block_changes(
                    pilot,
                    marker,
                    start,
                    end,
                    tl.clock,
                    belt,
                    bank,
                    streams["Respiration"][0],
                    tl.packet,
                )
            )
            for name, wave in waves.items():
                rows = level_windows(
                    str(marker),
                    end - start,
                    tl.clock[use] - start,
                    belt[use],
                    wave[use],
                    streams["Respiration"][0] - start,
                    tl.packet - start,
                    TICKS,
                )
                windows[split].setdefault((pilot, name), []).extend(rows)
            if marker == "final":
                _, scores = measure(belt[use], bank[use])
                final_rest[pilot] = {
                    name: row["r"] for name, row in zip(methods, scores, strict=True)
                }
                free_pace[pilot] = {
                    name: score_uncued(
                        tl.clock[use] - start, belt[use], waves[name][use]
                    )["pace_changes"]
                    for name in methods
                }

    banks = {
        key: np.column_stack([waves[k] for k in methods])
        for key, waves in attempts.items()
    }
    report = {"final_rest_r": final_rest, "final_pace_changes": free_pace}
    for split, subset in parts.items():
        if reserved_only and split == "development":
            # A later setup may overlap repetitions 3 and 4. Keep all post-setup
            # quiet windows and leave those paced comparisons unscored.
            continue
        pairs = evaluate(subset, banks, methods, splits[split])
        quiet = {}
        for label, pilots in (("1", (1,)), ("2", (2,)), ("both", (1, 2))):
            quiet[label] = {
                name: group_quiet(
                    [r for p in pilots for r in windows[split][p, name]], PRIMARY
                )["low"]
                for name in methods
            }
        report[split] = {
            "repeats": splits[split],
            "ticks": sum(len(t.elapsed_ms[t.score_span]) for t in subset),
            "paced": paced_scores(subset, attempts, methods, metrics=metrics),
            "uncued_changes": summarize(changes[split], methods)["changes"],
            "same_cue": {k: pairs[k] for k in ("balanced", "pilots")},
            "low_quiet": quiet,
        }
    if reserved_only:
        report["all_low_quiet"] = {
            name: group_quiet(
                [r for s in splits for p in (1, 2) for r in windows[s][p, name]],
                PRIMARY,
            )["low"]
            for name in methods
        }
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(benchmark(args.data, args.replay), indent=2, allow_nan=False))
