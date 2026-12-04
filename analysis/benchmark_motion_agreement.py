# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Shrink only the frozen matched timing correction when successive tilt movements disagree."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_pilot_baselines import prepare_baselines
from benchmark_polar_correlation import balanced, load_trials
from benchmark_polar_only import packet_grid, spans
from benchmark_quiet_levels import LOW, PRIMARY, TICKS, level_windows
from benchmark_rest_breaks import rest_breaks
from benchmark_uncued_breaths import event_scores, robust_span, segments, turns
from benchmark_volitional_feedback import OUTCOMES, vernier_scores
from polar_repeat_setup import MATCHED_TIMING, RepeatSetupTracker, output_level
from reconstruct_pilot_feedback import ROOT, read_recording
from threadpoolctl import threadpool_limits

STATIC = "same fit, static"
SETTINGS = {
    f"{lag / 10:.1f} s, floor {floor:g}": (lag, floor)
    for lag in (3, 5)
    for floor in (0.0, 0.5)
}
RISE, FALL = "depth_ratio_at_vernier_turns", "return_ratio_at_vernier_turns"
METRICS = ("r", "plv", RISE, FALL, "level_rmse")


def agreement(points, lag):
    """Compare disjoint time increments of the same filtered tilt; gaps restart history."""
    weight = np.zeros(len(points))
    for section in spans(np.isfinite(points).all(axis=1)):
        observed = points[section]
        if len(observed) <= 2 * lag:
            continue
        prior = observed[lag:-lag] - observed[: -2 * lag]
        latest = observed[2 * lag :] - observed[lag:-lag]
        aligned = np.maximum(0, (prior * latest).sum(axis=1))
        energy = (prior**2 + latest**2).sum(axis=1)
        weight[section.start + 2 * lag : section.stop] = 2 * aligned / (energy + 1e-12)
    return weight


def readouts(packet, xyz, setup, clock, start):
    tracker = RepeatSetupTracker.fit(
        packet, xyz, setup, clock, start, projection_matched=True
    )
    p = tracker.projection_matched_parameters()
    if p["gain"] is None or p["gain"] <= 0:
        raise ValueError("A resolved positive Polar setup gain is required")
    grid, fresh, _ = packet_grid(packet, xyz, clock)
    points = np.full((len(clock), 2), np.nan)
    full = np.full(len(clock), np.nan)
    for i in np.flatnonzero(clock >= start + 20):
        points[i], _ = tracker.step_components(grid[i] if fresh[i] else None)
        full[i] = tracker.projection_matched_level()
    static = output_level(points, 0, p["sideways_weight"], p["gain"], p["center"])
    out = {MATCHED_TIMING: full, STATIC: static}
    for name, (lag, floor) in SETTINGS.items():
        scale = floor + (1 - floor) * agreement(points, lag)
        out[name] = static + scale * (full - static)
    return out


def paced_scores(trials, attempts, methods, *, metrics=METRICS):
    values = []
    for trial in trials:
        estimates = attempts[trial.pilot, trial.number]
        bank = np.column_stack([estimates[name] for name in methods])[trial.score_span]
        if not np.isfinite(bank).all():
            raise ValueError(
                "Unexpected missing Polar samples on the common trial span"
            )
        values.append(vernier_scores(trial.references[trial.score_span, 1], bank))
    out = {}
    for key, pilots in (("balanced", (1, 2)), ("1", (1,)), ("2", (2,))):
        indices = [i for i, t in enumerate(trials) if t.pilot in pilots]
        scores = balanced(np.asarray(values), trials, indices)
        out[key] = {
            "trials": len(indices),
            "methods": {
                name: {k: row[OUTCOMES.index(k)] for k in metrics}
                for name, row in zip(methods, scores, strict=True)
            },
        }
    return out


def quiet_summary(windows, methods):
    def summarize(rows):
        covered = [r for r in rows if np.isfinite(r.mae)]
        return {
            "belt": len(rows),
            "paired": len(covered),
            "quiet": sum(bool(r.polar_motion <= PRIMARY) for r in covered),
            "median_polar_motion": float(np.median([r.polar_motion for r in covered]))
            if covered
            else None,
        }

    out = {}
    for name in methods:
        groups = {}
        for pilot in (1, 2, "both"):
            quiet = [
                row
                for p, rows in windows[name]
                if pilot in (p, "both")
                for row in rows
                if row.belt_motion <= PRIMARY
            ]
            groups[pilot] = {
                "all": summarize(quiet),
                "low": summarize([row for row in quiet if row.belt_level <= LOW]),
            }
        out[name] = groups
    return out


def select(development, quiet):
    """Check paced losses first, then quiet count, median motion, and paced r."""
    baseline = development[MATCHED_TIMING]
    ranks = {}
    for name in SETTINGS:
        s = development[name]
        losses = [((baseline[k] - s[k]) / 0.02) for k in ("r", "plv")]
        losses += [(abs(1 - s[k]) - abs(1 - baseline[k])) / 0.10 for k in (RISE, FALL)]
        losses.append((s["level_rmse"] - baseline["level_rmse"]) / 0.05)
        excess = sum(max(0.0, v - 1) for v in losses)
        q = quiet[name]["both"]["all"]
        motion = q["median_polar_motion"]
        ranks[name] = (
            excess,
            -q["quiet"],
            motion if motion is not None else np.inf,
            -s["r"],
        )
    chosen = min(ranks, key=ranks.get)
    return {
        "candidate": chosen,
        "eligible": ranks[chosen][0] == 0,
        "normalized_excess": {name: v[0] for name, v in ranks.items()},
    }


def excursions(time, belt, polar):
    """All covered complete belt cycles; require three independently matched turns for own depth."""
    fb, fp = np.isfinite(belt), np.isfinite(polar)
    common = segments(time, fb & fp)
    highs, lows, ref = turns(
        belt, segments(time, fb), 0.10 * robust_span(belt, fb), 0.15, 1.5
    )
    ph, pl, out = turns(
        polar, segments(time, fp), 0.10 * robust_span(polar, fp), 0.15, 1.5
    )
    peaks, hp = event_scores(highs, ph, time, common, 1.0)
    troughs, lp = event_scores(lows, pl, time, common, 1.0)
    complete = set(map(tuple, out))
    rows = []
    for a, b, c in ref:
        if not any(s.start <= a and c < s.stop for s in common):
            continue
        x, y, z = troughs.get(a), peaks.get(b), troughs.get(c)
        matched = (x, y, z) in complete
        for label, base, mapped in (("rise", a, x), ("fall", c, z)):
            depth = belt[b] - belt[base]
            if depth >= 0.10:
                band = (
                    "small" if depth < 0.30 else "medium" if depth < 0.60 else "large"
                )
                rows.append(
                    (
                        label,
                        band,
                        (polar[b] - polar[base]) / depth,
                        (polar[y] - polar[mapped]) / depth if matched else None,
                    )
                )
    return rows, np.asarray(
        [
            hp["belt"] + lp["belt"],
            hp["polar"] + lp["polar"],
            hp["matched"] + lp["matched"],
            len(ref),
            len(out),
        ]
    )


def excursion_summary(blocks, methods):
    out = {}
    for name in methods:
        by_pilot, counts = [], []
        for pilot, time, belt, waves in blocks:
            observations, count = excursions(time, belt, waves[name])
            by_pilot.extend((pilot, *row) for row in observations)
            counts.append((pilot, count))
        out[name] = {}
        for pilot in (1, 2, "both"):
            rows = [r for p, *r in by_pilot if pilot in (p, "both")]
            tally = np.sum([n for p, n in counts if pilot in (p, "both")], axis=0)
            result = dict(
                zip(
                    (
                        "belt_turns",
                        "polar_turns",
                        "matched_turns",
                        "belt_cycles",
                        "polar_cycles",
                    ),
                    map(int, tally),
                    strict=True,
                )
            )
            for direction in ("rise", "fall", "combined"):
                result[direction] = {}
                for band in ("small", "medium", "large"):
                    samples = [
                        (fixed, own)
                        for d, g, fixed, own in rows
                        if g == band and direction in (d, "combined")
                    ]
                    independent = [own for _, own in samples if own is not None]
                    result[direction][band] = {
                        "belt": len(samples),
                        "same_sign_at_belt_turns": sum(bool(x > 0) for x, _ in samples),
                        "gain_at_belt_turns": float(np.median([x for x, _ in samples]))
                        if samples
                        else None,
                        "matched": len(independent),
                        "same_sign_at_own_turns": sum(bool(x > 0) for x in independent),
                        "gain_at_own_turns": float(np.median(independent))
                        if independent
                        else None,
                    }
            out[name][pilot] = result
    return out


def report(data, replay):
    files = sorted(data.glob("*/metadata.json"))
    trials = load_trials(replay)
    methods = [MATCHED_TIMING, STATIC, *SETTINGS]
    attempts, breaks = {}, {"development": [], "reserved": []}
    windows = {key: {name: [] for name in methods} for key in breaks}
    for pilot, file in enumerate(files, 1):
        s = read_recording(file.parent)
        t, belt = prepare_baselines(s)
        waves = readouts(t.packet, t.xyz, t.range_setup, t.clock, t.windows[0][-2])
        indices = t.trial_indices(trial for trial in trials if trial.pilot == pilot)
        for num, ix in indices.items():
            attempts[pilot, num] = {name: wave[ix] for name, wave in waves.items()}
        blocks = [
            (after, a, b)
            for after, a, b, _ in rest_breaks(
                *s["markers"][:2], t.windows, s["stim"][0]
            )
        ]
        for after, a, b in [*blocks, ("final", *t.periods["post_baseline"])]:
            split = "development" if after == 9 else "reserved"
            mask = (t.clock >= a) & (t.clock < b)
            time, belt_block = t.clock[mask] - a, belt[mask]
            subset = {name: wave[mask] for name, wave in waves.items()}
            breaks[split].append((pilot, time, belt_block, subset))
            for name, wave in subset.items():
                rows = level_windows(
                    str(after),
                    b - a,
                    time,
                    belt_block,
                    wave,
                    s["Respiration"][0] - a,
                    t.packet - a,
                    TICKS,
                )
                windows[split][name].append((pilot, rows))
    dev = [t for t in trials if t.repeat <= 4]
    reserved = [t for t in trials if t.repeat in (5, 6)]
    if len(files) != 2 or (len(dev), len(reserved)) != (46, 24):
        raise ValueError(
            "Expected 46 development and 24 reserved trials from the two pilots"
        )
    paced = paced_scores(dev, attempts, methods)
    quiet = quiet_summary(windows["development"], methods)
    choice = select(paced["balanced"]["methods"], quiet)
    compared = [MATCHED_TIMING, STATIC, choice["candidate"]]
    return {
        "development": {"paced": paced, "quiet": quiet},
        "selection": choice,
        "reserved": {
            "paced": paced_scores(reserved, attempts, compared),
            "quiet": quiet_summary(windows["reserved"], compared),
            "uncued_excursions": excursion_summary(breaks["reserved"], compared),
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
