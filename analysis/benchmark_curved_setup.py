# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Fit a Polar-only curved sideways correction and score changes in marked, uncued rest."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_motion_agreement import FALL, RISE, paced_scores
from benchmark_pilot_baselines import prepare_baselines
from benchmark_polar_correlation import load_trials
from benchmark_quiet_levels import LOW, PRIMARY, TICKS, level_windows
from benchmark_rest_breaks import rest_breaks
from polar_gravity_correction import remove_direction
from polar_repeat_setup import (
    DELAYS,
    MATCHED_TIMING,
    RepeatSetupTracker,
    corrections,
    lag_deltas,
    smooth_rows,
    two_cycle_scale,
    unit,
)
from polar_stage_centers import StageCenterTracker, components, covariance
from reconstruct_pilot_feedback import ROOT, read_recording
from scipy.optimize import lsq_linear
from threadpoolctl import threadpool_limits

BASE = (MATCHED_TIMING, "stage range", "stage cue")
RECIPES = tuple(product((1, 2), (0.10, 1.0)))
ORIGINS = ("range", "cue")


def name(knots, penalty, origin):
    return f"{knots} hinges, bend {penalty:g}, {origin} midpoint"


def sideways_basis(y, knots):
    """Each slope acts in one region. The outer two regions extend without a limit."""
    hinges = np.maximum(y[:, None] - np.asarray(knots), 0)
    return np.column_stack((y, hinges)) - np.column_stack((hinges, np.zeros(len(y))))


def fit_slopes(cue_points, centers, knots, bend):
    first, second = np.split(cue_points, 2)
    repeat = np.column_stack(
        (
            second[:, 0] - first[:, 0],
            sideways_basis(second[:, 1], knots) - sideways_basis(first[:, 1], knots),
        )
    )
    stages = np.column_stack((centers[:, 0], sideways_basis(centers[:, 1], knots)))
    # Equal weight for between-stage positions and between-cycle matched phases.
    design = np.vstack(
        [(v - np.median(v, axis=0)) / np.sqrt(2 * len(v)) for v in (repeat, stages)]
    )
    scatter = (covariance(second - first) + covariance(centers)) / 2
    scale = max(1e-10, np.trace(scatter))
    count = len(knots) + 1
    penalty = np.vstack(
        (
            np.sqrt(0.03 * scale) * np.ones(count) / count,
            np.sqrt(bend * scale) * np.diff(np.eye(count), axis=0),
        )
    )
    return lsq_linear(
        np.vstack((design[:, 1:], penalty)),
        np.r_[-design[:, 0], np.zeros(len(penalty))],
        bounds=(-3.0, 3.0),
    ).x


def readouts(packet, xyz, anchors, clock, rest, start, recipes=RECIPES):
    """Only setup data fit the axis and curve. The clock thereafter picks the latest fresh packet."""
    stage = StageCenterTracker.fit(packet, xyz, anchors, clock, rest, start)
    points, history = components(stage, packet, xyz, clock)
    matched = RepeatSetupTracker.fit(
        packet, xyz, anchors, clock, start, projection_matched=True
    )
    p = matched.projection_matched_parameters()
    if p["gain"] is None or stage.gain is None:
        raise ValueError(
            "The setup must resolve a positive gain on the required comparisons"
        )
    direct = points[:, 0] + p["sideways_weight"] * points[:, 1]
    waves = {
        MATCHED_TIMING: 0.5
        + p["gain"] * (direct + history @ p["coefficients"] - p["center"])
    }
    original = points @ stage.direction + history @ stage.coefficients
    waves["stage range"] = 0.5 + stage.gain * (original - stage.range_center)
    waves["stage cue"] = 0.5 + stage.gain * (original - stage.cue_center)
    range_xyz = smooth_rows(remove_direction(anchors, stage.axis, stage.radius, 1))
    range_points = (unit(range_xyz) @ stage.tangent - stage.center) / stage.scale
    cued = (clock >= start) & (clock < start + 20)
    target = 0.25 * np.sin(2 * np.pi * 0.1 * (clock[cued] - start))
    setup = [
        range_points,
        points[(clock >= rest[0]) & (clock < rest[1])][:1800],
        points[cued],
    ]
    sideways = np.concatenate([v[:, 1] for v in setup])
    weights = np.concatenate([np.full(len(v), 1 / len(v)) for v in setup])
    settled = slice(max(DELAYS), None)
    parameters = {}
    for k, bend in recipes:
        knots = np.quantile(
            sideways,
            np.arange(1, k + 1) / (k + 1),
            weights=weights,
            method="inverted_cdf",
        )
        slopes = fit_slopes(points[cued], stage.stage_centers, knots, bend)
        direct = points[:, 0] + sideways_basis(points[:, 1], knots) @ slopes
        taps = corrections(
            history[cued][settled], target[settled], direct[cued][settled], 0.03
        )
        dynamic = direct + history @ taps
        gain, midpoint = two_cycle_scale(dynamic[cued], target)
        if gain is None:
            raise ValueError("The curved setup must resolve positive gain")
        range_values = (
            range_points[:, 0] + sideways_basis(range_points[:, 1], knots) @ slopes
        )
        range_center = np.mean(
            np.quantile(range_values + lag_deltas(range_points) @ taps, (0.05, 0.95))
        )
        for origin, center in zip(ORIGINS, (range_center, midpoint), strict=True):
            key = name(k, bend, origin)
            waves[key] = 0.5 + gain * (dynamic - center)
            parameters[key] = {
                "knots": knots.tolist(),
                "slopes": slopes.tolist(),
                "gain": gain,
                "origin": center,
                "timing_coefficients": taps.tolist(),
            }
    for wave in waves.values():
        wave[clock < start + 20] = np.nan
    return waves, parameters


def change_size(delta):
    """Absolute Vernier change in setup spans; endpoints equal to a cutoff enter the larger bin."""
    return "large" if abs(delta) >= 0.20 else "small" if abs(delta) >= 0.05 else "below"


def block_changes(pilot, block, start, stop, clock, belt, waves, force_stamps, packets):
    """Complete 4 s bins at 0, 4, 8, …; a native source gap excludes the opportunity from paired metrics."""
    use = (clock >= start) & (clock < stop)
    time, ref, values = clock[use] - start, belt[use], waves[use]
    common = np.isfinite(values).all(axis=1)
    proxy = np.where(common, values[:, 0], np.nan)
    windows = level_windows(
        str(block),
        stop - start,
        time,
        ref,
        proxy,
        force_stamps - start,
        packets - start,
        TICKS,
    )
    records = []
    for w in windows:
        row = {
            "pilot": pilot,
            "block": block,
            "start_s": w.start_s,
            "reference": bool(np.isfinite(w.belt_level)),
            "paired": bool(np.isfinite(w.mae)),
        }
        if row["reference"]:
            ix = slice(w.first, w.first + TICKS)
            y = ref[ix]
            row["belt_step"] = np.median(y[-5:]) - np.median(y[:5])
            row["size"] = change_size(row["belt_step"])
            row["quiet"] = bool(w.belt_level <= LOW and w.belt_motion <= PRIMARY)
            row["first_tick_s"], row["last_tick_s"] = (
                time[w.first],
                time[w.first + TICKS - 1],
            )
            if row["paired"]:
                x = values[ix]
                row["step"] = np.median(x[-5:], axis=0) - np.median(x[:5], axis=0)
                row["width"] = np.ptp(np.quantile(x, (0.05, 0.95), axis=0), axis=0)
                row["mae"] = np.mean(np.abs(x - y[:, None]), axis=0)
        records.append(row)
    return records


def summarize(rows, methods):
    reference = [r for r in rows if r["reference"]]
    paired = [r for r in reference if r["paired"]]
    quiet = [r for r in paired if r["quiet"]]
    out = {
        "possible": len(rows),
        "reference": len(reference),
        "paired": len(paired),
        "reference_counts": {},
        "quiet": {},
        "changes": {},
    }
    for size in ("below", "small", "large"):
        ref = [r for r in reference if r["size"] == size]
        out["reference_counts"][size] = {
            "vernier": len(ref),
            "paired": sum(r["paired"] for r in ref),
            "low_quiet_overlap": sum(r["quiet"] for r in ref),
        }
    for i, method in enumerate(methods):
        errors, widths = [r["mae"][i] for r in quiet], [r["width"][i] for r in quiet]
        out["quiet"][method] = {
            "windows": len(quiet),
            "steady": sum(bool(v <= PRIMARY) for v in widths),
            "median_width": float(np.median(widths)) if widths else None,
            "median_mae": float(np.median(errors)) if errors else None,
        }
        out["changes"][method] = {}
        for size in ("small", "large"):
            group = [r for r in paired if r["size"] == size]
            out["changes"][method][size] = {}
            for direction, sign in (("all", 0), ("rise", 1), ("fall", -1)):
                changes = [r for r in group if not sign or sign * r["belt_step"] > 0]
                gains = [r["step"][i] / r["belt_step"] for r in changes]
                out["changes"][method][size][direction] = {
                    "windows": len(gains),
                    "same_direction": sum(bool(g > 0) for g in gains),
                    "median_signed_gain": float(np.median(gains)) if gains else None,
                }
    return out


def examples(rows, methods):
    """Earliest paired member of each Vernier size band per pilot, irrespective of agreement."""
    selected = {}
    for r in rows:
        if not r["paired"] or r["size"] == "below":
            continue
        key = r["pilot"], r["size"]
        if key not in selected:
            selected[key] = {
                k: r[k]
                for k in (
                    "pilot",
                    "block",
                    "start_s",
                    "first_tick_s",
                    "last_tick_s",
                    "size",
                    "belt_step",
                )
            }
            selected[key]["polar_step"] = dict(
                zip(methods, r["step"].tolist(), strict=True)
            )
    return list(selected.values())


def selection(dev):
    paced = dev["paced"]["balanced"]["methods"]
    matched = paced[MATCHED_TIMING]
    ranking = {}
    for k, bend in RECIPES:
        for origin in ORIGINS:
            key = name(k, bend, origin)
            s = paced[key]
            losses = [(matched[m] - s[m]) / 0.025 for m in ("r", "plv")]
            losses += [
                (abs(1 - s[m]) - abs(1 - matched[m])) / 0.10 for m in (RISE, FALL)
            ]
            excess = sum(max(0.0, d - 1) for d in losses)
            error = 0.5 * s["level_rmse"] + 0.25 * sum(
                dev["rest"][p]["quiet"][key]["median_mae"] for p in ("1", "2")
            )
            ranking[key] = (excess, error, k, -bend)
    chosen = min(ranking, key=ranking.get)
    return {
        "selected": chosen,
        "eligible": ranking[chosen][0] == 0,
        "ranking_components": dict(
            zip(
                ("guard_excess", "error", "knots", "negative_bend"),
                ranking[chosen],
                strict=True,
            )
        ),
    }


def report(data, replay):
    trials = load_trials(replay)
    files = sorted(data.glob("*/metadata.json"))
    attempts, blocks, params = {}, [], {}
    for pilot, file in enumerate(files, 1):
        streams = read_recording(file.parent)
        t, belt = prepare_baselines(streams)
        waves, params[pilot] = readouts(
            t.packet,
            t.xyz,
            t.range_setup,
            t.clock,
            t.periods["pre_baseline"],
            t.windows[0][-2],
        )
        for num, ix in t.trial_indices(
            trial for trial in trials if trial.pilot == pilot
        ).items():
            attempts[pilot, num] = {m: w[ix] for m, w in waves.items()}
        breaks = [
            (n, a, b)
            for n, a, b, _ in rest_breaks(
                *streams["markers"][:2], t.windows, streams["stim"][0]
            )
        ]
        for block, a, b in [*breaks, ("final", *t.periods["post_baseline"])]:
            blocks.append(
                (
                    pilot,
                    block,
                    a,
                    b,
                    t.clock,
                    belt,
                    waves,
                    streams["Respiration"][0],
                    t.packet,
                )
            )
    splits = (
        [t for t in trials if t.number <= 18 and t.repeat <= 4],
        [t for t in trials if t.repeat in (5, 6)],
    )
    if len(files) != 2 or [len(g) for g in splits] != [34, 24]:
        raise ValueError(
            "Expected the two original pilots, 34 early and 24 reserved paced trials"
        )
    result = {
        "parameters": params,
        "protocol": {
            "development": "Paced trial 2–18, repeats 1–4, plus the first marked rest break after trial 9.",
            "reserved": "Paced repeats 5–6 for waveform scores. Level-change scores use only the marked breaks after trials 18 and 27 and final rest.",
            "windows": "Nonoverlapping four-second intervals from each original rest onset, with 40 regular shared 10 Hz ticks. Discard the incomplete tail.",
            "reference_coverage": "Finite Vernier values, native samples bracketing the interval and no native gap longer than 0.30 s.",
            "paired_coverage": "Also require native Polar packets bracketing the interval, no gap longer than 0.75 s and all compared readouts finite on the shared ticks.",
            "change": "Median of the last five ticks minus median of the first five. Select by absolute Vernier change in setup spans: below 0.05, small [0.05, 0.20), large at least 0.20.",
            "quiet_overlap": "Separate Vernier criterion on the same interval: median at most 0.25 and P95 minus P05 at most 0.10 setup spans.",
            "signed_gain": "Polar change divided by Vernier change at the same times. A positive ratio agrees in direction, and one reproduces the magnitude.",
            "examples": "Earliest paired small and large interval for each wearer, irrespective of agreement. Times are seconds from the source rest onset.",
        },
    }
    for split, paced in zip(("development", "reserved"), splits, strict=True):
        development = split == "development"
        methods = (
            [*BASE, *(name(k, b, o) for k, b in RECIPES for o in ORIGINS)]
            if development
            else [*BASE, result["selection"]["selected"]]
        )
        rows = []
        for p, block, a, b, clock, belt, waves, force, packets in blocks:
            if (block == 9) == development:
                bank = np.column_stack([waves[m] for m in methods])
                rows.extend(
                    block_changes(p, block, a, b, clock, belt, bank, force, packets)
                )
        groups = {
            str(p): summarize(
                [r for r in rows if p == "both" or r["pilot"] == p], methods
            )
            for p in (1, 2, "both")
        }
        result[split] = {
            "paced": paced_scores(paced, attempts, methods),
            "rest": groups,
        }
        if development:
            result["selection"] = selection(result[split])
        else:
            result[split]["first_examples"] = examples(rows, methods)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
