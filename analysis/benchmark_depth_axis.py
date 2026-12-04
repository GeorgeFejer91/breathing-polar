# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Fit an excursion direction from two early gray depth instructions and test later breath control."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_depth_conditions import compare_conditions, cycle_excursions
from benchmark_paired_breaths import difference_scores, paired_observations, summary
from benchmark_paired_deviations import DEPTH_FLOOR, repeat_pairs
from benchmark_pilot_baselines import prepare_baselines, score_reserved
from benchmark_polar_correlation import balanced, load_trials
from benchmark_polar_only import packet_grid, spans
from benchmark_rest_breaks import rest_breaks
from benchmark_uncued_breaths import score as score_breaths
from benchmark_volitional_feedback import OUTCOMES, vernier_scores
from polar_gravity_correction import remove_direction
from polar_repeat_setup import (
    DELAYS,
    HZ,
    RepeatSetupTracker,
    corrections,
    lag_deltas,
    smooth_rows,
    two_cycle_scale,
    unit,
)
from reconstruct_pilot_feedback import ROOT, read_recording
from threadpoolctl import threadpool_limits

METHODS = ("matched", "half rotation", "full rotation")


def components(geometry, packet, xyz, clock):
    if not np.allclose(np.diff(clock), 1 / HZ, rtol=0, atol=1e-6):
        raise ValueError("Expected regular 10 Hz inference ticks")
    rows, fresh, _ = packet_grid(packet, xyz, clock)
    points = np.full((len(clock), 2), np.nan)
    history = np.full((len(clock), 2 * len(DELAYS)), np.nan)
    for part in spans(fresh):
        body = remove_direction(rows[part], geometry.axis, geometry.radius, 1)
        tilt = unit(smooth_rows(body)) @ geometry.tangent
        points[part] = (tilt - geometry.center) / geometry.scale
        history[part] = lag_deltas(points[part])
    return points, history


def fit_depth_axis(
    packet, xyz, range_setup, clock, cue_start, deep_start, shallow_start
):
    """Fit from the initial paced cue and two later 20 s ACC windows. All fits freeze once."""
    if (
        min(deep_start, shallow_start) < cue_start + 20
        or abs(deep_start - shallow_start) < 20
    ):
        raise ValueError(
            "The original cue and both instructed 20 s windows must be disjoint"
        )
    freeze = max(deep_start, shallow_start) + 20
    before = packet < freeze
    packet, xyz, clock = packet[before], xyz[before], clock[clock < freeze]
    geometry = RepeatSetupTracker.fit(
        packet, xyz, range_setup, clock, cue_start, projection_matched=True
    )
    points, history = components(geometry, packet, xyz, clock)
    covariances = []
    for start in (deep_start, shallow_start):
        cycles = points[(clock >= start) & (clock < start + 20)]
        if len(cycles) != 20 * HZ or not np.isfinite(cycles).all():
            raise ValueError(
                "Two continuous 10 s cycles required in each instructed setup"
            )
        covariances.append(
            np.mean([np.cov(part.T) for part in np.split(cycles, 2)], axis=0)
        )
    values, vectors = np.linalg.eigh(covariances[0] - covariances[1])
    old = np.array([1.0, geometry.projection_matched_parameters()["sideways_weight"]])
    angle = np.arctan2(old[1], old[0])
    axis = vectors[:, -1]
    axis = axis if axis[0] >= 0 else -axis
    goal = np.arctan2(axis[1], axis[0]) if values[-1] > 0 else angle
    early = (clock >= cue_start) & (clock < cue_start + 20)
    cue = 0.25 * np.sin(2 * np.pi * 0.1 * (clock[early] - cue_start))
    x = history[early]
    settled = slice(max(DELAYS), None)
    settings = {}
    for name, frac in zip(METHODS, (0, 0.5, 1), strict=True):
        a = angle + frac * (goal - angle)
        direction = np.linalg.norm(old) * np.array([np.cos(a), np.sin(a)])
        direct = points[early] @ direction
        taps = corrections(x[settled], cue[settled], direct[settled], 0.03)
        gain, center = two_cycle_scale(direct + x @ taps, cue)
        if gain is None:
            raise ValueError(f"No usable original cue span for {name}")
        settings[name] = {
            "direction": direction.tolist(),
            "taps": taps.tolist(),
            "gain": gain,
            "center": center,
        }
    return geometry, {
        "freeze_s": freeze,
        "contrast_eigenvalues": values.tolist(),
        "methods": settings,
    }


def track(geometry, frozen, packet, xyz, clock):
    """Consume measured motion on a regular 10 Hz clock; missing packets reset all motion history."""
    points, history = components(geometry, packet, xyz, clock)
    waves = []
    for name in METHODS:
        s = frozen["methods"][name]
        level = points @ s["direction"] + history @ s["taps"]
        waves.append(0.5 + s["gain"] * (level - s["center"]))
    bank = np.column_stack(waves)
    bank[clock < frozen["freeze_s"]] = np.nan
    return bank


def depth_scores(trials, attempts):
    groups, pairs = {}, {p: {k: [] for k in METHODS} for p in (1, 2)}
    for t in trials:
        key = (
            t.pilot,
            t.repeat,
            "gray" if t.condition.endswith("_no_feedback") else "color",
        )
        values = np.column_stack([t.references[:, 1], attempts[t.pilot, t.number]])
        groups.setdefault(key, {})[t.condition.removesuffix("_no_feedback")] = (
            cycle_excursions(t.elapsed_ms[t.score_span], values[t.score_span])
        )
    contrasts = []
    for (p, rep, display), cycles in sorted(groups.items()):
        _, depth = compare_conditions(cycles)
        contrasts.append(
            {
                "pilot": p,
                "repeat": rep,
                "display": display,
                "deep_minus_shallow": dict(
                    zip(
                        ("Vernier", *METHODS),
                        (depth[0] - depth[2]).tolist(),
                        strict=True,
                    )
                ),
            }
        )
    for a, b in repeat_pairs(trials, (5, 6)):
        times = [t.elapsed_ms[t.score_span] / 1000 for t in (a, b)]
        belts = [t.references[t.score_span, 1] for t in (a, b)]
        for i, k in enumerate(METHODS):
            waves = [attempts[t.pilot, t.number][t.score_span, i] for t in (a, b)]
            pairs[a.pilot][k].extend(paired_observations(times, belts, waves))
    result = {}
    for p in ((1, 2), (1,), (2,)):
        values = [r["deep_minus_shallow"] for r in contrasts if r["pilot"] in p]
        belt = [r["Vernier"] for r in values]
        methods = {}
        for k in METHODS:
            cond = difference_scores(
                belt, [r[k] for r in values], DEPTH_FLOOR, DEPTH_FLOOR
            )
            breaths = summary([row for pilot in p for row in pairs[pilot][k]])
            own, aligned = breaths["at_own_turns"]["depth"], breaths["at_belt_turns"]
            methods[k] = {
                "condition_contrasts": cond,
                "material_breaths": own["material_reference_pairs"],
                "own_turns_available": own["material_available"],
                "own_turns_correct": own["material_correct_and_resolved"],
                "belt_turns_correct": aligned["material_correct_and_resolved"],
            }
        result["both" if len(p) == 2 else str(p[0])] = methods
    return {"contrasts": contrasts, "scores": result}


def report(data, replay):
    files = sorted(data.glob("*/metadata.json"))
    trials = [t for t in load_trials(replay) if t.repeat >= 4]
    reserved = [t for t in trials if t.repeat >= 5]
    development = [t for t in trials if t.repeat == 4]
    if len(files) != 2 or len(development) != 12 or len(reserved) != 24:
        raise ValueError(
            "Expected both original native recordings and the last three complete repetitions"
        )
    fits, rests, attempts = {}, {}, {}
    for pilot, file in enumerate(files, 1):
        streams = read_recording(file.parent)
        t, belt = prepare_baselines(streams)
        cue = t.windows[0][-2]
        windows = [
            next(w for w in t.windows if w[1] == c + "_no_feedback")
            for c in ("deep", "shallow")
        ]
        if any(start + 20 > stop for _, _, _, start, stop in windows):
            raise ValueError("An instructed setup extends beyond its trial")
        geometry, frozen = fit_depth_axis(
            t.packet, t.xyz, t.range_setup, t.clock, cue, *(w[-2] for w in windows)
        )
        bank = track(geometry, frozen, t.packet, t.xyz, t.clock)
        cutoff = frozen["freeze_s"]
        fits[pilot] = {
            **frozen,
            "cue_start_s": cue,
            "depth_windows": [
                {"condition": cond, "trial": n, "start_s": s, "stop_s": s + 20}
                for n, cond, _, s, _ in windows
            ],
        }
        ours = [trial for trial in trials if trial.pilot == pilot]
        ix = t.trial_indices(ours)
        for label, subset in (("rep4", development), ("reserved", reserved)):
            lead = min(
                t.clock[ix[x.number][0]] - cutoff for x in subset if x.pilot == pilot
            )
            if lead < 0:
                raise ValueError(
                    "Evaluation began before both depth setups were completed"
                )
            fits[pilot][label + "_first_tick_after_freeze_s"] = float(lead)
        attempts.update({(pilot, n): bank[idx] for n, idx in ix.items()})
        breaks = rest_breaks(*streams["markers"][:2], t.windows, streams["stim"][0])
        periods = {f"after_{n}": (a, b) for n, a, b, _ in breaks} | {
            "final": t.periods["post_baseline"]
        }
        rests[pilot] = {}
        for label, (start, stop) in periods.items():
            if start < cutoff:
                rests[pilot][label] = {"before_freeze": True}
                continue
            ix = (t.clock >= start) & (t.clock < stop)
            y, values = belt[ix], bank[ix]
            if not np.isfinite(np.column_stack([y, values])).all():
                raise ValueError(
                    "Expected continuous shared coverage in these recorded rests"
                )
            methods = {}
            for k, v in zip(METHODS, values.T, strict=True):
                stats = score_breaths(t.clock[ix] - start, y, v)
                methods[k] = {
                    "r": float(np.corrcoef(y, v)[0, 1]),
                    "rise_gain": stats["at_belt_turns"]["rise"]["median_signed_gain"],
                    "matched_peaks": stats["peaks"]["matched"],
                    "extra_peaks": stats["peaks"]["extra_polar"],
                }
            rests[pilot][label] = {"ticks": len(y), "methods": methods}
    earlier = np.array(
        [
            vernier_scores(
                t.references[t.score_span, 1], attempts[t.pilot, t.number][t.score_span]
            )
            for t in development
        ]
    )
    rows = balanced(earlier, development, list(range(len(development))))
    paced, changes = score_reserved(reserved, attempts, METHODS)
    return {
        "primary": "half rotation",
        "setup": fits,
        "rep4": {
            k: dict(zip(OUTCOMES, v.tolist(), strict=True))
            for k, v in zip(METHODS, rows, strict=True)
        },
        "reserved": paced,
        "repeat_difference": changes,
        "depth": depth_scores(reserved, attempts),
        "rests": rests,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
