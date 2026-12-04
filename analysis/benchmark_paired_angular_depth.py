# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare repeat-to-repeat belt depth with raw H10 angular excursion on the same breaths."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_depth_sensor_range import (
    angular_range_degrees,
    covered_slice,
    directions,
)
from benchmark_paired_breaths import breath_slots, landmarks
from benchmark_paired_deviations import DEPTH_FLOOR, released_estimates, repeat_pairs
from benchmark_pilot_baselines import prepare_baselines
from benchmark_polar_correlation import load_trials
from polar_repeat_setup import MAX_AGE
from polar_stage_centers import PauseSetupTracker
from reconstruct_pilot_feedback import ROOT, read_recording
from threadpoolctl import threadpool_limits

HALF_WINDOW = 0.5
PAUSE = "control_stage_pause"
FEATURES = ("raw_angle_deg", "projected_angle_deg", "pause_depth")


def chord_depth(high, low, axis):
    """Median cross-neighborhood chord and absolute frozen-axis component on identical samples."""
    high, low = directions(high), directions(low)
    chords = high[:, None, :] - low
    axis = np.asarray(axis, dtype=float)
    if axis.shape != (3,) or not np.isclose(np.linalg.norm(axis), 1):
        raise ValueError("Expected a unit projection axis")
    magnitudes = np.linalg.norm(chords, axis=2), np.abs(chords @ axis)
    return [
        float(np.median(np.rad2deg(2 * np.arcsin(np.clip(v / 2, 0, 1)))))
        for v in magnitudes
    ]


def summarize(rows, all_rows):
    out = {
        "nominal_pairs": len(all_rows),
        "belt_unique_pairs": sum(r["belt_delta"] is not None for r in all_rows),
        "material_belt_pairs": len(rows),
    }
    for source in ("belt_turns", "own_turns", "whole_slot"):
        observed = [r for r in rows if source in r]
        if source == "whole_slot":
            keys = ("raw_angle_deg",)
        else:
            keys = FEATURES
        out[source] = {
            "covered": len(observed),
            "missing": len(rows) - len(observed),
            "methods": {},
        }
        for i, key in enumerate(keys):
            ds = np.asarray([r[source][0][i] - r[source][1][i] for r in observed])
            ref = np.asarray([r["belt_delta"] for r in observed])
            agreement = ds * np.sign(ref)
            out[source]["methods"][key] = {
                "correct": int((agreement > 1e-9).sum()),
                "wrong": int((agreement < -1e-9).sum()),
                "tied": int((np.abs(agreement) <= 1e-9).sum()),
                "median_belt_signed_change": float(np.median(agreement))
                if len(ds)
                else None,
            }
        if source != "whole_slot" and observed:
            depth = np.array([r[source] for r in observed])
            ratios = np.divide(
                depth[:, :, 1],
                depth[:, :, 0],
                where=depth[:, :, 0] > 0,
                out=np.full(depth.shape[:2], np.nan),
            )
            delta = (depth[:, 0] - depth[:, 1]) * np.sign(
                [r["belt_delta"] for r in observed]
            )[:, None]
            good = delta > 1e-9
            out[source].update(
                {
                    "median_projected_fraction_of_3d_at_endpoints": float(
                        np.nanmedian(ratios)
                    )
                    if np.isfinite(ratios).any()
                    else None,
                    "raw_correct_but_projected_not": int(
                        (good[:, 0] & ~good[:, 1]).sum()
                    ),
                    "projected_correct_but_raw_not": int(
                        (good[:, 1] & ~good[:, 0]).sum()
                    ),
                    "raw_correct_but_pause_not": int((good[:, 0] & ~good[:, 2]).sum()),
                    "pause_correct_but_raw_not": int((good[:, 2] & ~good[:, 0]).sum()),
                }
            )
    return out


def trial_slots(t, timeline, axis, pause):
    indices = timeline.trial_indices([t])[t.number][t.score_span]
    clock = timeline.clock[indices]
    elapsed = t.elapsed_ms[t.score_span] / 1000
    belt = t.references[t.score_span, 1]
    start = timeline.windows[t.number - 1][-2]
    pause = pause[t.score_span]
    marks = [
        breath_slots(elapsed, wave, *landmarks(elapsed, wave)) for wave in (belt, pause)
    ]
    packet, xyz = timeline.packet, timeline.xyz

    def region(left, right):
        # Bound each retrospective measurement to the ticks retained in this trial.
        use = covered_slice(
            packet, max(clock[0], left), min(clock[-1] + 0.1, right), MAX_AGE
        )
        return xyz[use] if use is not None else None

    slots = []
    for k, (ref, own) in enumerate(zip(*marks, strict=True)):
        row = {"belt_depth": None}
        if ref.status == "unique":
            row["belt_depth"] = float(belt[ref.peak] - belt[ref.trough])
        segment = region(start + 10 * k, start + 10 * (k + 1))
        if segment is not None:
            row["whole_slot"] = [angular_range_degrees(segment)]
        for source, mark in (("belt_turns", ref), ("own_turns", own)):
            if mark.status != "unique":
                continue
            ends = [
                region(clock[i] - HALF_WINDOW, clock[i] + HALF_WINDOW)
                for i in (mark.peak, mark.trough)
            ]
            if all(end is not None for end in ends):
                row[source] = [
                    *chord_depth(*ends, axis),
                    float(pause[mark.peak] - pause[mark.trough]),
                ]
        slots.append(row)
    return slots


def report(data, replay):
    trials = [t for t in load_trials(replay) if t.repeat in (5, 6)]
    released, names = released_estimates(replay, trials)
    by_trial = {}
    for pilot, file in enumerate(sorted(data.glob("*/metadata.json")), 1):
        t, _ = prepare_baselines(read_recording(file.parent))
        tracker = PauseSetupTracker.fit(
            t.packet,
            t.xyz,
            t.range_setup,
            t.clock,
            t.periods["pre_baseline"],
            t.windows[0][-2],
        )
        axis = tracker.tangent @ tracker.direction
        axis /= np.linalg.norm(axis)
        for trial in trials:
            if trial.pilot == pilot:
                wave = released[pilot, trial.number][:, names.index(PAUSE)]
                by_trial[pilot, trial.number] = trial_slots(trial, t, axis, wave)
    rows = []
    for a, b in repeat_pairs(trials, (5, 6)):
        for k, (first, second) in enumerate(
            zip(by_trial[a.pilot, a.number], by_trial[b.pilot, b.number], strict=True),
            1,
        ):
            belt = [first["belt_depth"], second["belt_depth"]]
            rows.append(
                {
                    "pilot": a.pilot,
                    "condition": a.condition,
                    "slot": k,
                    "repeat5_trial": a.number,
                    "repeat6_trial": b.number,
                    "belt_delta": belt[0] - belt[1] if None not in belt else None,
                    **{
                        s: [first[s], second[s]]
                        for s in ("belt_turns", "own_turns", "whole_slot")
                        if s in first and s in second
                    },
                }
            )
    material = [
        r
        for r in rows
        if r["belt_delta"] is not None and abs(r["belt_delta"]) + 1e-9 >= DEPTH_FLOOR
    ]
    return {
        "protocol": "Original 10 Hz slots and detections. Include material Vernier depth changes of at least .05 setup spans, repeat 5 minus 6. "
        "Raw XYZ is the latest 120 ms mean of each completed H10 packet, before nuisance removal or filtering. "
        "For each turn collect packet ends within +/-0.5 s, clipped at trial edges, at least two packets and maximum gap .75 s. "
        "Use the median angle across high/low packet pairs. Compare its absolute component on the frozen original pause-trained "
        "static axis using the same chord-to-angle conversion, and the published signed pause waveform depth. Whole-slot P90 angle uses all "
        "distinct packet pairs in the ten-second slot. Angles in degrees, waveform levels in setup spans. No belt-timed fit.",
        "depth_order": list(FEATURES),
        "material_rows": material,
        "groups": {
            label: summarize(
                [r for r in material if r["pilot"] in people],
                [r for r in rows if r["pilot"] in people],
            )
            for label, people in (
                ("pilot1", (1,)),
                ("pilot2", (2,)),
                ("pooled", (1, 2)),
            )
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
