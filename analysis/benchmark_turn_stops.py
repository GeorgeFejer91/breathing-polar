# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Replay real Polar movement up to a belt turn, then simulate a perfectly constant H10 input."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
from benchmark_paired_breaths import breath_slots, landmarks
from benchmark_paired_deviations import released_estimates
from benchmark_pilot_baselines import prepare_baselines
from benchmark_polar_correlation import load_trials
from benchmark_quiet_components import NORMAL
from benchmark_quiet_levels import PRIMARY, TICKS
from export_control_replay import normal_center_readout
from polar_repeat_setup import HZ, MAX_AGE
from polar_stage_centers import PauseSetupTracker, limit_timing_to_packet
from reconstruct_pilot_feedback import ROOT, read_recording
from threadpoolctl import threadpool_limits

NAMES = ("full", "direct")
SCORED = (*NAMES, "hold_stable")
SETTLE = 0.05  # setup spans, applied equally to upper and lower stops


def turns_for(trial):
    """Keep both measured turns of each complete 10 s slot with one ordered peak/trough pair."""
    time, belt = trial.elapsed_ms / 1000, trial.references[:, 1]
    slots = breath_slots(time, belt, *landmarks(time, belt))
    for k, s in enumerate(slots, 1):
        if s.status == "unique":
            yield k, "peak", s.peak
            yield k, "trough", s.trough


def held_response(tracker, xyz, entry_pause):
    """Branch from the just-emitted level. Future packet means repeat the identical XYZ."""
    if (
        not tracker._recent
        or not np.isfinite(entry_pause)
        or np.shape(xyz) != (3,)
        or not np.isfinite(xyz).all()
        or np.linalg.norm(xyz) < 1e-12
    ):
        raise ValueError("A stop requires a fresh, finite H10 packet and entry state")
    branch = deepcopy(tracker)
    held = np.empty((TICKS + 1, len(NAMES)))
    for k in range(TICKS + 1):
        full = branch.step(xyz)[1] if k else entry_pause
        # Evaluate the same current tilt with the timing correction set to zero.
        direct = branch._selected_levels(branch._recent[-1], 0.0)[1]
        held[k] = (full, direct)
    static = tracker.check_marked_levels((xyz, xyz, xyz))[tracker.LEVEL_KEYS[1]]
    return held, static["levels"]["middle"]


def hold_metrics(levels, steady):
    levels = np.asarray(levels)
    if (
        levels.ndim != 2
        or len(levels) != TICKS + 1
        or levels.shape[1] == 0
        or not np.isfinite(levels).all()
        or not np.isfinite(steady)
    ):
        raise ValueError(
            "Need finite levels from entry to four seconds and their static limit"
        )
    outside = np.abs(levels - steady) > SETTLE
    settle_tick = np.max(
        np.where(outside, np.arange(TICKS + 1)[:, None] + 1, 0), axis=0
    )
    return {
        "quiet_width": np.ptp(
            np.quantile(levels[:TICKS], [0.05, 0.95], axis=0), axis=0
        ),
        "end_shift": levels[-1] - levels[0],
        "max_departure": np.max(abs(levels - levels[0]), axis=0),
        "settling_s": np.where(settle_tick <= TICKS, settle_tick / HZ, np.nan),
    }


def summarize(rows, methods=NAMES):
    out = {}
    for m in methods:
        if not rows:
            out[m] = {"stops": 0}
            continue
        width, shift, departure, settle = np.array(
            [
                [
                    row[m][key]
                    for key in (
                        "quiet_width",
                        "end_shift",
                        "max_departure",
                        "settling_s",
                    )
                ]
                for row in rows
            ],
            dtype=float,
        ).T
        finite = settle[np.isfinite(settle)]
        out[m] = {
            "stops": len(rows),
            "quiet": int(sum(width <= PRIMARY + 1e-12)),
            "stayed_within_010_of_entry": int(sum(departure <= PRIMARY + 1e-12)),
            "settled_by_4s": len(finite),
            "median_settling_s": float(np.median(finite)) if len(finite) else None,
            "median_signed_end_shift": float(np.median(shift)),
            "median_abs_end_shift": float(np.median(np.abs(shift))),
            "median_max_departure": float(np.median(departure)),
        }
    return out


def report(data, replay, *, include_curves=False):
    trials = [r for r in load_trials(replay) if r.repeat in (5, 6)]
    files = sorted(data.glob("*/metadata.json"))
    if len(files) != 2 or len(trials) != 24:
        raise ValueError("Expected two original recordings and 24 reserved trials")
    released, names = released_estimates(replay, trials)
    rows = []
    checked = 0
    for p, path in enumerate(files, 1):
        tl, _ = prepare_baselines(read_recording(path.parent))
        pilot_trials = [r for r in trials if r.pilot == p]
        ix = tl.trial_indices(pilot_trials)
        events = {}
        for r in pilot_trials:
            for slot, turn, i in turns_for(r):
                tick = ix[r.number][i]
                if tick in events:
                    raise ValueError("Two selected turns mapped to the same tick")
                events[tick] = {
                    "pilot": p,
                    "trial": r.number,
                    "slot": slot,
                    "turn": turn,
                    "trial_ms": int(r.elapsed_ms[i]),
                }
        cue = tl.windows[0][-2]
        tracker = PauseSetupTracker.fit(
            tl.packet, tl.xyz, tl.range_setup, tl.clock, tl.periods["pre_baseline"], cue
        )
        pause = np.full(len(tl.clock), np.nan)
        latest = np.searchsorted(tl.packet, tl.clock, side="right") - 1
        for k in np.flatnonzero(tl.clock >= cue + 20):
            j = latest[k]
            xyz = (
                tl.xyz[j] if j >= 0 and tl.clock[k] - tl.packet[j] <= MAX_AGE else None
            )
            pause[k] = tracker.step(xyz)[1]
            if k in events:
                levels, steady = held_response(tracker, xyz, pause[k])
                limited = limit_timing_to_packet(levels[:, 0], steady)
                metrics = hold_metrics(np.column_stack((levels, limited)), steady)
                row = events[k]
                if include_curves:
                    row["delta_levels"] = (levels - levels[0]).tolist()
                    row["limited_delta"] = (limited - limited[0]).tolist()
                for col, method in enumerate(SCORED):
                    row[method] = {
                        key: float(v[col]) if np.isfinite(v[col]) else None
                        for key, v in metrics.items()
                    }
                rows.append(row)
        actual = normal_center_readout(pause, tl.windows, tl.clock)
        for r in pilot_trials:
            a = actual[ix[r.number]][r.score_span]
            np.testing.assert_allclose(
                a,
                released[p, r.number][r.score_span, names.index(NORMAL)],
                atol=5.1e-7,
                rtol=0,
            )
            checked += len(a)
    groups = {}
    for label, pilots in (("pilot_1", (1,)), ("pilot_2", (2,)), ("both", (1, 2))):
        selected = [r for r in rows if r["pilot"] in pilots]
        groups[label] = {
            kind: summarize(
                [r for r in selected if kind == "all" or r["turn"] == kind], SCORED
            )
            for kind in ("peak", "trough", "all")
        }
    return {
        "scored_ticks_checked": checked,
        "nominal_slots": 4 * len(trials),
        "groups": groups,
        "stops": rows,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
