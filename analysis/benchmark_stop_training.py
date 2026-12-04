# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Fit the ten Polar timing taps once to resist movement after a stop at any setup phase.

The original two paced breaths supply 180 complete two-second histories. Starting at
each history, predict 40 fresh, identical packet means. Weight the mean squared
departure from entry equally with the mean squared change to the original estimate
at the 180 real setup instants. Keep the published positive gain, direction and
normal-breath midpoint. Only evaluation uses Vernier or identifies measured turns.
The stop simulations do not describe the user's breathing during a real hold.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_polar_correlation import load_trials
from benchmark_polar_only import packet_grid, spans
from benchmark_quiet_components import DIRECT, NORMAL, score_direct_variants
from benchmark_quiet_levels import TICKS
from benchmark_turn_stops import NAMES, hold_metrics, summarize, turns_for
from polar_gravity_correction import remove_direction
from polar_repeat_setup import ALPHA, DELAYS, HZ, MAX_AGE, smooth_rows, unit
from polar_stage_centers import PauseSetupTracker, components
from reconstruct_pilot_feedback import ROOT
from threadpoolctl import threadpool_limits

TRAINED = "setup stop regularization"
METHODS = (NORMAL, DIRECT, TRAINED)


def stop_features(tracker, packet, xyz, clock, starts):
    """Return each stop's static projection, lag design and exact static limit in tilt units."""
    starts = np.asarray(starts, dtype=int)
    if not len(starts) or starts.min() < max(DELAYS) or starts.max() >= len(clock):
        raise ValueError("A stop needs a current tick and its preceding two seconds")
    clock = clock[: starts.max() + 1]
    latest, fresh, _ = packet_grid(packet, xyz, clock, max_age=MAX_AGE)
    body = remove_direction(latest, tracker.axis, tracker.radius, 1)
    filtered = np.full_like(body, np.nan)
    for section in spans(fresh):
        filtered[section] = smooth_rows(body[section])
    prior = starts[:, None] - np.arange(max(DELAYS), 0, -1)
    if not fresh[prior].all() or not fresh[starts].all():
        raise ValueError("A stop requires uninterrupted fresh input history")

    def normalized(vector):
        return (unit(vector) @ tracker.tangent - tracker.center) / tracker.scale

    # Under a constant corrected packet, the EMA decays exponentially to that packet.
    fixed = body[starts, None, :]
    ticks = np.arange(TICKS + 1)
    held = fixed + (1 - ALPHA) ** ticks[None, :, None] * (
        filtered[starts, None, :] - fixed
    )
    points = normalized(held)
    path = np.concatenate((normalized(filtered[prior]), points), axis=1)
    index = max(DELAYS) + ticks[:, None] - np.array(DELAYS)
    differences = path[:, index] - points[:, :, None, :]
    history = differences.reshape(len(starts), len(ticks), -1)
    return (
        points @ tracker.direction,
        history,
        (normalized(fixed) @ tracker.direction).ravel(),
    )


def stop_taps(prior, direct, history):
    """Solve the fixed, equal-weight objective for the change from the original taps."""
    entry = history[:, 0]
    change = (history[:, 1:] - entry[:, None]).reshape(-1, len(prior))
    static_change = (direct[:, 1:] - direct[:, :1]).ravel()
    covariance = entry.T @ entry / len(entry)
    ridge = 0.03 * np.trace(covariance)
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("No usable timing history in the setup")
    system = covariance + change.T @ change / len(change) + ridge * np.eye(len(prior))
    drift = static_change + change @ prior
    correction = np.linalg.solve(system, -change.T @ drift / len(change))
    return prior + correction


def fit_taps(tracker, packet, xyz, clock, cue_start):
    """Only samples available before the end of the two setup breaths enter the fit."""
    before = packet < cue_start + 20
    clock = clock[clock < cue_start + 20]
    cued = np.flatnonzero(clock >= cue_start)
    if len(cued) != 20 * HZ or not np.allclose(
        np.diff(clock), 1 / HZ, rtol=0, atol=1e-6
    ):
        raise ValueError("Expected two complete 10 Hz setup breaths")
    direct, history, _ = stop_features(
        tracker, packet[before], xyz[before], clock, cued[max(DELAYS) :]
    )
    return stop_taps(tracker.pause_taps, direct, history)


def simulated_stops(tracker, taps, timeline, trials):
    ix = timeline.trial_indices(trials)
    entries = [ix[t.number][tick] for t in trials for _, _, tick in turns_for(t)]
    raw, history, limit = stop_features(
        tracker, timeline.packet, timeline.xyz, timeline.clock, entries
    )
    rows = {m: [] for m in (NORMAL, TRAINED)}
    for name, weights in ((NORMAL, tracker.pause_taps), (TRAINED, taps)):
        for direct, design, static in zip(raw, history, limit, strict=True):
            # A common offset cancels in every hold metric.
            levels = tracker.pause_gain * np.column_stack(
                (direct + design @ weights, direct)
            )
            metrics = hold_metrics(levels, tracker.pause_gain * static)
            rows[name].append(
                {
                    branch: {k: v[i] for k, v in metrics.items()}
                    for i, branch in enumerate(NAMES)
                }
            )
    return rows


def report(data, replay):
    trials = [r for r in load_trials(replay) if r.repeat in (5, 6)]
    setups, stops = {}, {}

    def adapt(timeline, pilot, waves):
        packet, xyz, clock = timeline.packet, timeline.xyz, timeline.clock
        start = timeline.windows[0][-2]
        tracker = PauseSetupTracker.fit(
            packet,
            xyz,
            timeline.range_setup,
            clock,
            timeline.periods["pre_baseline"],
            start,
        )
        taps = fit_taps(tracker, packet, xyz, clock, start)
        _, history = components(tracker, packet, xyz, clock)
        waves[TRAINED] = waves[NORMAL] + tracker.pause_gain * (
            history @ (taps - tracker.pause_taps)
        )
        setups[pilot] = {
            "prior": tracker.pause_taps.tolist(),
            "trained": taps.tolist(),
            "gain": tracker.pause_gain,
        }
        stops[pilot] = simulated_stops(
            tracker, taps, timeline, [r for r in trials if r.pilot == pilot]
        )
        return waves

    result, trials, attempts = score_direct_variants(data, replay, METHODS, adapt)
    result["setup_taps"] = setups
    result["stops"] = {}
    for label, pilots in (("pilot_1", (1,)), ("pilot_2", (2,)), ("both", (1, 2))):
        outcomes = {}
        for name in (NORMAL, TRAINED):
            stats = summarize([row for p in pilots for row in stops[p][name]])
            outcomes[name] = stats["full"]
            outcomes[DIRECT] = stats["direct"]
        result["stops"][label] = outcomes
    result["trials_at_090"] = {}
    for name in METHODS:
        hits = 0
        for t in trials:
            wave = attempts[t.pilot, t.number][name][t.score_span]
            hits += np.corrcoef(wave, t.references[t.score_span, 1])[0, 1] >= 0.90
        result["trials_at_090"][name] = int(hits)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
