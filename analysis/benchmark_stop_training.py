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

With --hard-entry-limit, use the first two normal/color setup breaths. Require
each predicted level to stay within 0.10 setup spans of its own entry at all
40 future ticks. These 180 × 40 constraints apply only to the fitted histories.
Evaluate both modes on 24 reserved trials, 18 measured quiet intervals, and
142 simulated four-second stops starting at later measured belt turns.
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
from polar_setup_tempo import normal_center_shift
from polar_stage_centers import PauseSetupTracker, components
from reconstruct_pilot_feedback import ROOT
from scipy.optimize import LinearConstraint, linprog, minimize
from threadpoolctl import threadpool_limits

TRAINED = "setup stop regularization"
HARD = "normal-setup hard stop taps"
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


def setup_inputs(packet, xyz, clock, cue_start):
    """Keep only packets and ticks available by the end of the two setup breaths."""
    before = packet < cue_start + 20
    clock = clock[clock < cue_start + 20]
    cued = np.flatnonzero(clock >= cue_start)
    if len(cued) != 20 * HZ or not np.allclose(
        np.diff(clock), 1 / HZ, rtol=0, atol=1e-6
    ):
        raise ValueError("Expected two complete 10 Hz setup breaths")
    return packet[before], xyz[before], clock, cued


def fit_taps(tracker, packet, xyz, clock, cue_start):
    packet, xyz, clock, cued = setup_inputs(packet, xyz, clock, cue_start)
    direct, history, _ = stop_features(
        tracker, packet, xyz, clock, cued[max(DELAYS) :]
    )
    return stop_taps(tracker.pause_taps, direct, history)


def hard_stop_taps(prior, gain, direct, history, target):
    """Fit the normal cue's height minus its direct estimate using only new taps w.

    With H the gain-scaled history at entry, minimize mean((H w − target)²) +
    0.03 trace(HᵀH / n) ||w − prior||². Bound every future departure from the
    same entry, |g Δdirect + g Δhistory w| ≤ 0.10. If infeasible, use the
    smallest attainable worst departure plus 1e-7 solver tolerance.
    """
    if not np.isfinite(gain) or gain <= 0:
        raise ValueError("A positive frozen setup gain is required")
    entry = gain * history[:, 0]
    drift = gain * (direct[:, 1:] - direct[:, :1]).ravel()
    changes = gain * (history[:, 1:] - history[:, :1]).reshape(len(drift), -1)
    if not all(np.isfinite(a).all() for a in (entry, drift, changes, target, prior)):
        raise ValueError("The complete setup history and cue must be finite")
    # A free tap vector and a single nonnegative maximum absolute departure.
    signs = np.vstack((changes, -changes))
    rhs = np.r_[-drift, drift]
    bounds = [(None, None)] * len(prior) + [(0, None)]
    solution = linprog(
        np.r_[np.zeros(len(prior)), 1.0],
        A_ub=np.column_stack((signs, -np.ones(len(rhs)))),
        b_ub=rhs,
        bounds=bounds,
    )
    if not solution.success:
        raise ValueError(f"Unable to determine the minimum stop bound: {solution.message}")
    lower_bound = rhs @ solution.ineqlin.marginals
    worst = max(abs(drift + changes @ solution.x[:-1]))
    if abs(worst - lower_bound) > 1e-7:
        raise ValueError("The maximum departure and its dual lower bound disagree")
    cap = 0.10 if worst <= 0.10 else worst + 1e-7
    ridge = 0.03 * np.sum(entry**2) / len(entry)

    def objective(taps):
        error = entry @ taps - target
        delta = taps - prior
        loss = np.mean(error**2) + ridge * (delta @ delta)
        gradient = 2 * (entry.T @ error / len(entry) + ridge * delta)
        return loss, gradient

    fit = minimize(
        objective,
        solution.x[:-1],
        jac=True,
        method="SLSQP",
        constraints=[LinearConstraint(changes, -cap - drift, cap - drift)],
        options={"ftol": 1e-14, "maxiter": 500},
    )
    fitted_max = float(max(abs(drift + changes @ fit.x)))
    if not fit.success or fitted_max > cap + 1e-8:
        raise ValueError(f"Constrained cue fit failed: {fit.message}")
    return fit.x, {
        "states": len(entry),
        "constraints": len(drift),
        "minimax": float(worst),
        "dual_lower_bound": float(lower_bound),
        "enforced_cap": float(cap),
        "training_max": fitted_max,
        "parent_training_max": float(max(abs(drift + changes @ prior))),
    }


def fit_normal_stops(tracker, timeline):
    normal = next(w for w in timeline.windows if w[1] == "normal")
    start = normal[-2]
    packet, xyz, clock, cued = setup_inputs(
        timeline.packet, timeline.xyz, timeline.clock, start
    )
    cue = 0.25 * np.sin(0.2 * np.pi * (clock[cued] - start))
    shift = 0.0
    if normal[0] != timeline.windows[0][0]:
        point, history = components(tracker, packet, xyz, clock)
        parent = 0.5 + tracker.pause_gain * (
            point[cued] @ tracker.direction
            + history[cued] @ tracker.pause_taps
            - tracker.pause_center
        )
        shift = normal_center_shift(parent, cue)
    complete = slice(max(DELAYS), None)
    direct, history, _ = stop_features(tracker, packet, xyz, clock, cued[complete])
    static = 0.5 + shift + tracker.pause_gain * (direct[:, 0] - tracker.pause_center)
    taps, info = hard_stop_taps(
        tracker.pause_taps, tracker.pause_gain, direct, history, 0.5 + cue[complete] - static
    )
    return taps, {**info, "trial": normal[0], "shift": shift}


def simulated_stops(tracker, taps, timeline, trials, *, method=TRAINED):
    ix = timeline.trial_indices(trials)
    entries = [ix[t.number][tick] for t in trials for _, _, tick in turns_for(t)]
    raw, history, limit = stop_features(
        tracker, timeline.packet, timeline.xyz, timeline.clock, entries
    )
    rows = {m: [] for m in (NORMAL, method)}
    for name, weights in ((NORMAL, tracker.pause_taps), (method, taps)):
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


def report(data, replay, *, hard_entry_limit=False):
    trials = [r for r in load_trials(replay) if r.repeat in (5, 6)]
    setups, stops = {}, {}
    methods = (NORMAL, DIRECT, HARD) if hard_entry_limit else METHODS
    method = methods[-1]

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
        info = {}
        if hard_entry_limit:
            taps, info = fit_normal_stops(tracker, timeline)
        else:
            taps = fit_taps(tracker, packet, xyz, clock, start)
        _, history = components(tracker, packet, xyz, clock)
        waves[method] = waves[NORMAL] + tracker.pause_gain * (
            history @ (taps - tracker.pause_taps)
        )
        setups[pilot] = {
            "prior": tracker.pause_taps.tolist(),
            "trained": taps.tolist(),
            "gain": tracker.pause_gain,
            **info,
        }
        stops[pilot] = simulated_stops(
            tracker, taps, timeline, [r for r in trials if r.pilot == pilot],
            method=method,
        )
        return waves

    result, trials, attempts = score_direct_variants(data, replay, methods, adapt)
    result["setup_taps"] = setups
    result["stops"] = {}
    for label, pilots in (("pilot_1", (1,)), ("pilot_2", (2,)), ("both", (1, 2))):
        outcomes = {}
        for name in (NORMAL, method):
            stats = summarize([row for p in pilots for row in stops[p][name]])
            outcomes[name] = stats["full"]
            outcomes[DIRECT] = stats["direct"]
        result["stops"][label] = outcomes
    result["trials_at_090"] = {}
    for name in methods:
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
    cli.add_argument(
        "--hard-entry-limit", action="store_true",
        help="Constrain every simulated normal-setup stop",
    )
    args = cli.parse_args()
    with threadpool_limits(1):
        result = report(args.data, args.replay, hard_entry_limit=args.hard_entry_limit)
        print(json.dumps(result, indent=2, allow_nan=False))
