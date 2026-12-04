# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Test shorter memory or movement-limited timing in the pause-trained Polar estimator."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_motion_agreement import paced_scores
from benchmark_paired_breaths import reserved_depth_by_pilot
from benchmark_paired_deviations import released_estimates
from benchmark_polar_correlation import load_trials
from benchmark_polar_only import spans
from benchmark_setup_tempo import HEIGHT_METRICS, simulated, simulated_box
from benchmark_timing_repeatability import score_timelines
from benchmark_volitional_feedback import OUTCOMES, vernier_scores
from polar_repeat_setup import DELAYS, HZ, two_cycle_scale
from polar_setup_tempo import normal_center_shift, training_view
from polar_stage_centers import PauseSetupTracker, components
from reconstruct_pilot_feedback import ROOT
from test_stage_centers import fixture
from threadpoolctl import threadpool_limits

PARENT, SHORT, MEDIUM = METHODS = (
    "2.0 s published",
    "0.4 s primary",
    "0.8 s secondary",
)
CAPS = {PARENT: 20, SHORT: 6, MEDIUM: 10}
TRAVEL_WINDOWS = {"0.8 s recent travel": 8, "1.2 s recent travel": 12}


def simulated_steps(*, travel_budget=False):
    """Command two small then two large held angles. Measure crossings and final settling at 10 Hz."""
    packet, xyz, anchors, clock, rest, start = fixture()
    steps = (
        (24, 0.007),
        (28, 0),
        (32, -0.007),
        (36, 0),
        (40, 0.095),
        (44, -0.095),
        (48, 0),
    )
    angle = np.zeros(len(packet))
    for onset, theta in steps:
        angle[packet >= onset] = theta
    active = packet >= start + 20
    xyz[active] = np.column_stack(
        (np.sin(angle[active]), np.zeros(active.sum()), np.cos(angle[active]))
    )
    waves, _ = readouts(
        packet, xyz, anchors, clock, rest, start, travel_budget=travel_budget
    )
    results = {m: [] for m in waves}
    for m, wave in waves.items():
        for onset, theta in steps:
            mask = (clock >= onset) & (clock < onset + 4)
            rel = clock[mask] - onset
            x = wave[mask]
            prior = wave[np.flatnonzero(clock < onset)[-1]]
            target = x[-1]
            progress = (x - prior) / (target - prior)
            outside = np.flatnonzero(np.abs(1 - progress) > 0.10)
            results[m].append(
                {
                    "at_s": onset,
                    "angle_rad": theta,
                    "end_level": float(target),
                    "delta_level": float(target - prior),
                    "first_90pct_s": float(rel[np.flatnonzero(progress >= 0.9)[0]]),
                    "settled_within_10pct_s": float(rel[outside[-1] + 1])
                    if len(outside)
                    else 0.0,
                    "peak_overshoot_fraction": float(max(0.0, progress.max() - 1)),
                }
            )
    return results


def restricted_fits(samples, cue, direction):
    """Use identical real and pause-augmented training rows, restricting only the retained regressors."""
    if samples.shape != (20 * HZ, 2) or cue.shape != (20 * HZ,):
        raise ValueError("Both ten-second setup breaths are required")
    ticks = np.arange(len(cue))
    copies = np.ones(len(cue), dtype=int)
    for cycle in np.array_split(ticks, 2):
        copies[cycle[[np.argmax(cue[cycle]), np.argmin(cue[cycle])]]] += 4 * HZ
    real_cov, real_rhs = training_view(samples, cue, direction)
    held_cov, held_rhs = training_view(
        np.repeat(samples, copies, axis=0), np.repeat(cue, copies), direction
    )
    full_cov, full_rhs = (real_cov + held_cov) / 2, (real_rhs + held_rhs) / 2
    result = {}
    for name, cap in CAPS.items():
        count = 2 * sum(lag <= cap for lag in DELAYS)
        cov = full_cov[:count, :count]
        ridge = max(1e-10 / (len(samples) - max(DELAYS)), 0.03 * np.trace(cov))
        result[name] = np.linalg.solve(cov + ridge * np.eye(count), full_rhs[:count])
    return result


def limit_by_travel(direct, timing, steps):
    """Bound timing by the direct tilt range from tick t-steps through the current tick."""
    limited = np.full_like(timing, np.nan)
    for part in spans(np.isfinite(direct) & np.isfinite(timing)):
        # Repeated initial values provide the available range after each gap.
        padded = np.pad(direct[part], (steps, 0), mode="edge")
        window = np.lib.stride_tricks.sliding_window_view(padded, steps + 1)
        budget = np.ptp(window, axis=1)
        motion = timing[part]
        limited[part] = np.divide(
            motion * budget,
            np.hypot(motion, budget),
            out=np.zeros_like(motion),
            where=budget > 0,
        )
    return limited


def readouts(
    packet,
    xyz,
    anchors,
    clock,
    rest_period,
    cue_start,
    normal_start=None,
    ready=None,
    *,
    travel_budget=False,
):
    if normal_start is None:
        normal_start = cue_start
    if ready is None:
        ready = normal_start + 20
    if not cue_start <= normal_start <= ready - 20:
        raise ValueError("Both setup pairs must be complete before tracking")
    tracker = PauseSetupTracker.fit(packet, xyz, anchors, clock, rest_period, cue_start)
    points, history = components(tracker, packet, xyz, clock)
    direct = points @ tracker.direction
    cued = (clock >= cue_start) & (clock < cue_start + 20)
    normal = (clock >= normal_start) & (clock < normal_start + 20)
    cue = 0.25 * np.sin(0.2 * np.pi * (clock[cued] - cue_start))
    next_cue = 0.25 * np.sin(0.2 * np.pi * (clock[normal] - normal_start))
    if travel_budget:
        original = history @ tracker.pause_taps
        timing = {PARENT: original}
        for name, steps in TRAVEL_WINDOWS.items():
            timing[name] = limit_by_travel(direct, original, steps)
    else:
        taps = restricted_fits(points[cued], cue, tracker.direction)
        np.testing.assert_allclose(taps[PARENT], tracker.pause_taps, rtol=0, atol=1e-12)
        timing = {name: history[:, : len(fit)] @ fit for name, fit in taps.items()}
    waves, params = {}, {}
    for name, motion in timing.items():
        raw = direct + motion
        gain, midpoint = two_cycle_scale(raw[cued], cue)
        if gain is None or not np.isfinite(gain) or gain <= 0:
            raise ValueError(f"{name} setup gain was unresolved")
        level = 0.5 + gain * (raw - midpoint)
        shift = normal_center_shift(level[normal], next_cue)
        waves[name] = np.where(clock >= ready, level + shift, np.nan)
        params[name] = {
            "gain": float(gain),
            "normal_shift": shift,
            "lags_s": [v / HZ for v in DELAYS if v <= CAPS.get(name, max(DELAYS))],
        }
        if name in TRAVEL_WINDOWS:
            params[name]["travel_window_s"] = TRAVEL_WINDOWS[name] / HZ
    return waves, params


def report(data, replay, *, travel_budget=False):
    methods = (PARENT, *TRAVEL_WINDOWS) if travel_budget else METHODS
    available = load_trials(replay)
    trials = [t for t in available if t.repeat in (5, 6)]
    development = [t for t in available if travel_budget and t.repeat in (3, 4)]
    released, names = released_estimates(replay, trials + development)
    idx = names.index("control_stage_normal_center")
    attempts, setup = {}, {}

    def timeline(t, pilot):
        normal = next(w for w in t.windows if w[1] == "normal")
        waves, setup[pilot] = readouts(
            t.packet,
            t.xyz,
            t.range_setup,
            t.clock,
            t.periods["pre_baseline"],
            t.windows[0][-2],
            normal[-2],
            normal[-1],
            travel_budget=travel_budget,
        )
        selected = trials + [r for r in development if r.number > normal[0]]
        for n, ix in t.trial_indices(r for r in selected if r.pilot == pilot).items():
            attempts[pilot, n] = {m: w[ix] for m, w in waves.items()}
            np.testing.assert_allclose(
                waves[PARENT][ix], released[pilot, n][:, idx], rtol=0, atol=5.1e-7
            )
        return waves

    result = score_timelines(
        data, replay, timeline, methods, metrics=HEIGHT_METRICS, reserved_only=True
    )
    if travel_budget:
        eligible = [t for t in development if (t.pilot, t.number) in attempts]
        result["development_paced"] = paced_scores(
            eligible, attempts, methods, metrics=HEIGHT_METRICS
        )
    hits = np.zeros(len(methods), dtype=int)
    for t in trials:
        span = t.score_span
        scores = vernier_scores(
            t.references[span, 1],
            np.column_stack([attempts[t.pilot, t.number][m][span] for m in methods]),
        )
        hits += scores[:, OUTCOMES.index("r")] >= 0.9
    result["reserved_trials_at_090"] = dict(zip(methods, hits.tolist(), strict=True))
    groups = reserved_depth_by_pilot(trials, attempts, methods)
    result["paired_depth"] = {
        group: {
            m: {
                "at_belt_turns": row["at_belt_turns"],
                "at_own_turns": row["at_own_turns"]["depth"],
            }
            for m, row in methods.items()
        }
        for group, methods in groups.items()
    }

    def known_input(*args):
        return readouts(*args, travel_budget=travel_budget)[0]

    return {
        **result,
        "setup": setup,
        "simulated": simulated(known_input),
        "simulated_box": simulated_box(known_input),
        "simulated_four_second_steps": simulated_steps(travel_budget=travel_budget),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    cli.add_argument(
        "--travel-budget",
        action="store_true",
        help="Limit the full timing term by recent measured direct tilt excursion.",
    )
    args = cli.parse_args()
    with threadpool_limits(1):
        print(
            json.dumps(
                report(args.data, args.replay, travel_budget=args.travel_budget),
                indent=2,
                allow_nan=False,
            )
        )
