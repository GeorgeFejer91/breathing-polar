# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare changing only the setup midpoint with refitting on the first normal/color instruction."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_curved_setup import block_changes, summarize
from benchmark_motion_agreement import paced_scores
from benchmark_paired_breaths import reserved_depth_by_pilot
from benchmark_paired_deviations import released_estimates
from benchmark_pilot_baselines import prepare_baselines
from benchmark_polar_correlation import balanced, load_trials
from benchmark_rest_breaks import rest_breaks
from benchmark_turn_levels import DIRECT, assess_trial, decompose
from benchmark_setup_tempo import HEIGHT_METRICS
from benchmark_timing_repeatability import score_timelines
from polar_repeat_setup import HZ
from polar_setup_tempo import normal_center_shift
from polar_stage_centers import PauseSetupTracker, components
from reconstruct_pilot_feedback import ROOT, read_recording
from threadpoolctl import threadpool_limits

ORIGINAL, OFFSET, REFIT = METHODS = (
    "original pause setup",
    "normal midpoint only",
    "normal full refit",
)
POOLED = "two normal pairs, midpoint only"
REPEAT_AXIS = "two normal pairs, repeat-adjusted sideways weight"
REPEATED = (OFFSET, POOLED, REPEAT_AXIS)


def cycle_endpoints(values):
    """Mean of the two cycles' 10th percentiles and mean of their 90th percentiles."""
    if values.shape != (20 * HZ,) or not np.isfinite(values).all():
        raise ValueError("Both ten-second setup cycles require 200 finite Polar ticks")
    return np.quantile(values.reshape(2, 10 * HZ), [0.10, 0.90], axis=1).mean(axis=1)


def repeat_sideways_weight(first, second, phases, prior):
    """Reduce movement between matched normal-breath phases using one frozen slope."""
    time_a, time_b = phases
    phase = time_a if time_a[0] >= time_b[0] else time_b
    phase = phase[
        (phase >= max(time_a[0], time_b[0])) & (phase <= min(time_a[-1], time_b[-1]))
    ]
    if len(phase) < 198:
        raise ValueError("The two 20-second setup pairs must cover the same cue phases")

    def at_phase(t, points):
        return np.column_stack([np.interp(phase, t, coord) for coord in points.T])

    dx, dy = (at_phase(time_b, second) - at_phase(time_a, first)).T
    penalty = 0.1 * (dx @ dx + dy @ dy)
    if penalty <= 1e-14:
        return prior
    return float((penalty * prior - dx @ dy) / (dy @ dy + penalty))


def repeat_waves(packet, xyz, anchors, clock, rest_period, cue_start, normals, ready):
    """Use two separate normal-depth setups. Fit no quantity to tracking samples."""
    if len(normals) != 2 or not (
        cue_start <= normals[0]
        and normals[0] + 20 <= normals[1]
        and normals[1] + 20 <= ready
    ):
        raise ValueError("Expected two disjoint normal setup pairs before tracking")
    tracker = PauseSetupTracker.fit(packet, xyz, anchors, clock, rest_period, cue_start)
    points, history = components(tracker, packet, xyz, clock)
    pairs = [(clock >= start) & (clock < start + 20) for start in normals]
    phases = [clock[use] - start for use, start in zip(pairs, normals, strict=True)]
    if any(
        len(times) != 200 or not np.isfinite(points[use]).all()
        for use, times in zip(pairs, phases, strict=True)
    ):
        raise ValueError("Both normal pairs need 200 fresh ticks")
    cues = [0.25 * np.sin(0.2 * np.pi * t) for t in phases]
    prior = float(tracker.direction[1])
    slope = repeat_sideways_weight(points[pairs[0]], points[pairs[1]], phases, prior)
    dynamic = history @ tracker.pause_taps

    def calibrated(weight):
        raw = points @ [1.0, weight] + dynamic
        level = 0.5 + tracker.pause_gain * (raw - tracker.pause_center)
        shifts = [
            normal_center_shift(level[use], cue)
            for use, cue in zip(pairs, cues, strict=True)
        ]
        return level, shifts

    parent, shifts = calibrated(prior)
    adjusted, new_shifts = calibrated(slope)
    values = (
        parent + shifts[0],
        parent + np.mean(shifts),
        adjusted + np.mean(new_shifts),
    )
    waves = {
        name: np.where(clock >= ready, wave, np.nan)
        for name, wave in zip(REPEATED, values, strict=True)
    }
    return waves, {
        "original_sideways_weight": prior,
        "two_repeat_weight": slope,
        "original_axis_shifts": shifts,
        "adjusted_axis_shifts": new_shifts,
    }


def repeated_report(data, replay):
    reserved = [t for t in load_trials(replay) if t.repeat in (5, 6)]
    released, columns = released_estimates(replay, reserved)
    params, attempts = {}, {}

    def from_timeline(t, pilot):
        normals = [w for w in t.windows if w[1] == "normal"][:2]
        if len(normals) != 2:
            raise ValueError("Expected two normal/color setup trials")
        waves, params[pilot] = repeat_waves(
            t.packet,
            t.xyz,
            t.range_setup,
            t.clock,
            t.periods["pre_baseline"],
            t.windows[0][-2],
            [w[-2] for w in normals],
            normals[-1][-1],
        )
        params[pilot]["setup_trial_numbers"] = [w[0] for w in normals]
        for n, ix in t.trial_indices(r for r in reserved if r.pilot == pilot).items():
            if n <= normals[-1][0]:
                raise ValueError("Reserved trial overlaps setup")
            attempts[pilot, n] = {m: w[ix] for m, w in waves.items()}
            if not np.allclose(
                attempts[pilot, n][OFFSET],
                released[pilot, n][:, columns.index("control_stage_normal_center")],
                atol=5.1e-7,
                rtol=0,
                equal_nan=True,
            ):
                raise ValueError(
                    "Initial normal midpoint disagrees with the released readout"
                )
        return waves

    result = score_timelines(
        data,
        replay,
        from_timeline,
        REPEATED,
        metrics=HEIGHT_METRICS,
        reserved_only=True,
    )
    result.update(
        setup=params,
        paired_depth=reserved_depth_by_pilot(reserved, attempts, REPEATED)["both"],
    )
    return result


def readouts(
    packet, xyz, anchors, clock, rest_period, original_start, normal_start, normal_end
):
    if normal_start < original_start or normal_end < normal_start + 20:
        raise ValueError(
            "The normal trial must follow the original setup start and contain both cycles"
        )

    def fit(start):
        tracker = PauseSetupTracker.fit(packet, xyz, anchors, clock, rest_period, start)
        tilt, history = components(tracker, packet, xyz, clock)
        raw = tilt @ tracker.direction + history @ tracker.pause_taps
        level = 0.5 + tracker.pause_gain * (raw - tracker.pause_center)
        return tracker, level

    old, parent = fit(original_start)
    original_setup = (clock >= original_start) & (clock < original_start + 20)
    normal_setup = (clock >= normal_start) & (clock < normal_start + 20)
    expected = 0.25 * np.sin(0.2 * np.pi * (clock[normal_setup] - normal_start))
    shift = normal_center_shift(parent[normal_setup], expected)
    center = old.pause_center - shift / old.pause_gain
    if normal_start == original_start:
        if abs(shift) > 1e-12:
            raise ValueError(
                "The original and replacement midpoint disagree on identical setup data"
            )
        # Identical calibrations can differ only in the last bit of the matrix computation.
        center, shift = old.pause_center, 0.0
        new, proposed = old, parent
    else:
        new, proposed = fit(normal_start)
    ready = clock >= normal_end
    waves = {
        n: np.where(ready, wave, np.nan)
        for n, wave in zip(METHODS, (parent, parent + shift, proposed), strict=True)
    }
    params = {
        "original_gain": old.pause_gain,
        "refit_gain": new.pause_gain,
        "original_center": old.pause_center,
        "normal_center_on_original_axis": center,
        "refitted_axis_center": new.pause_center,
        "output_shift": shift,
        "original_output_anchors": cycle_endpoints(parent[original_setup]).tolist(),
    }
    return waves, params


def turn_heights(trials, attempts):
    values = [
        assess_trial(
            t.references[t.score_span, 1],
            np.column_stack(
                [attempts[t.pilot, t.number][m][t.score_span] for m in METHODS]
            ),
        )
        for t in trials
    ]
    direct, paired, counts = (np.asarray(field) for field in zip(*values, strict=True))
    out = {}
    for label, pilots in (("1", (1,)), ("2", (2,)), ("balanced", (1, 2))):
        ix = [i for i, t in enumerate(trials) if t.pilot in pilots]
        summary = balanced(direct, trials, ix)
        combined = balanced(paired[:, 2], trials, ix)
        out[label] = {
            "peaks_troughs_rises_falls": counts[ix].sum(axis=0).tolist(),
            "methods": {
                m: {
                    "all_turns": dict(zip(DIRECT, summary[j].tolist(), strict=True)),
                    "eligible_pairs": decompose(combined[j]),
                }
                for j, m in enumerate(METHODS)
            },
        }
    return out


def report(data, replay):
    trials = load_trials(replay)
    reserved = [t for t in trials if t.repeat in (5, 6)]
    released, columns = released_estimates(replay, reserved)
    setups, attempts, post = {}, {}, []
    rests = {"first_break": [], "later_rest": []}
    for pilot, file in enumerate(sorted(data.glob("*/metadata.json")), 1):
        streams = read_recording(file.parent)
        t, belt = prepare_baselines(streams)
        first = t.windows[0]
        normal = next(w for w in t.windows if w[1] == "normal")
        local = [r for r in trials if r.pilot == pilot and r.number > normal[0]]
        if any(r.number <= normal[0] for r in reserved if r.pilot == pilot):
            raise ValueError("A reserved trial precedes the end of the normal setup")
        waves, info = readouts(
            t.packet,
            t.xyz,
            t.range_setup,
            t.clock,
            t.periods["pre_baseline"],
            first[-2],
            normal[-2],
            normal[-1],
        )
        post.extend(local)
        for n, ix in t.trial_indices(local).items():
            attempts[pilot, n] = {m: w[ix] for m, w in waves.items()}
        ticks = []
        for r in reserved:
            if r.pilot == pilot:
                w = attempts[pilot, r.number][ORIGINAL]
                if not np.allclose(
                    w,
                    released[pilot, r.number][:, columns.index("control_stage_pause")],
                    atol=5.1e-7,
                    rtol=0,
                    equal_nan=True,
                ):
                    raise ValueError(
                        "The comparison failed to reproduce the released pause tracker"
                    )
                ticks.extend(w[r.score_span])
        ticks = np.asarray(ticks)
        lo, hi = info["original_output_anchors"]
        counts = [
            int((ticks < lo).sum()),
            int(((ticks >= lo) & (ticks <= hi)).sum()),
            int((ticks > hi).sum()),
        ]
        setups[pilot] = {
            **info,
            "original_condition": first[1],
            "normal_trial": normal[0],
            "post_setup_trials": len(local),
            "reserved_ticks_below_within_above_setup": counts,
            "reserved_fractions_below_within_above_setup": (
                np.array(counts) / len(ticks)
            ).tolist(),
        }
        blocks = [
            (n, a, b)
            for n, a, b, _ in rest_breaks(
                *streams["markers"][:2], t.windows, streams["stim"][0]
            )
        ]
        bank = np.column_stack([waves[m] for m in METHODS])
        for block, a, b in [*blocks, ("final", *t.periods["post_baseline"])]:
            if a >= normal[-1]:
                rests["first_break" if block == 9 else "later_rest"].extend(
                    block_changes(
                        pilot,
                        block,
                        a,
                        b,
                        t.clock,
                        belt,
                        bank,
                        streams["Respiration"][0],
                        t.packet,
                    )
                )
    if len(setups) != 2 or len(reserved) != 24:
        raise ValueError(
            "Expected 24 fully post-setup reserved trials from both original pilots"
        )
    return {
        "protocol": "Fixed comparison after completion of each wearer's first normal/color trial. Polar alone supplies all estimates. The normal cue is used for setup only. Heights are in original setup spans.",
        "setup": setups,
        "other_later_paced": paced_scores(
            [t for t in post if t.repeat <= 4], attempts, METHODS
        ),
        "reserved_paced": paced_scores(reserved, attempts, METHODS),
        "reserved_heights": turn_heights(reserved, attempts),
        "uncued": {
            split: {
                str(p): summarize(
                    [r for r in rows if p == "both" or r["pilot"] == p], METHODS
                )
                for p in (1, 2, "both")
            }
            for split, rows in rests.items()
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    cli.add_argument(
        "--two-normal-pairs",
        action="store_true",
        help="Fit a sideways correction across two separate normal-depth setups",
    )
    args = cli.parse_args()
    with threadpool_limits(1):
        compare = repeated_report if args.two_normal_pairs else report
        print(json.dumps(compare(args.data, args.replay), indent=2, allow_nan=False))
