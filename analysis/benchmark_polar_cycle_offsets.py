# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8", "pandas==3.0.1"]
# ///
"""Benchmark fixed offsets inferred when both Polar turns move together."""

import argparse
import json
from itertools import pairwise, product
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import BASE, choose, read_pilots, summarize
from benchmark_packet_coupling import pace_in_pilot_rests
from benchmark_polar_error_timescales import block_selection
from benchmark_polar_pose_steps import (
    HALF_STEP_METHOD,
    pose_replay_episodes,
    pose_replay_inputs,
)
from benchmark_quiet_levels import PRIMARY
from benchmark_streaming_turns import ReversalDetector
from polar_pose_step import HALF_STEP_THRESHOLD, MAX_TICK_GAP_S, pose_steps
from polar_repeat_setup import HZ
from reconstruct_pilot_feedback import ROOT
from threadpoolctl import threadpool_limits

REVERSAL = 0.15
FRACTIONS = (0.25, 0.50, 1.00)
CONFIGS = (
    *product((0.25, 0.45, 0.90), FRACTIONS, (True,)),
    *product((0.25,), FRACTIONS, (False,)),
)
TURN_CONFIGS = (
    *product((0.25, 0.45), FRACTIONS, (True,)),
    *product((0.25,), FRACTIONS, (False,)),
)
NAMES = (
    BASE,
    HALF_STEP_METHOD,
    *(
        f"{'matched swing' if match_swing else 'midpoint only'} · {side:.2f} · {fraction:.2f}"
        for side, fraction, match_swing in CONFIGS
    ),
    *(
        f"turn pair {'matched swing' if match_swing else 'midpoint only'} · {side:.2f} · {fraction:.2f}"
        for side, fraction, match_swing in TURN_CONFIGS
    ),
)


def observed_turns(time, height, side):
    """Keep confirm times and segment boundaries for observed Polar reversals."""
    detector = ReversalDetector(REVERSAL)
    last = -np.inf
    tracking = False
    segment = 0
    for i, (stamp, level, lateral) in enumerate(zip(time, height, side, strict=True)):
        present = np.isfinite(level) and np.isfinite(lateral)
        if stamp - last > MAX_TICK_GAP_S or not present:
            detector.reset()
            tracking = False
        last = stamp
        if not present:
            continue
        if not tracking:
            segment += 1
            tracking = True
        event = detector.step(i, level)
        if event is not None:
            yield (*event, segment)


def confirmed_cycles(height, side, turns):
    """Yield the latest complete trough–peak–trough pattern on its confirmation tick."""
    previous_segment = 0
    opening = peak = None
    for kind, turn, confirmed, segment in turns:
        if segment != previous_segment:
            opening = peak = None
            previous_segment = segment
        if kind == "peak":
            peak = turn
            continue
        if opening is not None and peak is not None:
            low_height = (height[opening] + height[turn]) / 2
            low_side = (side[opening] + side[turn]) / 2
            yield (
                confirmed,
                segment,
                np.array([[low_height, height[peak]], [low_side, side[peak]]]),
            )
        opening, peak = turn, None


def confirmed_turn_pairs(height, side, turns):
    """Report one observed high and low whenever the latest opposite turn confirms."""
    for (before, i, _, segment), (_, j, confirmed, current_segment) in pairwise(turns):
        if segment == current_segment:
            low, high = (i, j) if before == "trough" else (j, i)
            samples = [low, high]
            yield confirmed, segment, np.array([height[samples], side[samples]])


def candidate_offset(previous, current, coupling, minimum, *, match_swing):
    """A change in breath swing or its sideways shape is evidence against an offset."""
    delta_h, delta_side = current - previous
    h, lateral = delta_h.mean(), delta_side.mean()
    predicted = coupling * lateral
    if (
        abs(lateral) < minimum
        or abs(predicted) < 0.05
        or not 0.5 <= h / predicted <= 1.5
    ):
        return None
    if match_swing and (
        abs(delta_h[1] - delta_h[0]) > max(0.08, 0.35 * abs(h))
        or abs(delta_side[1] - delta_side[0]) > max(0.20, 0.40 * abs(lateral))
    ):
        return None
    return predicted


def cycle_offset(len_ticks, cycles, coupling, minimum, *, match_swing=True):
    """Hold the accepted offset between cycles, including gaps and steady breaths."""
    output = np.zeros(len_ticks)
    reference = None
    previous_segment = 0
    applied = 0.0
    cursor = 0
    updates = []
    for tick, segment, current in cycles:
        if segment != previous_segment:
            reference = current
            previous_segment = segment
            continue
        estimated = candidate_offset(
            reference, current, coupling, minimum, match_swing=match_swing
        )
        if estimated is not None:
            output[cursor:tick] = applied
            applied += estimated
            reference = current
            cursor = tick
            updates.append(tick)
    output[cursor:] = applied
    return output, updates


def episode_bank(time, height, side, anchor, coupling):
    offsets, changes = pose_steps(
        side, anchor, HALF_STEP_THRESHOLD, height=height, coupling=coupling
    )
    turns = tuple(observed_turns(time, height, side))
    cycles = tuple(confirmed_cycles(height, side, turns))
    pairs = tuple(confirmed_turn_pairs(height, side, turns))
    bank = [height, height - 0.5 * (offsets - anchor) * coupling]
    counts = [0, len(changes)]
    for settings, descriptors in ((CONFIGS, cycles), (TURN_CONFIGS, pairs)):
        corrections = {
            (minimum, match_swing): cycle_offset(
                len(height), descriptors, coupling, minimum, match_swing=match_swing
            )
            for minimum, match_swing in dict.fromkeys(
                (minimum, match) for minimum, _, match in settings
            )
        }
        for minimum, fraction, match_swing in settings:
            correction, updates = corrections[minimum, match_swing]
            bank.append(height - fraction * correction)
            counts.append(len(updates))
    available = {
        name: [after[0] for before, after in pairwise(items) if before[1] == after[1]]
        for name, items in (("complete_cycle", cycles), ("paired_turns", pairs))
    }
    available["each_turn"] = [confirmed for _, _, confirmed, _ in turns]
    return np.column_stack(bank), np.array(counts), available


def oracle_offsets(polar, reference, positions):
    """Bound signed r if hindsight could choose an offset at each available tick."""
    cuts = np.unique(np.r_[0, positions, len(polar)]).astype(int)
    polar = polar - polar.mean()
    reference = reference - reference.mean()
    energy = reference @ reference
    if not energy:
        raise ValueError("The offset bound requires a varying reference")

    def means(values):
        return np.repeat([values[a:b].mean() for a, b in pairwise(cuts)], np.diff(cuts))

    ref_block = means(reference)
    within_polar = polar - means(polar)
    within_ref = reference - ref_block
    fixed_energy = within_polar @ within_polar
    aligned_energy = (
        max(0, within_polar @ within_ref) ** 2 / fixed_energy if fixed_energy else 0
    )
    return float(
        np.sqrt(np.clip((aligned_energy + ref_block @ ref_block) / energy, 0, 1))
    )


def report(data, replay):
    episode_counts = {"trial": [], "rest": []}
    slow_errors = []
    eligible_ticks = {}
    reserved_bounds = {"complete_cycle": [], "paired_turns": [], "each_turn": []}
    reserved_opportunities = []
    changed_trials = np.zeros(len(NAMES), dtype=int)

    def build(streams, timeline, parent, tracker, settings):
        fixed, axis, coupling = pose_replay_inputs(
            streams, timeline, parent, tracker, settings
        )
        eligible_ticks.clear()
        bank = np.repeat(fixed[:, None], len(NAMES), axis=1)
        for kind, identifier, take, rest in pose_replay_episodes(
            streams, timeline, fixed, axis
        ):
            anchor = float(np.median(axis[rest]))
            wave, counts, available = episode_bank(
                timeline.clock[take], fixed[take], axis[take], anchor, coupling
            )
            bank[take] = wave
            episode_counts[kind].append(counts)
            if kind == "trial":
                eligible_ticks[identifier] = {
                    kind: take.start + np.asarray(positions, dtype=int)
                    for kind, positions in available.items()
                }
        return bank

    def observe(trial, ticks, reference, wave):
        if trial.repeat >= 5:
            time = trial.elapsed_ms[trial.score_span] / 1000
            keep = block_selection(time, reference, wave[:, 0], 0).ravel()
            means = (
                (wave[keep] - reference[keep, None])
                .reshape(-1, HZ, len(NAMES))
                .mean(axis=1)
            )
            slow_errors.append((trial.pilot, np.mean(means**2, axis=0)))
            changed_trials[:] += np.any(wave != wave[:, :1], axis=0)
            available = eligible_ticks.get(trial.number, {})
            for kind, bounds in reserved_bounds.items():
                positions = np.searchsorted(ticks, available.get(kind, []))
                if kind == "complete_cycle":
                    reserved_opportunities.append(
                        int(
                            np.count_nonzero((positions > 0) & (positions < len(ticks)))
                        )
                    )
                bounds.append(
                    (trial.pilot, oracle_offsets(wave[:, 0], reference, positions))
                )

    pilots = read_pilots(
        data,
        replay,
        build,
        chronological=True,
        observe_trial=observe,
        fixed_columns=range(len(NAMES)),
    )
    development, _ = summarize(pilots, True, names=NAMES)
    selected, eligible = choose(development, names=NAMES)
    scores, rests = summarize(pilots, False, names=NAMES)
    slow_rmse = np.sqrt(
        np.mean(
            [
                np.mean([error for p, error in slow_errors if p == pilot], axis=0)
                for pilot in (1, 2)
            ],
            axis=0,
        )
    )
    quiet_mae = np.concatenate([r["errors"] for r in rests])
    quiet_motion = np.concatenate([r["motion"] for r in rests])
    for i, name in enumerate(NAMES):
        scores[name]["quiet_pass"] = int(
            np.sum((quiet_mae[:, i] <= PRIMARY) & (quiet_motion[:, i] <= PRIMARY))
        )
        scores[name]["pace"] = pace_in_pilot_rests(rests, i)
        scores[name]["one_second_rmse"] = float(slow_rmse[i])
        scores[name]["changed_reserved_trials"] = int(changed_trials[i])
        scores[name]["episodes_with_offset_changes"] = {
            kind: sum(int(c[i] > 0) for c in groups)
            for kind, groups in episode_counts.items()
        }
    return {
        "development_trials": sum(
            repeat < 5 for paced, _ in pilots for repeat, _ in paced
        ),
        "reserved_trials": len(slow_errors),
        "selected": selected,
        "eligible": eligible,
        "offset_bounds": {
            kind: {
                "mean_signed_r": float(
                    np.mean(
                        [
                            np.mean([bound for p, bound in bounds if p == pilot])
                            for pilot in (1, 2)
                        ]
                    )
                ),
                "trials_that_can_reach_0_90": int(
                    sum(bound >= 0.90 for _, bound in bounds)
                ),
            }
            for kind, bounds in reserved_bounds.items()
        },
        "reserved_trials_with_an_update_opportunity": int(
            np.count_nonzero(reserved_opportunities)
        ),
        "best_reserved_cycle_offset": max(
            NAMES[2 : 2 + len(CONFIGS)], key=lambda n: scores[n]["paced"]["r"]
        ),
        "best_reserved_turn_pair_offset": max(
            NAMES[2 + len(CONFIGS) :], key=lambda n: scores[n]["paced"]["r"]
        ),
        "scores": scores,
        "simulation": simulation(),
    }


def simulation():
    time = np.arange(900) / HZ
    turns = np.array(
        [
            0,
            3,
            5,
            6.8,
            10.1,
            12.6,
            14.8,
            17.4,
            20.0,
            23.2,
            25,
            26.8,
            30,
            32,
            34.1,
            36.2,
            39.5,
            41.5,
            43.8,
            47,
            49.2,
            51.8,
            55,
            58,
            60.2,
            62.3,
            65.2,
            67,
            69.8,
            72.9,
            75.5,
            84,
        ]
    )
    depth = np.interp(time, turns, np.where(np.arange(len(turns)) % 2, 0.93, 0.25))
    depth[time >= 76] = 1.40
    depth[time >= 79] += 0.12
    depth[time >= 84] = -0.30
    lean = np.interp(time, [20, 34, 84], [0, 1.2, 1.2])
    cases = {
        "gradual lean": (depth, depth + 0.8 * lean, lean),
        "deliberate shift without a lean": (
            depth + 0.8 * lean,
            depth + 0.8 * lean,
            np.zeros_like(lean),
        ),
        "deliberate shift with an indistinguishable sideways change": (
            depth + 0.8 * lean,
            depth + 0.8 * lean,
            lean,
        ),
    }
    result = {}
    for label, (reference, observed, side) in cases.items():
        bank, changes, _ = episode_bank(time, observed, side, 0, 0.8)
        held = (time >= 79) & (time < 83)
        held_low = (time >= 85) & (time < 89)
        rest = bank[held]
        transition = np.searchsorted(time, (78.8, 79.6))
        result[label] = {
            name: {
                "changes": int(changes[i]),
                "later_held_median_error": float(
                    np.median(rest[:, i] - reference[held])
                ),
                "later_held_width": float(np.ptp(rest[:, i])),
                "low_held_median_error": float(
                    np.median(bank[held_low, i] - reference[held_low])
                ),
                "low_held_width": float(np.ptp(bank[held_low, i])),
                "deliberate_held_rise": float(np.diff(bank[transition, i])[0]),
            }
            for i, name in enumerate(NAMES)
        }
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
