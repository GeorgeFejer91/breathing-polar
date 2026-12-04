# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare packet-motion gating and smaller delivery bundles on the same recorded H10 samples."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import (
    BASE,
    choose,
    read_pilots,
    summarize,
    uncued_pace,
)
from benchmark_marked_rest_offset import interval
from benchmark_polar_correlation import load_trials
from benchmark_polar_only import packet_grid
from benchmark_stop_training import stop_features
from benchmark_turn_stops import hold_metrics, summarize as summarize_stops, turns_for
from polar_repeat_setup import MAX_AGE
from polar_stage_centers import components, packet_static_level
from reconstruct_pilot_feedback import PACKET_SAMPLES, ROOT
from threadpoolctl import threadpool_limits

BUNDLES = (18, 12, 6, 1)
GATE_SETTINGS = tuple(product((1, 2, 3), (0, 0.25, 1)))
GATE_NAMES = tuple(
    f"packet motion {count}, floor {floor:g}" for count, floor in GATE_SETTINGS
)
CAUSAL = (BASE, "current packet height", *GATE_NAMES)
COUNTERFACTUAL = tuple(f"{10 * size} ms delivery" for size in BUNDLES)
REFITTED = tuple(f"{name}, timing refit" for name in COUNTERFACTUAL)
NAMES = (*CAUSAL, *COUNTERFACTUAL, *REFITTED)


def rebundle(stamps, raw_mg, count, *, spread_overlaps=False):
    """Make earlier releases from one recording without moving samples across gaps.

    At an overlap, the new release may not precede the previous recorded packet
    end. Co-timed releases keep the newest samples in acquisition order.
    """
    times = np.asarray(stamps, dtype=float).reshape(-1, PACKET_SAMPLES)
    if count < 1 or PACKET_SAMPLES % count or not len(times):
        raise ValueError("Bundle size must divide the original packet")
    raw = np.asarray(raw_mg, dtype=float)
    if (
        raw.shape != (times.size, 3)
        or not np.isfinite(raw).all()
        or not np.allclose(np.diff(times, axis=1), 0.01, rtol=0, atol=1e-6)
        or np.any(np.diff(times[:, -1]) <= 0)
    ):
        raise ValueError("Expected complete ordered 100 Hz Polar packets")
    declared = times[:, count - 1 :: count].ravel()
    if spread_overlaps:
        # Sensitivity to the unknown acquisition times inside an overlap.
        # Fit the 36 samples into the measured interval between ends, keeping
        # its endpoints and preserving all gaps longer than one packet.
        ends = times[:, -1]
        period = np.r_[0.36, np.minimum(0.36, np.diff(ends))]
        fractions = np.arange(PACKET_SAMPLES - count, -1, -count) / PACKET_SAMPLES
        declared = (ends[:, None] - period[:, None] * fractions).ravel()
    release = np.maximum.accumulate(declared)
    use = np.r_[release[1:] > release[:-1], True]
    indices = np.arange(count - 1, len(raw), count)[use]
    first = indices // PACKET_SAMPLES * PACKET_SAMPLES
    # Contiguous native samples may contribute their values to the trailing
    # average. A stale boundary never contributes earlier samples.
    gap = np.r_[True, np.diff(times[:, -1]) > MAX_AGE]
    oldest = np.maximum(indices - 11, 0)
    oldest = np.where(gap[first // PACKET_SAMPLES], np.maximum(oldest, first), oldest)
    totals = np.vstack((np.zeros((1, 3)), np.cumsum(raw, axis=0)))
    means = (totals[indices + 1] - totals[oldest]) / (
        1000 * (indices - oldest + 1)[:, None]
    )
    return release[use], means, int(np.count_nonzero(release != declared))


def motion_gate(packet, height, count, floor):
    """Only consistent recent movement keeps the timing correction active."""
    dx = np.diff(height, prepend=height[0])
    gaps = np.r_[True, np.diff(packet) > MAX_AGE]
    dx[gaps] = 0
    i = np.arange(len(dx))
    run = np.maximum.accumulate(np.where(gaps, i, 0))
    start = np.maximum(run, i - count + 1)
    total = np.r_[0.0, np.cumsum(abs(dx))]
    net = np.r_[0.0, np.cumsum(dx)]
    traveled = total[i + 1] - total[start]
    displaced = abs(net[i + 1] - net[start])
    coherence = np.divide(
        displaced, traveled, out=np.zeros_like(dx), where=traveled > 0
    )
    change = np.divide(
        abs(dx), abs(dx) + floor, out=np.zeros_like(dx), where=abs(dx) > 0
    )
    return np.clip(coherence, 0, 1) * change


def phase_components(tracker, packet, xyz, clock):
    """Replay the same geometry after changing the release times."""
    points, history = components(tracker, packet, xyz, clock)
    direct = (
        0.5
        + tracker.normal_shift
        + tracker.pause_gain * (points @ tracker.direction - tracker.pause_center)
    )
    return direct, tracker.pause_gain * history


def reestimate_taps(tracker, clock, start, direct, timing_inputs):
    """Fit only the timing to two normal setup breaths under the modeled delivery."""
    setup = interval(clock, start, start + 20)
    cue = 0.5 + 0.25 * np.sin(2 * np.pi * 0.1 * (clock[setup] - start))
    y = cue - direct[setup]
    x = timing_inputs[setup]
    y -= y.mean()
    x = x - x.mean(axis=0)
    covariance = x.T @ x
    ridge = max(1e-10, 0.03 * np.trace(covariance))
    prior = tracker.pause_taps
    return np.linalg.solve(
        covariance + ridge * np.eye(len(prior)), x.T @ y + ridge * prior
    )


def observed_stops(timeline, tracker, trials, gain, bank, gates):
    """Use recorded history up to each turn, then send identical packets again."""
    t = timeline
    indices = t.trial_indices(trials)
    turns = [
        indices[trial.number][idx] for trial in trials for _, _, idx in turns_for(trial)
    ]
    raw, history, steady = stop_features(tracker, t.packet, t.xyz, t.clock, turns)
    static = gain * (
        0.5
        + tracker.normal_shift
        + tracker.pause_gain * (steady - tracker.pause_center)
    )
    full = gain * (
        0.5
        + tracker.normal_shift
        + tracker.pause_gain
        * (raw + history @ tracker.pause_taps - tracker.pause_center)
    )
    latest = np.searchsorted(t.packet, t.clock[turns], side="right") - 1
    # A new repeat arrives after this modeled turn, at one nominal packet
    # period from the original end, or at the next tick if that time passed.
    stamp = t.clock[turns]
    next_repeat = np.maximum(stamp + 0.1, t.packet[latest] + 0.36)
    hold_offsets = np.arange(full.shape[1]) / 10
    active = hold_offsets[None, :] < (next_repeat - stamp)[:, None] - 1e-10
    dynamic = (full - static[:, None]) * active
    wave = np.stack(
        (
            full,
            np.broadcast_to(static[:, None], full.shape),
            *(
                static[:, None] + dynamic * gate[:, None]
                for gate in gates[latest, 1:].T
            ),
        ),
        axis=-1,
    )
    np.testing.assert_allclose(
        wave[:, 0], bank[turns, : len(CAUSAL)], atol=1e-10, rtol=0
    )
    rows = []
    for stop, final in zip(wave, static, strict=True):
        metric = hold_metrics(stop, final)
        rows.append(
            {
                name: {
                    key: float(values[i]) if np.isfinite(values[i]) else None
                    for key, values in metric.items()
                }
                for i, name in enumerate(CAUSAL)
            }
        )
    return rows


def levels(streams, timeline, tracker, parent, settings, *, spread_overlaps):
    packet, xyz, clock = timeline.packet, timeline.xyz, timeline.clock
    start = timeline.windows[settings["gain_setup_trial"] - 1][-2]
    gain = settings["gain"]
    height = gain * packet_static_level(tracker, xyz)
    setup = (packet >= start) & (packet < start + 20)
    movement_scale = float(np.median(abs(np.diff(height[setup]))))
    if not np.isfinite(movement_scale) or movement_scale <= 0:
        raise ValueError("The setup has no usable change between packets")
    gates = np.column_stack(
        (
            height,
            *(
                motion_gate(packet, height, count, fraction * movement_scale)
                for count, fraction in GATE_SETTINGS
            ),
        )
    )
    at, fresh, _ = packet_grid(packet, gates, clock, max_age=MAX_AGE)
    static = np.where(fresh & np.isfinite(parent), at[:, 0], np.nan)
    full = gain * parent
    bank = [full, static]
    bank.extend(static + weight * (full - static) for weight in at[:, 1:].T)

    stamps, raw_mg, rate = streams["Accelerometer"]
    if rate != 100:
        raise ValueError("Expected the original Polar 100 Hz acceleration")
    original_times, original_means, _ = rebundle(stamps, raw_mg, PACKET_SAMPLES)
    np.testing.assert_array_equal(original_times, packet)
    np.testing.assert_allclose(original_means, xyz, atol=1e-12, rtol=0)
    direct, history = phase_components(tracker, packet, xyz, clock)
    np.testing.assert_allclose(
        (direct + history @ tracker.pause_taps)[np.isfinite(full)] * gain,
        full[np.isfinite(full)],
        atol=1e-10,
        rtol=0,
    )
    # Only the observation clock changes. No candidate can use measurements
    # from before its recorded counterpart was eligible for scoring.
    timing = {"median_setup_packet_step": movement_scale, "counterfactual": {}}
    refitted = []
    for size, name in zip(BUNDLES, COUNTERFACTUAL, strict=True):
        releases, means, clamped = rebundle(
            stamps, raw_mg, size, spread_overlaps=spread_overlaps
        )
        _, modeled_fresh, _ = packet_grid(releases, means, clock, max_age=MAX_AGE)
        used = np.isfinite(full)
        if not modeled_fresh[used].all():
            raise ValueError("Smaller bundles lost a scored observation")
        direct, history = phase_components(tracker, releases, means, clock)
        original_timing = direct + history @ tracker.pause_taps
        bank.append(np.where(used, gain * original_timing, np.nan))
        taps = reestimate_taps(tracker, clock, start, direct, history)
        tuned = np.where(clock >= start + 20, direct + history @ taps, original_timing)
        refitted.append(np.where(used, gain * tuned, np.nan))
        latest = np.searchsorted(releases, clock[used], side="right") - 1
        original = np.searchsorted(packet, clock[used], side="right") - 1
        timing["counterfactual"][name] = {
            "clamped_overlap_events": clamped,
            "released_bundles": len(releases),
            "median_age_seconds": float(np.median(clock[used] - releases[latest])),
            "median_original_age_seconds": float(
                np.median(clock[used] - packet[original])
            ),
        }
    return np.column_stack((*bank, *refitted)), timing, gates


def report(data, replay, *, spread_overlaps=False):
    timing = []
    stops = []
    test_trials = [trial for trial in load_trials(replay) if trial.repeat in (5, 6)]

    def build(streams, timeline, parent, tracker, settings):
        wave, metadata, gates = levels(
            streams,
            timeline,
            tracker,
            parent,
            settings,
            spread_overlaps=spread_overlaps,
        )
        trials = [trial for trial in test_trials if trial.pilot == len(timing) + 1]
        stops.extend(
            observed_stops(timeline, tracker, trials, settings["gain"], wave, gates)
        )
        timing.append(metadata)
        return wave

    pilots = read_pilots(data, replay, build, chronological=True)
    development, _ = summarize(pilots, development=True, names=NAMES)
    selected, eligible = choose(development, names=CAUSAL)
    reserved, rests = summarize(pilots, development=False, names=NAMES)
    for col, name in enumerate(NAMES):
        reserved[name]["uncued_pace"] = uncued_pace(rests, col)
    return {
        "selection_recorded_delivery": selected,
        "eligible_recorded_delivery": eligible,
        "development": development,
        "reserved": reserved,
        "timing": timing,
        "counterfactual_clock": "spread overlapping stamps"
        if spread_overlaps
        else "clamp overlapping stamps",
        "counterfactual": [*COUNTERFACTUAL, *REFITTED],
        "simulated_stops_at_observed_delivery": summarize_stops(stops, methods=CAUSAL),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    cli.add_argument(
        "--spread-overlaps",
        action="store_true",
        help="Spread overlapping native stamps between successive original packet ends",
    )
    args = cli.parse_args()
    with threadpool_limits(1):
        print(
            json.dumps(
                report(args.data, args.replay, spread_overlaps=args.spread_overlaps),
                indent=2,
                allow_nan=False,
            )
        )
