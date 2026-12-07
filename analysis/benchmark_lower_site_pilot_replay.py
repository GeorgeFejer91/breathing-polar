# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5", "scipy==1.17.0", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Replay the lower-site calculation on actual 100 Hz H10 packets from the original placement."""

import argparse
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from benchmark_adaptive_feedback import BASE, read_pilots, summarize, uncued_pace
from benchmark_packet_coupling import levels as vibration_levels
from benchmark_paired_deviations import evaluate
from benchmark_pilot_packet_updates import VIBRATION, native_packets
from benchmark_quiet_levels import PRIMARY
from benchmark_volitional_feedback import OUTCOMES
from polar_packet_readout import (
    LOWER_SITE_LEVELS,
    LOWER_SITE_MODE,
    LOWER_SITE_WINDOWS_MS,
    Packet,
    PacketReadout,
    packet_readouts,
)
from polar_vibration import REPLAY_RECIPE
from polar_voluntary_tracker import (
    LOWER_SITE_RANGE_S,
    LOWER_SITE_WARMUP_S,
    fit_lower_site_scale,
    step_readouts,
)
from reconstruct_pilot_feedback import ROOT, parse_markers
from threadpoolctl import threadpool_limits

SETUPS = ("marked range", "opening quiet")
AXES = ("fixed X", "marked direction")
NOMINAL_LEAD_READOUT = f"{SETUPS[0]} / {AXES[0]} / {LOWER_SITE_LEVELS[-1]}"
MARKED_LEAD_READOUT = f"{SETUPS[0]} / {AXES[1]} / {LOWER_SITE_LEVELS[-1]}"
NAMES = (
    BASE,
    VIBRATION,
    *(
        f"{setup} / {axis} / {name}"
        for setup in SETUPS
        for axis in AXES
        for name in LOWER_SITE_LEVELS
    ),
)
NOMINAL_AXIS = np.array([1.0, 0.0, 0.0])


def paced_sign_marks(packets, begin):
    """Approximate low and high marks from the first two setup instructions."""
    earlier = [p for p in packets if 0 <= p.received_s - begin < 20]
    phase = np.sin(2 * np.pi * np.array([p.received_s - begin for p in earlier]) / 10)
    if not ((phase <= -0.75).any() and (phase >= 0.75).any()):
        raise ValueError("Both breath directions need the original paced setup packets")
    return tuple(
        np.concatenate(
            [p.xyz_mg for p, keep in zip(earlier, band, strict=True) if keep]
        )
        for band in (phase <= -0.75, phase >= 0.75)
    )


def replay_steps(packets, ticks, readers):
    source = iter(packets)
    waiting = next(source, None)
    for tick in ticks:
        while waiting is not None and waiting.received_s <= tick:
            for reader in readers:
                reader.observe_packet(waiting)
            waiting = next(source, None)
        yield step_readouts(readers, tick)


def freeze_scale(
    packets, clock, rate, start, stop, marks, axes, *, fit_range=fit_lower_site_scale
):
    duration = LOWER_SITE_WARMUP_S + LOWER_SITE_RANGE_S
    if stop < start + duration:
        raise ValueError(
            "The chosen setup interval ended before the required 35 seconds"
        )
    setup_ticks = clock[(clock >= start) & (clock < start + duration)]
    setup_packets = (p for p in packets if start <= p.received_s < start + duration)
    # The unscaled magnitude merely lets the readout confirm the finite smoothed vector.
    unscaled = SimpleNamespace(level=np.linalg.norm)
    readers = tuple(
        PacketReadout(unscaled, rate, lead=False, smoothed_tail_s=ms / 1000)
        for ms in LOWER_SITE_WINDOWS_MS
    )
    samples = []
    for tick, values in zip(
        setup_ticks, replay_steps(setup_packets, setup_ticks, readers), strict=True
    ):
        if tick < start + LOWER_SITE_WARMUP_S:
            continue
        if any(value is None for value in values):
            raise ValueError(
                "The pilot range fit needs continuous observations at both packet widths"
            )
        samples.append([reader.smoothed.copy() for reader in readers])
    if len(samples) != LOWER_SITE_RANGE_S * 10:
        raise ValueError(
            "Expected 30 seconds of data on the pilot's 10 Hz inference clock"
        )
    return tuple(
        {
            str(ms): fit_range(rows, axis, *marks)
            for ms, rows in zip(
                LOWER_SITE_WINDOWS_MS, np.swapaxes(samples, 0, 1), strict=True
            )
        }
        for axis in axes
    )


def build_levels(
    streams, timeline, parent, tracker, settings, *, fit_range=fit_lower_site_scale
):
    _, rate, sensor, receipts, xyz = native_packets(streams, timeline, tracker)
    packets = [
        Packet(int(ns), stamp, rows)
        for ns, stamp, rows in zip(sensor, receipts, xyz, strict=True)
    ]
    _, start, stop, _, _, windows = parse_markers(*streams["markers"][:2])
    begin = windows[0][-2]
    marks = paced_sign_marks(packets, begin)
    centers = [np.median(rows, axis=0) for rows in marks]
    low, high = (center / np.linalg.norm(center) for center in centers)
    axes = (NOMINAL_AXIS, high - low)
    clock = timeline.clock
    after = clock >= begin + 20
    established = vibration_levels(
        timeline, streams, parent, settings, tilt_training=True, recipe=REPLAY_RECIPE
    )
    variants = []
    for since, until in ((start, stop), timeline.periods["pre_baseline"]):
        scales = freeze_scale(
            packets, clock, rate, since, until, marks, axes, fit_range=fit_range
        )
        readers = tuple(
            reader
            for scale in scales
            for reader in packet_readouts(scale, rate, LOWER_SITE_MODE)
        )
        future = (p for p in packets if p.received_s >= begin + 20)
        values = np.full((len(clock), len(readers)), np.nan)
        values[after] = np.asarray(
            list(replay_steps(future, clock[after], readers)), dtype=float
        )
        variants.append(values)
    return np.column_stack((established, *variants))


def report(data, replay, *, fit_range=fit_lower_site_scale):
    trials = []
    estimates = {}
    centered_errors = {1: [], 2: []}

    def observe(trial, _indices, reference, wave):
        if trial.repeat >= 5:
            full = np.full((len(trial.elapsed_ms), len(NAMES)), np.nan)
            full[trial.score_span] = wave
            trials.append(trial)
            estimates[trial.pilot, trial.number] = full
            # Vernier supplies an offline oracle offset, solely to diagnose the
            # error that a perfectly chosen constant shift would leave behind.
            centered_errors[trial.pilot].append(
                np.std(wave - reference[:, None], axis=0)
            )

    pilots = read_pilots(
        data,
        replay,
        partial(build_levels, fit_range=fit_range),
        chronological=True,
        observe_trial=observe,
        fixed_columns=tuple(range(2, len(NAMES))),
    )
    reserved, rests = summarize(pilots, development=False, names=NAMES)
    trial_r = np.stack(
        [
            metrics[:, OUTCOMES.index("r")]
            for paced, _ in pilots
            for repeat, metrics in paced
            if repeat >= 5
        ]
    )
    widths = np.concatenate([item["motion"] for item in rests])
    errors = np.concatenate([item["errors"] for item in rests])
    centered_rmse = np.mean(
        [np.mean(rows, axis=0) for rows in centered_errors.values()], axis=0
    )
    same_cue = evaluate(trials, estimates, NAMES)["balanced"]
    for col, name in enumerate(NAMES):
        reserved[name].update(
            offline_rmse_after_per_trial_offset=float(centered_rmse[col]),
            uncued_pace=uncued_pace(rests, col),
            trial_r_at_least_0p90=int(np.sum(trial_r[:, col] >= 0.90)),
            quiet_and_level_close=int(
                np.sum((widths[:, col] <= PRIMARY) & (errors[:, col] <= PRIMARY))
            ),
        )
    return {
        "reserved_trials": len(trials),
        "held_out_readouts": reserved,
        "same_cue_difference": same_cue,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
