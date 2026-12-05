# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "matplotlib==3.10.8", "numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.4",
#     "scikit-learn==1.8.0", "scipy==1.17.0", "threadpoolctl==3.6.0",
# ]
# ///
"""Compare how closely a completed packet can measure its newest chest height."""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import (
    BASE,
    incremental_parent,
    read_pilots,
    replay_with_marked_rest,
    summarize,
    uncued_pace,
)
from benchmark_circumference_linkage import score_breaths
from benchmark_guard_rotor_prediction import ANCHORS, score_steps
from benchmark_linkage_packets import depth_trials
from benchmark_packet_coupling import levels as vibration_levels
from benchmark_pilot_packet_updates import VIBRATION, native_packets
from benchmark_rotor_sensor_offset import (
    PHASES,
    RATE,
    SOURCE_HZ,
    UPDATE_HZ,
    bench_motion,
    measured_kinematics,
    rotor_packets,
)
from check_polar_linkage import level_to_mm
from polar_packet_readout import MAX_AGE_S, Packet, PacketCadence
from polar_vibration import REPLAY_RECIPE
from reconstruct_pilot_feedback import ROOT
from scipy.signal import savgol_coeffs
from threadpoolctl import threadpool_limits

METHODS = (
    *((f"mean {ms} ms", ms, "mean") for ms in (10, 20, 30, 60)),
    *((f"ramp {ms} ms", ms, "ramp") for ms in (30, 60)),
    *((f"endpoint line {ms} ms", ms, "line") for ms in (30, 60)),
)
NAMES = tuple(name for name, _, _ in METHODS)
REPLAY_MEAN_METHODS = tuple((f"mean {ms} ms", ms, "mean") for ms in (30, 60, 120))


def terminal_estimates(packets, rate, methods=METHODS):
    """Estimate XYZ from the packet tail, at or before its last sample time."""
    values = {}
    for name, ms, method in methods:
        rows = round(ms * rate / 1000)
        native = packets[:, -rows:]
        if method == "mean":
            value = native.mean(axis=1)
        elif method == "ramp":
            value = np.average(native, axis=1, weights=np.arange(1, rows + 1))
        else:
            weights = savgol_coeffs(rows, 1, pos=rows - 1, use="dot")
            value = np.einsum("r,prc->pc", weights, native)
        values[name] = value
    return values


def confirmed_packet_indices(rate, sensor, receipts, xyz, times):
    """Find the latest available, confirmed packet at each tick, or -1."""
    cadence = PacketCadence(rate)
    events, delay = [], []
    for index, (stamp, receipt, rows) in enumerate(
        zip(sensor, receipts, xyz, strict=True)
    ):
        status = cadence.check(Packet(int(stamp), receipt, rows))
        if status != "out_of_order":
            events.append(index)
            delay.append(cadence.excess_delay if status == "confirmed" else np.inf)
    if not events:
        return np.full(len(times), -1, dtype=int)
    past = np.searchsorted(receipts[events], times, side="right") - 1
    newest = np.asarray(events)[np.maximum(past, 0)]
    valid = (past >= 0) & (
        times - receipts[newest] + np.asarray(delay)[past] <= MAX_AGE_S
    )
    return np.where(valid, newest, -1)


def terminal_trace(calibration, rate, sensor, receipts, xyz, times, *, methods=METHODS):
    """Publish fixed terminal values only from arrived and confirmed packets."""
    latest = confirmed_packet_indices(rate, sensor, receipts, xyz, times)
    if not len(xyz):
        return {name: np.full(len(times), np.nan) for name, _, _ in methods}
    newest = np.maximum(latest, 0)
    result = {}
    for name, values in terminal_estimates(xyz, rate, methods).items():
        usable = (latest >= 0) & (np.linalg.norm(values[newest], axis=1) > 1e-8)
        levels = np.full(len(times), np.nan)
        levels[usable] = calibration.levels(values[newest[usable]])
        result[name] = levels
    return result


def rotor_traces(time, kinematics, anchors, phase, *, tracer=terminal_trace):
    calibration, sensor, receipts, position = rotor_packets(
        time, kinematics, anchors, phase
    )
    ticks = np.arange(0, len(time), SOURCE_HZ // UPDATE_HZ) / SOURCE_HZ
    return ticks, {
        location: {
            name: level_to_mm(values, anchors)
            for name, values in tracer(
                calibration, RATE, sensor, receipts, packets, ticks
            ).items()
        }
        for location, packets in position.items()
    }


def reversal_bench(*, tracer=terminal_trace):
    results = {}
    for seconds in (0.15, 0.5):
        time, moved = bench_motion(seconds)
        _, still = bench_motion(seconds, reversal_mm=0)
        grouped = {}
        for phase in PHASES:
            ticks, motion = rotor_traces(time, moved, ANCHORS, phase, tracer=tracer)
            _, controls = rotor_traces(time, still, ANCHORS, phase, tracer=tracer)
            for location, modes in motion.items():
                for name, values in modes.items():
                    rows = score_steps(
                        ticks,
                        1.5 * values,
                        1.5 * controls[location][name],
                        1.5 * motion["on axle"][name],
                    )
                    grouped.setdefault(location, {}).setdefault(name, []).extend(rows)
        results[f"{seconds:g} s"] = {
            location: {
                name: {
                    "total_steps": len(rows),
                    "confirmed_steps": len(
                        confirmed := [
                            r["confirmation_s"] for r in rows if r["within_second"]
                        ]
                    ),
                    "median_confirmation_s": float(np.median(confirmed))
                    if confirmed
                    else None,
                    "false_controls": sum(r["false_control_step"] for r in rows),
                    "minimum_settled_step_mm": min(r["settled_step_mm"] for r in rows),
                    **{
                        key: max(r[key] for r in rows)
                        for key in ("overshoot_mm", "last_second_range_mm")
                    },
                }
                for name, rows in modes.items()
            }
            for location, modes in grouped.items()
        }
    return results


def tape_scores(time, travel, drive, anchors, references, *, tracer=terminal_trace):
    kinematics = measured_kinematics(travel)
    span = float(np.ptp(drive.distance(anchors)))
    scores = {}
    for phase in PHASES:
        _, readouts = rotor_traces(
            time - time[0], kinematics, anchors, phase, tracer=tracer
        )
        for location, modes in readouts.items():
            for name, values in modes.items():
                height = drive.distance(
                    np.repeat(values, SOURCE_HZ // UPDATE_HZ)[: len(time)]
                )
                for label, (breaths, reference_span) in references.items():
                    scores.setdefault((location, name), {}).setdefault(
                        label, []
                    ).append(score_breaths(time, height, breaths, span, reference_span))
    return scores


def pilot_terminal_bank(
    streams, timeline, parent, tracker, settings, *, tracer=terminal_trace
):
    calibration, rate, sensor, receipts, packets = native_packets(
        streams, timeline, tracker
    )
    estimates = tracer(calibration, rate, sensor, receipts, packets, timeline.clock)
    return {
        name: np.where(np.isfinite(parent), settings["gain"] * wave, np.nan)
        for name, wave in estimates.items()
    }


def replay_packet_means(streams, timeline, settings):
    parent, tracker = incremental_parent(timeline)
    bank = pilot_terminal_bank(
        streams,
        timeline,
        parent,
        tracker,
        settings,
        tracer=partial(terminal_trace, methods=REPLAY_MEAN_METHODS),
    )
    means = np.column_stack([bank[name] for name, _, _ in REPLAY_MEAN_METHODS])
    return replay_with_marked_rest(streams, timeline, parent, means, settings)


def pilot_scores(data, replay, *, tracer=terminal_trace, names=NAMES):
    def build(streams, timeline, parent, tracker, settings):
        chosen = pilot_terminal_bank(
            streams, timeline, parent, tracker, settings, tracer=tracer
        )
        vibration = vibration_levels(
            timeline,
            streams,
            parent,
            settings,
            tilt_training=True,
            recipe=REPLAY_RECIPE,
        )
        return np.column_stack((vibration, *chosen.values()))

    names = (BASE, VIBRATION, *names)
    people = read_pilots(data, replay, build, chronological=True)
    scores, rests = summarize(people, development=False, names=names)
    for column, name in enumerate(names):
        scores[name]["uncued_pace"] = uncued_pace(rests, column)
    count = sum(repeat >= 5 for paced, _ in people for repeat, _ in paced)
    return {"paced_trials": count, "scores": scores}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--tapes", type=Path, required=True)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        result = {
            "recorded_pilots_against_vernier": pilot_scores(args.data, args.replay),
            "simulated_reversals": reversal_bench(),
            "tapes_against_airflow": depth_trials(
                args.tapes, compare_method=tape_scores
            ),
        }
    print(json.dumps(result, indent=2, allow_nan=False))
