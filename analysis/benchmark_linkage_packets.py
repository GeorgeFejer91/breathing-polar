# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5", "scipy==1.17.0"]
# ///
"""Replay the modeled rotor through the live packet tracker and a shorter average."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_circumference_linkage import (
    ROTOR_RADIUS_MM,
    SETUP_S,
    median_or_none,
    robust_span,
    score_breaths,
)
from benchmark_circumference_timing import METRICS, aeration_breaths
from benchmark_circumference_transfer import (
    SETUP_END,
    SETUP_START,
    independent_aeration,
    modeled_linkage,
    prepare_flow,
    source_recordings,
)
from benchmark_linkage_headroom import CHEST_WEIGHT, prepare, range_result, setup_drive
from benchmark_optical_linkage import transmitted_travel
from check_polar_linkage import level_to_mm
from plan_combiner_bench import build_plan
from polar_packet_readout import Packet, PacketReadout
from polar_voluntary_tracker import ThreeLevelCalibration

READOUTS = ("live direct", "live lead", "last 30 ms", "short lead")
DELIVERY = {"360 ms": (100, 36), "180 ms": (200, 36), "100 ms control": (100, 10)}
SOURCE_HZ = 100
TRACKER_HZ = 10
NS = 1_000_000_000
PLAY_MM = 0.10


def gravity(travel):
    a = np.asarray(travel) / ROTOR_RADIUS_MM
    return 1000 * np.column_stack((np.cos(a), np.sin(a), np.zeros_like(a)))


def simulated_packets(travel, anchors, rate, count, phase, *, noise_mg=0):
    """Convert recorded 100 Hz travel to full packets of rounded rotor XYZ."""
    native = np.arange(len(travel) * rate // SOURCE_HZ)
    xyz = gravity(travel[native * SOURCE_HZ // rate])
    if noise_mg:
        xyz += np.random.default_rng(42).normal(0, noise_mg, xyz.shape)
    xyz = np.rint(xyz)
    ends = np.arange(phase + count - 1, len(xyz), count)
    calibration = ThreeLevelCalibration.fit(
        *(np.repeat(a[None, :], 12, axis=0) for a in np.rint(gravity(anchors)))
    )
    return calibration, ends * NS // rate, xyz[ends[:, None] + np.arange(1 - count, 1)]


def packet_outputs(
    travel, anchors, rate, count, phase, *, noise_mg=0, update_hz=TRACKER_HZ
):
    """Run the actual tracker on packets released on a supported synthetic clock."""
    calibration, stamps, packets = simulated_packets(
        travel, anchors, rate, count, phase, noise_mg=noise_mg
    )
    ticks = np.arange(0, len(travel) * NS // SOURCE_HZ, NS // update_hz)
    receipts = stamps / NS
    clock = ticks / NS
    return clock, replay_packets(
        calibration, rate, stamps + NS, receipts, packets, clock
    )


def replay_packets(
    calibration, rate, sensor_ns, receipts, packets, ticks, *, modes=READOUTS
):
    """Run the live readouts with separate device, receipt and inference clocks."""
    readers = [
        PacketReadout(
            calibration, rate, lead=mode.endswith("lead"), short=mode in READOUTS[2:]
        )
        for mode in modes
    ]
    levels = np.full((len(ticks), len(modes)), np.nan)
    index = 0
    for row, tick in enumerate(ticks):
        while index < len(receipts) and receipts[index] <= tick:
            packet = Packet(int(sensor_ns[index]), receipts[index], packets[index])
            for reader in readers:
                reader.observe_packet(packet)
            index += 1
        emitted = [reader.step(tick) for reader in readers]
        # All four traces use the same confirmed packet availability and freshness.
        if all(value is not None for value in emitted):
            levels[row] = emitted
    return levels


def compare(time, travel, drive, anchors, references):
    motion_scale = float(np.ptp(drive.distance(anchors)))
    result = {}
    for delivery, (rate, count) in DELIVERY.items():
        for mode in READOUTS:
            result[delivery, mode] = {key: [] for key in references}
        for phase in (0, count // 3, 2 * count // 3):
            _, levels = packet_outputs(travel, anchors, rate, count, phase)
            position = level_to_mm(levels, anchors)
            for mode, output in zip(READOUTS, position.T, strict=True):
                # The display holds each 10 Hz emission for ten samples on the 100 Hz grid.
                trace = drive.distance(
                    np.repeat(output, SOURCE_HZ // TRACKER_HZ)[: len(time)]
                )
                for key, (breaths, reference_scale) in references.items():
                    score = score_breaths(
                        time, trace, breaths, motion_scale, reference_scale
                    )
                    result[delivery, mode][key].append(score)
    return result


def record_scores(group, result):
    for recipe, references in result.items():
        for reference, phases in references.items():
            group.setdefault(reference, {}).setdefault(recipe, []).append(phases)


def summarize(group):
    summary = {}
    for reference, deliveries in group.items():
        summary[reference] = {}
        for (delivery, mode), scores in deliveries.items():
            paired = [
                phases
                for phases in scores
                if all(s["median_r"] is not None for s in phases)
            ]
            summary[reference][f"{delivery} {mode}"] = {
                "people": len(paired),
                "r_at_least_0p90_in_every_phase": sum(
                    min(s["median_r"] for s in phases) >= 0.90 for phases in paired
                ),
                **{
                    key: median_or_none(
                        [
                            value
                            for phases in paired
                            if (
                                value := median_or_none(
                                    [s[key] for s in phases if s[key] is not None]
                                )
                            )
                            is not None
                        ]
                    )
                    for key in METRICS
                },
            }
    return summary


def depth_trials(
    directory, *, cohort="held_out", compare_method=compare, summarize_method=summarize
):
    group = {}
    geometry = 0
    for recordings, tapes, limits in prepare(directory)[cohort]:
        clock, _, _, normal = recordings["norm"]
        warmup = clock < SETUP_S
        drive = setup_drive(tapes["norm"][warmup], (2, 3, 4), 20, -2.5)
        if drive is None:
            continue
        coverage = range_result(drive, limits)
        if not (coverage["full_range"] and coverage["visible_setup"]):
            continue
        geometry += 1
        setup_travel = transmitted_travel(
            drive.position(tapes["norm"][warmup]), PLAY_MM, relaxation=0
        )
        anchors = np.quantile(setup_travel, (0.05, 0.50, 0.95))
        setup_breaths = [v for _, b, v in normal if clock[b] <= SETUP_S]
        if not setup_breaths:
            continue
        scale = robust_span(np.concatenate(setup_breaths))
        if scale <= 0:
            continue
        for style, (time, _, _, breaths) in recordings.items():
            cut = SETUP_S if style == "norm" else 1.0
            reserved = [row for row in breaths if time[row[0]] >= cut]
            travel = transmitted_travel(
                drive.position(tapes[style]), PLAY_MM, relaxation=0
            )
            record_scores(
                group,
                compare_method(
                    time, travel, drive, anchors, {style: (reserved, scale)}
                ),
            )
    return {"geometry": geometry, "scores": summarize_method(group)}


def independent_reference(
    directory, *, compare_method=compare, summarize_method=summarize
):
    group = {}
    for _, raw, published in source_recordings(directory):
        experiment, error = prepare_flow(raw)
        if error:
            continue
        time, tapes, breaths, scale = experiment
        active = time >= SETUP_START
        early = time[active] < SETUP_END
        drive, _, travel = modeled_linkage(
            time, tapes @ [CHEST_WEIGHT, 1 - CHEST_WEIGHT]
        )
        if travel is None:
            continue
        # Fix the three rotor anchor levels from its transmitted setup positions.
        anchors = np.quantile(travel[early], (0.05, 0.50, 0.95))
        shift = np.count_nonzero(~active)
        references = {
            "flow": ([(a - shift, b - shift, v) for a, b, v in breaths], scale)
        }
        aeration = independent_aeration(raw, published, time, start_s=SETUP_START)
        if aeration is not None:
            cycles, span = aeration_breaths(time[active], aeration[1])
            if len(cycles) >= 3:
                references["aeration"] = (cycles, span)
        record_scores(
            group, compare_method(time[active], travel, drive, anchors, references)
        )
    return summarize_method(group)


def box_scenario():
    frames, plan = build_plan(4)
    frame_times, a, b = np.asarray(frames).T
    box = next(w for w in plan["windows"] if w["condition"] == "four-second box")
    start = box["nominal_start_s"] - 2
    source = np.arange(0, box["nominal_end_s"] - start, 1 / SOURCE_HZ)
    wanted = np.interp(start + source, frame_times, (a + b) / 2)
    travel = transmitted_travel(wanted, PLAY_MM, relaxation=0)
    holds = [
        (h["nominal_start_s"] - start, h["nominal_end_s"] - start) for h in box["holds"]
    ]
    return source, wanted, travel, holds, (-2, 0, 2)


def box_bench():
    source, wanted, travel, holds, anchors = box_scenario()
    result = {}
    for delivery, (rate, count) in DELIVERY.items():
        errors = dict.fromkeys(READOUTS, 0.0)
        drift = dict.fromkeys(READOUTS, 0.0)
        entry = dict.fromkeys(READOUTS, 0.0)
        for phase in (0, count // 3, 2 * count // 3):
            clock, levels = packet_outputs(
                travel, anchors, rate, count, phase, noise_mg=1
            )
            positions = level_to_mm(levels, anchors)
            for name, output in zip(READOUTS, positions.T, strict=True):
                for begin, end in holds:
                    first = output[(clock >= begin) & (clock < begin + 1)]
                    old = output[(clock >= begin + 1) & (clock < begin + 1.5)]
                    new = output[(clock >= end - 1) & (clock < end)]
                    if not np.isfinite(np.r_[first, old, new]).all():
                        raise ValueError("A simulated box hold has missing output")
                    expected = np.interp((begin + end) / 2, source, wanted)
                    entry[name] = max(
                        entry[name], float(np.quantile(abs(first - expected), 0.95))
                    )
                    errors[name] = max(
                        errors[name], float(np.quantile(abs(new - expected), 0.95))
                    )
                    drift[name] = max(
                        drift[name], float(abs(np.median(new) - np.median(old)))
                    )
        result[delivery] = {
            name: {
                "worst_first_second_p95_error_mm": entry[name],
                "worst_final_second_p95_error_mm": errors[name],
                "worst_drift_mm": drift[name],
            }
            for name in READOUTS
        }
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("depth_archive", type=Path)
    cli.add_argument("--independent-archive", type=Path)
    args = cli.parse_args()
    result = {
        "depth_trials": depth_trials(args.depth_archive),
        "box_bench": box_bench(),
    }
    if args.independent_archive:
        result["independent_reference"] = independent_reference(
            args.independent_archive
        )
    print(json.dumps(result, indent=2, allow_nan=False))
