# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5", "scipy==1.17.1",
#     "matplotlib==3.10.8", "scikit-learn==1.8.0",
# ]
# ///
"""Check whether motion at the end of a packet supports the lower-site lead."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import BASE, read_pilots, summarize, uncued_pace
from benchmark_chest_array import (
    BOUNDED_LEAD,
    DEVELOPMENT,
    RESERVED,
    SOURCE_EXCLUSIONS,
    WINDOW,
    fixed_scale,
    load_recording,
    paired_depth_correlations,
    polar_rate_grid,
    timing_adjustments,
)
from benchmark_lower_site_pilot_replay import (
    freeze_scale,
    paced_sign_marks,
    replay_steps,
)
from benchmark_lower_site_posture_budget import fit_array_site_scale
from benchmark_packet_coupling import levels as vibration_levels
from benchmark_pilot_packet_updates import VIBRATION, native_packets
from benchmark_quiet_levels import PRIMARY
from benchmark_volitional_feedback import OUTCOMES, vernier_scores
from polar_packet_readout import ADVANCE_S, SMOOTHING_S, Packet, PacketReadout
from polar_signal_processing import HZ, ema
from polar_vibration import REPLAY_RECIPE
from polar_voluntary_tracker import ThreeLevelCalibration
from reconstruct_pilot_feedback import (
    PACKET_SAMPLES,
    ROOT,
    parse_markers,
    previous_indices,
)
from threadpoolctl import threadpool_limits

HALF_S = 0.06
METHODS = ("120 ms direct", "120 ms lead", "direction confirmed", "speed limited")


def confirmed_corrections(lead, within_step, horizon):
    """Apply the usual lead only while the two halves move in its direction."""
    agreeing = lead * within_step > 0
    valid = np.isfinite(lead) & np.isfinite(within_step)
    predicted = np.copysign(
        np.minimum(abs(lead), abs(within_step) * horizon / HALF_S), lead
    )
    return tuple(
        np.where(valid, np.where(agreeing, values, 0), np.nan)
        for values in (lead, predicted)
    )


def within_step(calibration, full, newest_half):
    # Both averages use the same calibration and the same completed packet.
    return calibration.levels(newest_half) - calibration.levels(2 * full - newest_half)


def array_bank(model, time, stamps, full, newest_half):
    newest = previous_indices(stamps, time)
    base = model.levels(ema(full[newest], SMOOTHING_S))
    levels = model.levels(full)
    lead = dict(timing_adjustments(time, stamps, levels[:, None]))[BOUNDED_LEAD][:, 0]
    correction = confirmed_corrections(
        lead,
        within_step(model, full, newest_half)[newest],
        time - stamps[newest] + ADVANCE_S,
    )
    return np.column_stack((base, base + lead, *(base + term for term in correction)))


def array_results(folder):
    waves = {}
    for participant in (*DEVELOPMENT, *RESERVED, *SOURCE_EXCLUSIONS):
        source = load_recording(folder / f"sub{participant}.mat", terminal_only=True)
        time, held, belt, (stamps, full) = source[120]
        short_time, _, _, (short_stamps, newest_half) = source[60]
        np.testing.assert_array_equal(time, short_time)
        np.testing.assert_array_equal(stamps, short_stamps)
        setup = (time >= WINDOW[0]) & (time < WINDOW[1])
        evaluation = (time >= WINDOW[1]) & (time < time[-1] - 1)
        model = fit_array_site_scale(ema(held[:, 0], SMOOTHING_S)[setup])
        reference, _ = fixed_scale(belt, setup)
        wave = array_bank(model, time, stamps, full[:, 0], newest_half[:, 0])
        waves[participant] = reference[evaluation] + 0.5, wave[evaluation]
    polarity = np.copysign(
        1,
        np.median(
            [np.corrcoef(waves[i][0], waves[i][1][:, 1])[0, 1] for i in DEVELOPMENT]
        ),
    )
    result = {}
    for label, participants in (
        ("development", DEVELOPMENT),
        ("reserved", RESERVED),
        ("with_exclusions_restored", (*RESERVED, *SOURCE_EXCLUSIONS)),
    ):
        records = [
            (waves[i][0], 0.5 + polarity * (waves[i][1] - 0.5)) for i in participants
        ]
        scores = np.stack(
            [vernier_scores(reference, wave) for reference, wave in records]
        )
        for j, method in enumerate(METHODS):
            per_wearer = scores[:, j, :]
            depths = [
                paired_depth_correlations(reference, wave[:, j])
                for reference, wave in records
            ]
            depth = [
                float(np.median(valid))
                if (valid := [r for r in results if r is not None])
                else None
                for results in zip(*depths, strict=True)
            ]
            result.setdefault(label, {})[method] = {
                **dict(zip(OUTCOMES, np.median(per_wearer, axis=0), strict=True)),
                "depth_r_rise_fall": depth,
                "wearers_with_r_at_least_0p90": int(
                    np.count_nonzero(per_wearer[:, OUTCOMES.index("r")] >= 0.90)
                ),
            }
    return result


def pilot_bank(streams, timeline, parent, tracker, settings):
    _, rate, sensor, receipts, xyz = native_packets(streams, timeline, tracker)
    packets = [
        Packet(int(ns), stamp, rows)
        for ns, stamp, rows in zip(sensor, receipts, xyz, strict=True)
    ]
    _, start, stop, _, _, windows = parse_markers(*streams["markers"][:2])
    begin = windows[0][-2]
    marks = paced_sign_marks(packets, begin)
    a, b = [v / np.linalg.norm(v) for v in (np.median(mark, axis=0) for mark in marks)]
    clock = timeline.clock
    (scales,) = freeze_scale(packets, clock, rate, start, stop, marks, (b - a,))
    model = scales["120"]
    reader = PacketReadout(model, rate, lead=True, smoothed_tail_s=2 * HALF_S)
    after = clock >= begin + 20
    arrivals = (p for p in packets if p.received_s >= begin + 20)
    result = np.full((len(clock), len(METHODS)), np.nan)
    for tick, (lead_level,), idx in zip(
        clock[after],
        replay_steps(arrivals, clock[after], (reader,)),
        np.flatnonzero(after),
        strict=True,
    ):
        if lead_level is None:
            continue
        base = model.level(reader.smoothed)
        newest_half = reader.recent[-round(HALF_S * rate) :].mean(axis=0)
        support = within_step(model, reader.average, newest_half)
        corrections = confirmed_corrections(
            lead_level - base, support, tick - reader.received + ADVANCE_S
        )
        result[idx] = base, lead_level, *(base + term for term in corrections)
    vibration = vibration_levels(
        timeline, streams, parent, settings, tilt_training=True, recipe=REPLAY_RECIPE
    )
    return np.column_stack((vibration, result))


def pilot_results(data, replay):
    names = (BASE, VIBRATION, *METHODS)
    pilots = read_pilots(
        data, replay, pilot_bank, chronological=True, fixed_columns=range(2, len(names))
    )
    scores, rests = summarize(pilots, development=False, names=names)
    motion = np.concatenate([rest["motion"] for rest in rests])
    error = np.concatenate([rest["errors"] for rest in rests])
    for j, name in enumerate(names):
        scores[name]["quiet_and_level_close"] = int(
            np.count_nonzero((motion[:, j] <= PRIMARY) & (error[:, j] <= PRIMARY))
        )
        scores[name]["pace"] = uncued_pace(rests, j)
    return scores


def hold_challenge():
    time = np.arange(240) / HZ
    native = np.arange(24 * 200) / 200
    span = np.deg2rad(2)
    model = ThreeLevelCalibration((1, 0, 0), (0, 1, 0), -span / 2, span / 2)
    levels = [0.30, 0.30, 1.33, 1.33, 1.45, 1.45, -0.33, -0.33, -0.45, -0.45]
    scores = {name: [] for name in METHODS}
    for shift in (0.0, 0.045, 0.090, 0.135):
        edges = np.array([0, 2, 2.7, 6.7, 6.9, 11.4, 12.25, 16.25, 16.45, 24]) + shift
        angle = span * (np.interp(native, edges, levels) - 0.5)
        xyz = 1000 * np.column_stack((np.cos(angle), np.sin(angle), 0 * angle))
        packets = [
            polar_rate_grid(
                xyz,
                200,
                time,
                packet_samples=PACKET_SAMPLES,
                quantized=True,
                native_hz=200,
                average_ms=width,
            )
            for width in (120, 60)
        ]
        ticks, _, (stamps, full) = packets[0]
        wave = array_bank(model, ticks, stamps, full, packets[1][2][1])
        starts = edges[[2, 4, 6, 8]]
        first = [(ticks >= s) & (ticks < s + 1) for s in starts]
        fourth = [(ticks >= s + 3) & (ticks < s + 4) for s in starts]
        reference = np.interp(ticks, edges, levels)
        for name, estimate in zip(METHODS, wave.T, strict=True):
            error = abs(estimate - reference)
            first_p95 = float(np.quantile(error[np.any(first, axis=0)], 0.95))
            fourth_p95 = float(np.quantile(error[np.any(fourth, axis=0)], 0.95))
            high, higher, low, lower = (float(np.median(estimate[w])) for w in fourth)
            scores[name].append(
                {
                    "first_second_p95": first_p95,
                    "fourth_second_p95": fourth_p95,
                    "minimum_adjustment_gain": min(higher - high, low - lower) / 0.12,
                    "high_settled": high,
                    "low_settled": low,
                }
            )
    return {
        name: {
            metric: (
                min if metric in ("minimum_adjustment_gain", "high_settled") else max
            )(row[metric] for row in rows)
            for metric in rows[0]
        }
        for name, rows in scores.items()
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path, help="Munck v2 data folder")
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        result = {
            "lower_chest_array": array_results(args.directory),
            "original_pilots": pilot_results(args.data, args.replay),
            "generated_holds": hold_challenge(),
        }
    print(json.dumps(result, indent=2, allow_nan=False))
