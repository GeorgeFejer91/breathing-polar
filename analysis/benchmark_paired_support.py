# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Simulate a second Polar measuring support tilt independently of strap travel."""

import argparse
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from benchmark_circumference_linkage import ROTOR_RADIUS_MM
from benchmark_standing_chest_depth import DATASET, DT, clean, previous_sample
from benchmark_straight_back_packets import (
    PACKET_SAMPLES,
    STANDING_ARRIVAL,
    box,
    modeled_travel,
    reversals,
    standing_scores,
)
from benchmark_straight_back_reversals import motion_blocks
from benchmark_straight_back_support import (
    AXLES,
    DRIVE,
    cohorts,
    hold_blocks,
    select_axis,
)
from polar_packet_readout import MAX_AGE_S, SHORT_AVERAGE_S
from threadpoolctl import threadpool_limits

RATE = 200
DISPLAY_HZ = 50
TAIL = round(SHORT_AVERAGE_S * RATE)
SUPPORT_OFFSETS = (7, 18, 29)
DELAY = np.array([0.02, 0.07, 0.16, 0.06, 0.03])
MODES = (
    "single full tilt",
    "single quarter tilt",
    "subtract latest",
    "match capture time",
    "match or short support forecast",
    "match with 30 ms skew",
    "match with 1% clock drift",
)
STANDING_MODES = (
    "optical width",
    *(f"{delivery} {mode}" for delivery in STANDING_ARRIVAL for mode in MODES),
)


class Track(NamedTuple):
    angle: np.ndarray
    received: np.ndarray


def packets_for_angle(angle, phase, schedule, *, support=False, transition=None):
    """Produce six-sample trailing angle averages with complete-packet receipt times."""
    native_angle = np.repeat(angle, round(RATE * DT))
    vector = np.rint(
        1000 * np.column_stack((np.cos(native_angle), np.sin(native_angle)))
    )
    readings, available = completed_vector_windows(
        vector, phase, schedule, support=support, transition=transition
    )
    return Track(np.arctan2(readings[:, 1], readings[:, 0]), available)


def completed_vector_windows(
    vector, phase, schedule, *, support=False, transition=None
):
    """Return 30 ms trailing vectors indexed by capture time, with packet receipt times."""
    clock = np.arange(len(vector)) / RATE
    starts = np.arange(phase, len(clock) - PACKET_SAMPLES + 1, PACKET_SAMPLES)
    rows = starts[:, None] + np.arange(PACKET_SAMPLES)
    packets = vector[rows]
    endpoint = clock[rows[:, -1]]
    confirmed = np.isfinite(packets).all(axis=(1, 2))
    if schedule == "loss" and support:
        confirmed &= (endpoint < transition - 0.1) | (endpoint >= transition + 0.85)
    # Require a preceding contiguous packet, as in the live freshness check.
    confirmed &= np.r_[False, confirmed[:-1]] if len(confirmed) else False
    offset = 2 if support else 0
    delay = (
        0
        if schedule == "regular"
        else DELAY[(np.arange(len(rows)) + offset) % len(DELAY)]
    )
    arrival = endpoint + delay
    tail = np.lib.stride_tricks.sliding_window_view(packets, TAIL, axis=1).mean(axis=-1)
    out = np.full(vector.shape, np.nan)
    available = np.full(len(clock), np.inf)
    indices = rows[confirmed, TAIL - 1 :]
    out[indices] = tail[confirmed]
    available[indices] = arrival[confirmed, None]
    return out, available


def visible_indices(angle, receipt, captured, ticks):
    """Find the newest complete observation inside the freshness limit."""
    valid = np.isfinite(angle) & np.isfinite(receipt)
    if not valid.any():
        return np.full(len(ticks), -1, dtype=int)
    which = np.searchsorted(receipt[valid], ticks, side="right") - 1
    safe = np.maximum(0, which)
    available = (which >= 0) & (ticks - captured[valid][safe] <= MAX_AGE_S)
    return np.where(available, np.flatnonzero(valid)[safe], -1)


def latest_released(angle, receipt, captured, ticks):
    indices = visible_indices(angle, receipt, captured, ticks)
    return (
        np.where(indices >= 0, angle[np.maximum(indices, 0)], np.nan)
        if len(angle)
        else np.full(len(ticks), np.nan)
    )


def shared_capture_indices(
    rotor_count, support_count, skew_ticks=0, clock_rate_error=0.0
):
    row = np.arange(rotor_count)
    other = row + np.rint(skew_ticks + clock_rate_error * row).astype(int)
    usable = (other >= 0) & (other < support_count)
    return row[usable], other[usable]


def matched_level(rotor, support, ticks, *, skew_ticks=0, clock_rate_error=0.0):
    """Subtract the newest common time window whose two packets have already arrived."""
    row, other = shared_capture_indices(
        len(rotor.angle), len(support.angle), skew_ticks, clock_rate_error
    )
    difference = rotor.angle[row] - support.angle[other]
    receipt = np.maximum(rotor.received[row], support.received[other])
    captured = np.minimum(row, other) / RATE
    return latest_released(difference, receipt, captured, ticks)


def short_forecast(rotor, support, ticks, captured, matched):
    """Catch up a slightly older support window using only arrived local motion."""
    r_end = visible_indices(*rotor, captured, ticks)
    s_end = visible_indices(*support, captured, ticks)
    delta = (r_end - s_end) / RATE
    past = s_end - round(0.060 * RATE)
    previous = support.angle[np.maximum(0, past)]
    now = support.angle[np.maximum(0, s_end)]
    ready = (
        (r_end >= 0)
        & (past >= 0)
        & (delta > 0)
        & (delta <= 0.1)
        & np.isfinite(previous)
    )
    catch_up = now + (now - previous) * delta / 0.060
    return np.where(ready, rotor.angle[np.maximum(0, r_end)] - catch_up, matched)


def observe(displacement, support, rate, phase, schedule, transition=None):
    if rate != RATE:
        raise ValueError(f"Expected a {RATE} Hz recording model")
    ticks = np.arange(round(len(displacement) * DT * DISPLAY_HZ)) / DISPLAY_HZ
    full = modeled_travel(displacement, support, tilt_transfer=1) / ROTOR_RADIUS_MM
    quarter = (
        modeled_travel(displacement, support, tilt_transfer=0.25) / ROTOR_RADIUS_MM
    )
    rotor = packets_for_angle(full, phase, schedule)
    damped = packets_for_angle(quarter, phase, schedule)
    offset = SUPPORT_OFFSETS[
        (phase * len(SUPPORT_OFFSETS) // PACKET_SAMPLES) % len(SUPPORT_OFFSETS)
    ]
    base = packets_for_angle(
        support,
        (phase + offset) % PACKET_SAMPLES,
        schedule,
        support=True,
        transition=transition,
    )
    captured = np.arange(len(rotor.angle)) / RATE
    alone = latest_released(*rotor, captured, ticks)
    partial_tilt = latest_released(*damped, captured, ticks)
    naive = alone - latest_released(*base, captured, ticks)
    matched = matched_level(rotor, base, ticks)
    forecast = short_forecast(rotor, base, ticks, captured, matched)
    skewed = matched_level(rotor, base, ticks, skew_ticks=round(0.030 * RATE))
    drift = matched_level(rotor, base, ticks, clock_rate_error=0.01)
    return ticks, DRIVE.distance(
        ROTOR_RADIUS_MM
        * np.column_stack(
            (alone, partial_tilt, naive, matched, forecast, skewed, drift)
        )
    )


def standing_waves(time, displacement, support, _anchors, phase):
    waves = {"optical width": displacement}
    for delivery in STANDING_ARRIVAL:
        ticks, estimates = observe(displacement, support, RATE, phase, delivery)
        for mode, values in zip(MODES, estimates.T, strict=True):
            waves[f"{delivery} {mode}"] = previous_sample(
                ticks, values, np.round(time, 9)
            )
    return waves


def fixed_holds(people, axis):
    rows = {name: [] for name in MODES}
    warmup = round(1 / DT)
    for track in people.values():
        for i, block in enumerate(hold_blocks(track)):
            tilt = np.r_[np.repeat(block[0, axis], warmup), block[:, axis]]
            for position in (-4.0, 4.0):
                time, results = observe(
                    np.full(len(tilt), position),
                    tilt,
                    RATE,
                    i % 3 * (PACKET_SAMPLES // 3),
                    "jitter",
                )
                for name, result in zip(MODES, results[time >= 1].T, strict=True):
                    complete = bool(np.isfinite(result).all())
                    error = (
                        float(np.mean(np.abs(result - position)) / track["span"])
                        if complete
                        else None
                    )
                    width = (
                        float(np.ptp(np.quantile(result, [0.05, 0.95])) / track["span"])
                        if complete
                        else None
                    )
                    rows[name].append((complete, error, width))
    report = {}
    for name, values in rows.items():
        observed = [(error, width) for complete, error, width in values if complete]
        report[name] = {
            "holds": len(values),
            "complete": len(observed),
            "steady_and_accurate": sum(
                max(error, width) <= 0.10 for error, width in observed
            ),
            "median_width": float(np.median([width for _, width in observed]))
            if observed
            else None,
        }
    return report


def report(optics):
    development, held_out = cohorts(optics)
    axis = select_axis(development)
    blocks = [
        block for track in held_out.values() for block in motion_blocks(track, axis)
    ]
    return clean(
        {
            "source": DATASET,
            "axle_degrees_from_front_to_back": AXLES[axis],
            "standing": standing_scores(
                held_out,
                axis,
                build_waves=standing_waves,
                modes=STANDING_MODES,
                setup_transfer=0,
            ),
            "fixed_holds": fixed_holds(held_out, axis),
            "reversals": {
                delivery: reversals(
                    blocks,
                    RATE,
                    delivery,
                    observe=observe,
                    names=MODES,
                    update_hz=DISPLAY_HZ,
                )
                for delivery in ("jitter", "loss")
            },
            "box_holds": {
                delivery: box(RATE, delivery, observe=observe, names=MODES)
                for delivery in ("jitter", "loss")
            },
        }
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--optics", type=Path, required=True)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        print(json.dumps(report(args.optics), indent=2, allow_nan=False))
