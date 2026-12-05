# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Test acceleration-integrated height changes between presumed zero-velocity turns."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import BASE, read_pilots, summarize, uncued_pace
from benchmark_polar_only import packet_grid
from benchmark_rest_breaks import rest_breaks
from benchmark_streaming_turns import ReversalDetector
from benchmark_volitional_feedback import belt_extrema
from polar_stage_centers import packet_static_level
from reconstruct_pilot_feedback import PACKET_SAMPLES, ROOT
from threadpoolctl import threadpool_limits

G = 9.80665
MAX_NATIVE_GAP = 0.12
REVERSALS = (0.08, 0.16)
SHARES = (0.25, 0.5)
NAMES = (
    BASE,
    *(
        f"{source} turn {turn:g}, mix {mix:g}"
        for turn in REVERSALS
        for source in ("radial", "tilt-only control")
        for mix in SHARES
    ),
)


def turn_displacement(time, radial_g, start, stop, available=None):
    """Integrate after removing the constant bias that would leave nonzero end velocity."""
    n = len(time) if available is None else available
    left = np.searchsorted(time[:n], start, side="right") - 1
    right = np.searchsorted(time[:n], stop, side="left")
    if not (left >= 0 and right < n and 0.7 <= stop - start <= 7.0):
        return None
    if np.max(np.diff(time[left : right + 1])) > MAX_NATIVE_GAP:
        return None
    interior = slice(left + 1, right)
    sample = np.r_[start, time[interior], stop]
    acceleration = np.r_[
        np.interp(start, time[left : left + 2], radial_g[left : left + 2]),
        radial_g[interior],
        np.interp(stop, time[right - 1 : right + 1], radial_g[right - 1 : right + 1]),
    ]
    dt = np.diff(sample)
    # Acceleration is piecewise linear. Subtract the time-weighted mean,
    # then integrate acceleration times the remaining travel time exactly.
    acceleration -= acceleration[0]
    acceleration -= (dt @ (acceleration[:-1] + acceleration[1:]) / 2) / (stop - start)
    weight = stop - sample
    a, b = acceleration[:-1], acceleration[1:]
    first, last = weight[:-1], weight[1:]
    return float(G * (dt @ (2 * first * a + first * b + last * a + 2 * last * b)) / 6)


def native_acceleration(stamps, raw, *, spread_packet_times=False):
    """Reconstruct acquisition order within each measured packet interval."""
    ends = stamps[PACKET_SAMPLES - 1 :: PACKET_SAMPLES]
    maximum_period = 0.75 if spread_packet_times else 0.36
    period = np.r_[0.36, np.minimum(maximum_period, np.diff(ends))]
    offsets = np.arange(PACKET_SAMPLES - 1, -1, -1) / PACKET_SAMPLES
    reconstructed = (ends[:, None] - period[:, None] * offsets).ravel()
    radial = np.linalg.norm(raw, axis=1) / 1000
    return reconstructed, radial


def cue_calibration(time, radial, start, available):
    """Use only the three complete normal-cue transitions in the 20 s setup."""
    landmarks = start + np.arange(2.5, 20, 5)
    movement = np.array(
        [
            turn_displacement(time, radial, a, b, available)
            for a, b in zip(landmarks[:-1], landmarks[1:], strict=True)
        ],
        dtype=float,
    )
    if not np.isfinite(movement).all():
        raise ValueError("The fixed setup lacks a complete 20-second turn sequence")
    delta = np.array([-0.5, 0.5, -0.5])
    # A weak conversion prior prevents arbitrarily large gains from near-zero
    # measured displacement. It uses no same-wearer Vernier observations.
    gain = (movement @ delta) / (movement @ movement + 0.005**2)
    return float(gain), movement


def causal_correction(clock, direct, native, radial, release, resets, gain, reversal):
    """Update height correction only when an independently detected turn is confirmed."""
    detector = ReversalDetector(reversal)
    written = np.zeros(len(clock))
    reset_ticks = set(np.searchsorted(clock, resets))
    newest = np.searchsorted(release, clock, side="right") - 1
    packet_centers = (
        native[: len(release) * PACKET_SAMPLES]
        .reshape(-1, PACKET_SAMPLES)[:, -12:]
        .mean(axis=1)
    )
    previous_turn = None
    offset = 0.0
    count = 0
    for i, current in enumerate(direct):
        if i in reset_ticks or not np.isfinite(current) or clock[i] < resets[0]:
            detector.reset()
            previous_turn = None
            offset = 0.0
            continue
        event = detector.step(i, current)
        if event is not None:
            _, turn, confirmed = event
            if previous_turn is not None and newest[previous_turn] >= 0:
                # Associate each Polar turn with the center of the freshest
                # packet tail, not with the display tick that reused it.
                available = PACKET_SAMPLES * (newest[confirmed] + 1)
                displacement = turn_displacement(
                    native,
                    radial,
                    packet_centers[newest[previous_turn]],
                    packet_centers[newest[turn]],
                    available,
                )
                if displacement is not None:
                    tilt = direct[turn] - direct[previous_turn]
                    offset = float(
                        np.clip(offset + gain * displacement - tilt, -0.5, 0.5)
                    )
                    count += 1
            previous_turn = turn
        written[i] = offset
    return written, count


def turn_rows(time, reference, polar, native, radial, gain):
    peaks, troughs = belt_extrema(
        reference, np.ptp(np.quantile(reference, (0.05, 0.95)))
    )
    turns = sorted(
        [*(zip(peaks, np.ones(len(peaks)))), *(zip(troughs, -np.ones(len(troughs))))]
    )
    rows = []
    for (a, ka), (b, kb) in zip(turns[:-1], turns[1:], strict=True):
        change = reference[b] - reference[a]
        if ka == kb or abs(change) < 0.05:
            continue
        metres = turn_displacement(native, radial, time[a], time[b])
        if metres is not None:
            rows.append(
                (change, polar[b] - polar[a], gain * metres, metres, time[b] - time[a])
            )
    return rows


def turn_summary(rows):
    a = np.asarray(rows)
    return {
        "turn_to_turn_intervals": len(a),
        "median_duration_s": float(np.median(a[:, 4])),
        "median_absolute_integrated_mm": float(1000 * np.median(abs(a[:, 3]))),
        "methods": {
            name: {
                "direction_correct": int((a[:, 0] * a[:, col] > 0).sum()),
                "signed_r": float(np.corrcoef(a[:, 0], a[:, col])[0, 1]),
                "median_abs_change_error": float(np.median(abs(a[:, 0] - a[:, col]))),
            }
            for name, col in ((BASE, 1), ("integrated from Vernier turn times", 2))
        },
    }


def simulation():
    time = np.arange(1200) / 100
    z = (np.arange(64) + 0.5) / 64
    angle = np.arange(64) * np.pi * (3 - np.sqrt(5))
    radius = np.sqrt(1 - z**2)
    orientations = np.column_stack((radius * np.cos(angle), radius * np.sin(angle), z))
    result = []
    for travel_time in (0.8, 2.0, 4.0, 6.0):
        move = (time >= 1) & (time < 1 + travel_time)
        raw_mg = np.full(len(time), 997.0)
        acceleration = 0.005 * (np.pi / travel_time) ** 2 / 2
        raw_mg[move] += (
            1000 / G * acceleration * np.cos((time[move] - 1) * np.pi / travel_time)
        )
        rounded_mm = [
            1000
            * turn_displacement(
                time,
                np.linalg.norm(np.rint(raw_mg[:, None] * axis), axis=1) / 1000,
                1,
                1 + travel_time,
            )
            for axis in orientations
        ]
        result.append(
            {
                "move_s": travel_time,
                "peak_dynamic_mg": 1000 * acceleration / G,
                "true_mm": 5.0,
                "unrounded_mm": 1000
                * turn_displacement(time, raw_mg / 1000, 1, 1 + travel_time),
                "rounded_mm": 1000
                * turn_displacement(time, np.rint(raw_mg) / 1000, 1, 1 + travel_time),
                "rounded_orientations_within_1mm": int(
                    (abs(np.asarray(rounded_mm) - 5) <= 1).sum()
                ),
                "rounded_orientations_median_absolute_error_mm": float(
                    np.median(abs(np.asarray(rounded_mm) - 5))
                ),
            }
        )
    return result


def report(data, replay, *, spread_packet_times=False):
    inputs = []
    oracle = [[], []]

    def build(streams, t, parent, tracker, settings):
        stamps, raw, rate = streams["Accelerometer"]
        if rate != 100:
            raise ValueError("Expected the archived 100 Hz H10 stream")
        native, radial = native_acceleration(
            stamps, raw, spread_packet_times=spread_packet_times
        )
        np.testing.assert_array_equal(
            native[PACKET_SAMPLES - 1 :: PACKET_SAMPLES], t.packet
        )
        start, stop = t.windows[settings["gain_setup_trial"] - 1][-2:]
        available = PACKET_SAMPLES * np.searchsorted(t.packet, stop, side="right")
        beta, setup_travel = cue_calibration(native, radial, start, available)
        parent = settings["gain"] * parent
        levels = settings["gain"] * packet_static_level(tracker, t.xyz)
        grid, _, _ = packet_grid(t.packet, levels[:, None], t.clock)
        direct = np.where(np.isfinite(parent), grid[:, 0], np.nan)
        marks, labels, _ = streams["markers"]
        breaks = [
            (str(n), a)
            for n, a, _, _ in rest_breaks(marks, labels, t.windows, streams["stim"][0])
        ]
        breaks.append(("final", t.periods["post_baseline"][0]))
        resets = sorted(
            [
                stop,
                *(marks[np.asarray(labels) == "baseline_end"]),
                *(a + 10 for _, a in breaks),
            ]
        )
        resets = [a for a in resets if a >= stop]
        waves, events = [parent], []
        for reversal in REVERSALS:
            correction, count = causal_correction(
                t.clock, direct, native, radial, t.packet, resets, beta, reversal
            )
            tilt_control, control_count = causal_correction(
                t.clock, direct, native, radial, t.packet, resets, 0.0, reversal
            )
            if count != control_count:
                raise ValueError("The tilt-only control must use the same event times")
            waves.extend(parent + mix * correction for mix in SHARES)
            waves.extend(parent + mix * tilt_control for mix in SHARES)
            events.append(count)
        inputs.append(
            (t.clock, native, radial, beta, setup_travel, events, dict(breaks))
        )
        return np.column_stack(waves)

    def observe(trial, take, belt, wave):
        if trial.repeat >= 5:
            clock, native, radial, gain, _, _, _ = inputs[trial.pilot - 1]
            oracle[trial.pilot - 1].extend(
                turn_rows(clock[take], belt, wave[:, 0], native, radial, gain)
            )

    pilots = read_pilots(data, replay, build, chronological=True, observe_trial=observe)
    rests_oracle = []
    for (_, rests), (_, native, radial, gain, _, _, breaks) in zip(
        pilots, inputs, strict=True
    ):
        rows = []
        for r in rests:
            if r["name"] != "9":
                valid = np.isfinite(r["belt"]) & np.isfinite(r["wave"][:, 0])
                rows.extend(
                    turn_rows(
                        r["time"][valid] + breaks[r["name"]],
                        r["belt"][valid],
                        r["wave"][valid, 0],
                        native,
                        radial,
                        gain,
                    )
                )
        rests_oracle.append(turn_summary(rows))
    later, rests = summarize(pilots, development=False, names=NAMES)
    for i, name in enumerate(NAMES):
        later[name]["uncued_pace"] = uncued_pace(rests, i)
    return {
        "spread_packet_times": spread_packet_times,
        "polar_only_setup_and_events": [
            {
                "spans_per_metre": beta,
                "setup_transitions_mm": (1000 * distances).tolist(),
                "updates": events,
            }
            for _, _, _, beta, distances, events, _ in inputs
        ],
        "vernier_turn_diagnostic_paced": [turn_summary(rows) for rows in oracle],
        "vernier_turn_diagnostic_uncued": rests_oracle,
        "reserved_causal": later,
        "fixed_angle_five_mm_simulation": simulation(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    cli.add_argument("--spread-packet-times", action="store_true")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(
            json.dumps(
                report(
                    args.data, args.replay, spread_packet_times=args.spread_packet_times
                ),
                indent=2,
                allow_nan=False,
            )
        )
