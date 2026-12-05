# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Estimate chest level and velocity using each completed H10 packet once."""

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
from polar_repeat_setup import MAX_AGE
from polar_stage_centers import packet_static_level
from reconstruct_pilot_feedback import PACKET_SAMPLES, ROOT
from threadpoolctl import threadpool_limits

TAIL = 12
DENSITIES = (0.03, 0.3, 3.0, 30.0, 300.0)
HORIZONS = (0.0, 0.12, 0.25, 0.4)
SETTINGS = tuple(product(("fixed", "noise-weighted"), DENSITIES, HORIZONS))
STATE_NAMES = tuple(f"{noise} q={q:g}, lead {h:g} s" for noise, q, h in SETTINGS)
SHARES = (0.25, 0.5)
NAMES = (
    BASE,
    *STATE_NAMES,
    *(f"{100 * k:g}% state: {name}" for k in SHARES for name in STATE_NAMES),
)


def tail_variance(tail):
    """Measure departures from linear motion in the 12 available height samples."""
    relative = tail - tail[:, :1]
    time = np.arange(TAIL) - (TAIL - 1) / 2
    slope = (relative @ time) / (time @ time)
    residue = relative - relative.mean(axis=1, keepdims=True) - slope[:, None] * time
    return np.mean(residue**2, axis=1)


def measurement_variance(values, setup):
    normal = max(1e-10, float(np.median(values[setup])))
    return np.clip(values / normal, 0.25, 16.0)


def packet_states(packet, level, noise):
    """Filter levels at actual packet intervals using a position and velocity state."""
    q = np.tile(DENSITIES, 2)
    if not (
        len(packet) == len(level) == len(noise)
        and len(packet)
        and np.isfinite(packet).all()
        and np.isfinite(level).all()
        and (np.isfinite(noise) & (noise > 0)).all()
        and (np.diff(packet) > 0).all()
    ):
        raise ValueError(
            "Expected finite, ordered packet levels and positive observation variances"
        )
    height, speed = np.empty((2, len(level), len(q)))
    k = len(DENSITIES)
    for i, dt in enumerate(np.diff(packet, prepend=-np.inf)):
        r = np.r_[np.ones(k), np.full(k, noise[i])]
        if dt > MAX_AGE:
            x = np.full(len(q), level[i])
            v = np.zeros(len(q))
            p00, p01, p11 = r.copy(), np.zeros(len(q)), q.copy()
        else:
            # Integrated white acceleration. The observation measures level
            # only, so the velocity update comes from the cross-covariance.
            pv = p01 + dt * p11 + q * dt**2 / 2
            px = p00 + 2 * dt * p01 + dt**2 * p11 + q * dt**3 / 3
            vv = p11 + q * dt
            innovation = (level[i] - x) - dt * v
            g0, g1 = px / (px + r), pv / (px + r)
            x += dt * v + g0 * innovation
            v += g1 * innovation
            p00, p01, p11 = g0 * r, g1 * r, vv - g1 * pv
        height[i], speed[i] = x, v
    return height, speed


def emitted_levels(packet, level, noise, clock):
    """Project the newest available state for at most the selected time horizon."""
    height, speed = packet_states(packet, level, noise)
    latest = np.searchsorted(packet, clock, side="right") - 1
    index = np.maximum(0, latest)
    age = clock - packet[index]
    use = (latest >= 0) & (age <= MAX_AGE)
    # The tail mean represents an interval centered 55 ms before its release.
    lead = np.minimum(age[:, None] + 0.055, HORIZONS)
    projected = height[index, :, None] + speed[index, :, None] * lead[:, None]
    return np.where(use[:, None], projected.reshape(len(clock), -1), np.nan)


def score_simulation():
    time = np.arange(4608) / 100
    command = np.interp(
        time,
        (0, 2, 4, 8, 8.6, 12.6, 13.8, 17.8, 18.5, 23, 24.5, 29, 34, 39),
        (
            -0.8,
            -0.8,
            1.8,
            1.8,
            -0.8,
            -0.8,
            -0.66,
            -0.66,
            0.65,
            0.65,
            0.2,
            0.2,
            1.2,
            1.2,
        ),
    )
    clock = time[::10]
    clean = command.reshape(-1, PACKET_SAMPLES)[:, -TAIL:]
    native = clean.copy()
    # Deterministic measurement variation including a short disruptive burst.
    rng = np.random.default_rng(413)
    native += rng.normal(0, 0.025, native.shape)
    native[17:21] += 0.12 * np.sin(np.arange(TAIL))[None, :] + 0.14
    release = time[PACKET_SAMPLES - 1 :: PACKET_SAMPLES]
    noise = measurement_variance(tail_variance(native), release < 2)
    bank = emitted_levels(release, native.mean(axis=1), noise, clock)
    noiseless = emitted_levels(
        release, clean.mean(axis=1), np.ones(len(release)), clock
    )
    targets = ((4, 8, 1.8), (8.6, 12.6, -0.8), (13.8, 17.8, -0.66))
    result = {}
    for i, name in enumerate(STATE_NAMES):
        late = [bank[(clock >= end - 1) & (clock < end), i] for _, end, _ in targets]
        result[name] = {
            "max_clean_settled_error": float(
                max(
                    np.max(
                        abs(noiseless[(clock >= end - 1) & (clock < end), i] - target)
                    )
                    for _, end, target in targets
                )
            ),
            "max_noisy_hold_width_after_first_second": float(
                max(
                    np.ptp(
                        np.quantile(
                            bank[(clock >= begin + 1) & (clock < end), i], (0.05, 0.95)
                        )
                    )
                    for begin, end, _ in targets
                )
            ),
            "last_second_high": float(np.median(late[0])),
            "last_second_low": float(np.median(late[1])),
            "late_small_rise_gain": float(
                (np.median(late[2]) - np.median(late[1])) / 0.14
            ),
        }
    return result


def packet_levels(streams, timeline, tracker, gain):
    """Reconstruct the frozen static levels and packet uncertainty used by the state filters."""
    stamps, raw, rate = streams["Accelerometer"]
    native = raw.reshape(-1, PACKET_SAMPLES, 3)[:, -TAIL:] / 1000
    np.testing.assert_array_equal(
        stamps[PACKET_SAMPLES - 1 :: PACKET_SAMPLES], timeline.packet
    )
    if rate != 100:
        raise ValueError("Expected the two 100 Hz H10 recordings")
    static = gain * packet_static_level(tracker, timeline.xyz)
    raw_level = gain * packet_static_level(tracker, native)
    start, stop = timeline.periods["pre_baseline"]
    setup = (timeline.packet >= start) & (timeline.packet < stop)
    noise = measurement_variance(tail_variance(raw_level), setup)
    return static, noise


def report(data, replay):
    variance = []

    def build(streams, timeline, parent, tracker, settings):
        gain = settings["gain"]
        static, noise = packet_levels(streams, timeline, tracker, gain)
        variance.append(np.quantile(noise, (0.05, 0.5, 0.95)).tolist())
        waves = emitted_levels(timeline.packet, static, noise, timeline.clock)
        current = gain * parent
        waves = np.where(np.isfinite(current[:, None]), waves, np.nan)
        blends = [
            current[:, None] + share * (waves - current[:, None]) for share in SHARES
        ]
        return np.column_stack((current, waves, *blends))

    pilots = read_pilots(data, replay, build, chronological=True)
    earlier, _ = summarize(pilots, development=True, names=NAMES)
    later, rests = summarize(pilots, development=False, names=NAMES)
    selected, eligible = choose(earlier, names=NAMES)
    for i, name in enumerate(NAMES):
        later[name]["uncued_pace"] = uncued_pace(rests, i)
    return {
        "selection": selected,
        "eligible": eligible,
        "earlier": earlier,
        "later": later,
        "observation_variance_multiplier_p05_p50_p95": variance,
        "simulated": score_simulation(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
