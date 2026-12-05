# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare motion-aware robust XYZ estimates at the existing Polar packet clock."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import (
    BASE,
    choose,
    read_pilots,
    summarize,
    uncued_pace,
)
from benchmark_packet_latency import phase_components
from benchmark_packet_location import HUBER, MEAN, locations
from reconstruct_pilot_feedback import PACKET_SAMPLES, ROOT
from threadpoolctl import threadpool_limits

TAIL = 12
NAMES = (
    BASE,
    HUBER,
    "tail robust line",
    "full packet line",
    "full packet robust line",
    "blend depending on direction change",
)


def line_at_tail_center(samples, *, robust):
    """Fit XYZ against time and estimate it at the mean sample time of the packet tail."""
    time = np.arange(samples.shape[1], dtype=float)
    time -= time[-TAIL:].mean()
    centered = samples - samples[:, :1]
    weights = np.ones(centered.shape[:2])
    for step in range(9 if robust else 1):
        weights /= weights.sum(axis=1, keepdims=True)
        midpoint = weights @ time
        vector = np.sum(weights[:, :, None] * centered, axis=1)
        distance = time - midpoint[:, None]
        slope = (
            np.sum(
                (weights * distance)[:, :, None] * (centered - vector[:, None]),
                axis=1,
            )
            / np.sum(weights * distance**2, axis=1)[:, None]
        )
        if robust and step < 8:
            residual = (
                centered - vector[:, None] - distance[:, :, None] * slope[:, None]
            )
            norm = np.linalg.norm(residual, axis=2)
            cutoff = np.maximum(1.0, 1.5 * np.median(norm, axis=1))
            weights = cutoff[:, None] / np.maximum(norm, cutoff[:, None])
    return samples[:, 0] + vector - midpoint[:, None] * slope


def packet_bank(stamps, raw_mg, rate):
    packet, estimates = locations(stamps, raw_mg, rate)
    native = raw_mg[: len(packet) * PACKET_SAMPLES].reshape(-1, PACKET_SAMPLES, 3)
    tail = line_at_tail_center(native[:, -TAIL:], robust=True)
    full = line_at_tail_center(native, robust=True)
    # Three disjoint sample groups. A constant slope gives equal successive
    # displacements. A single step or reversal reduces reliance on older values.
    thirds = np.median(native.reshape(-1, 3, TAIL, 3), axis=2)
    steps = np.diff(thirds, axis=1)
    change = np.linalg.norm(steps[:, 1] - steps[:, 0], axis=1)
    travel = np.linalg.norm(steps, axis=2).sum(axis=1)
    weight = np.clip(1 - change / np.maximum(1, travel), 0, 1)
    return packet, {
        BASE: estimates[MEAN],
        HUBER: estimates[HUBER],
        NAMES[2]: tail / 1000,
        NAMES[3]: line_at_tail_center(native, robust=False) / 1000,
        NAMES[4]: full / 1000,
        NAMES[5]: (tail + weight[:, None] * (full - tail)) / 1000,
    }


def simulated_packets():
    """Feed all methods the same signed linear motion, compact pulses, and true steps."""
    stamps = np.arange(PACKET_SAMPLES**2) / 100
    phase = np.arange(PACKET_SAMPLES) - (PACKET_SAMPLES - 1) / 2
    level = np.linspace(-65, 65, PACKET_SAMPLES)
    ramp = np.where(np.arange(PACKET_SAMPLES) % 2, 1.4, -1.4)
    expected = level[:, None] + ramp[:, None] * phase
    raw = np.zeros((PACKET_SAMPLES, PACKET_SAMPLES, 3))
    raw[:, :, 0] = expected
    raw[:, :, 2] = 1000
    pulse_start = np.arange(PACKET_SAMPLES) % (PACKET_SAMPLES - 3)
    pulse = np.array([4.0, 20.0, 20.0, 4.0])
    noisy = raw.copy()
    noisy[
        np.arange(PACKET_SAMPLES)[:, None], pulse_start[:, None] + np.arange(4), 0
    ] += pulse
    step = raw.copy()
    step[:, :, 0] = level[:, None]
    step[:, -TAIL:, 0] += 18

    def errors(source, truth):
        _, bank = packet_bank(stamps, source.reshape(-1, 3), 100)
        return {
            name: float(np.max(np.abs(estimate[:, 0] * 1000 - truth)))
            for name, estimate in bank.items()
        }

    target = expected[:, -TAIL:].mean(axis=1)
    return {
        "clean_ramp_max_error_mg": errors(raw, target),
        "pulsed_ramp_max_error_mg": errors(noisy, target),
        "clean_step_max_error_mg": errors(step, level + 18),
    }


def report(data, replay):
    corrections = []

    def build(streams, timeline, parent, tracker, settings):
        packet, bank = packet_bank(*streams["Accelerometer"])
        np.testing.assert_array_equal(packet, timeline.packet)
        np.testing.assert_array_equal(bank[BASE], timeline.xyz)
        usable = np.isfinite(parent)
        gain = settings["gain"]
        rows = []
        for xyz in bank.values():
            height, history = phase_components(tracker, packet, xyz, timeline.clock)
            rows.append(
                np.where(usable, gain * (height + history @ tracker.pause_taps), np.nan)
            )
        np.testing.assert_allclose(
            rows[0][usable], gain * parent[usable], rtol=0, atol=1e-10
        )
        corrections.append(
            {
                name: np.quantile(
                    1000 * np.linalg.norm(xyz - bank[BASE], axis=1), (0.50, 0.95)
                ).tolist()
                for name, xyz in bank.items()
            }
        )
        return np.column_stack(rows)

    people = read_pilots(data, replay, build, chronological=True)
    earlier, _ = summarize(people, development=True, names=NAMES)
    later, rests = summarize(people, development=False, names=NAMES)
    choice, eligible = choose(earlier, names=NAMES)
    for col, name in enumerate(NAMES):
        later[name]["uncued_pace"] = uncued_pace(rests, col)
    return {
        "earlier": earlier,
        "selected_on_earlier_trials_and_rest": choice,
        "eligible_on_earlier_trials_and_rest": eligible,
        "later": later,
        "packet_difference_from_tail_mean_mg_p50_p95": corrections,
        "simulation": simulated_packets(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
