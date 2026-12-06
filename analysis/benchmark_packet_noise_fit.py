# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Test causal packet fits weighted by noise learned from earlier Polar rest."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import BASE, choose, read_pilots, summarize
from benchmark_causal_trend_filter import PARENT
from benchmark_packet_coupling import levels, pace_in_pilot_rests
from benchmark_polar_only import spans
from benchmark_quiet_levels import PRIMARY
from benchmark_rotor_axis_setup import (
    ADJUSTED_HOLDS_S,
    FULL_HOLDS_S,
    PROFILE_S,
    positions,
)
from numpy.lib.stride_tricks import sliding_window_view
from polar_repeat_setup import HZ
from polar_stage_centers import packet_static_level
from polar_vibration import REPLAY_RECIPE
from reconstruct_pilot_feedback import ROOT, previous_indices
from scipy.linalg import toeplitz
from scipy.signal import savgol_filter
from threadpoolctl import threadpool_limits

SETTINGS = {
    f"{noise} · {count} packets · degree {degree}": (noise, count, degree)
    for noise in ("independent weights", "rest covariance")
    for count in (4, 6, 8)
    for degree in (1, 2)
}
LIMITS = {
    f"rest covariance · {count} packets · degree {degree} · {limit:g} SD limit": (
        f"rest covariance · {count} packets · degree {degree}",
        limit,
    )
    for count in (6, 8)
    for degree in (1, 2)
    for limit in (1.5, 3)
}
NAMES = (PARENT, *SETTINGS, *LIMITS)
SETUP_SECONDS = 60
NOISE_WINDOW = 13


def earlier_covariance(parent, packets, selected):
    """Estimate stationary packet noise without any respiratory reference labels."""
    fresh = np.r_[False, np.diff(packets) == 1]
    runs = spans(selected & np.isfinite(parent) & (packets >= 0))
    largest = max(count for _, count, _ in SETTINGS.values())
    products = np.zeros(largest)
    observed = 0
    for run in runs:
        captures = np.flatnonzero(fresh[run]) + run.start
        gaps = np.flatnonzero(np.diff(packets[captures]) != 1) + 1
        for indices in np.split(captures, gaps):
            if len(indices) < NOISE_WINDOW + largest:
                continue
            data = parent[indices]
            residue = data - savgol_filter(data, NOISE_WINDOW, 2)
            residue = residue[NOISE_WINDOW // 2 : -(NOISE_WINDOW // 2)]
            observed += len(residue)
            for lag in range(largest):
                count = len(residue) - lag
                products[lag] += residue[:count] @ residue[lag:]
    if observed < 30:
        raise ValueError("Need at least 30 earlier Polar noise residuals")
    if products[0] <= 1e-14:
        return np.eye(largest), 0.0, observed
    # One denominator gives a positive semidefinite lag matrix, including at the edges.
    covariance = toeplitz(products / products[0])
    return 0.8 * covariance + 0.2 * np.eye(largest), products[0] / observed, observed


def endpoint_weights(times, covariance, degree):
    """Minimum variance weights that reproduce polynomials at the last timestamp."""
    relative = (times - times[..., -1:]) / (times[..., -1:] - times[..., :1])
    design = relative[..., :, None] ** np.arange(degree + 1)
    scaled = np.linalg.solve(covariance, design)
    gram = design.swapaxes(-1, -2) @ scaled
    rhs = np.zeros((degree + 1, 1))
    rhs[0] = 1
    return (
        scaled
        @ np.linalg.solve(gram, np.broadcast_to(rhs, (*gram.shape[:-2], degree + 1, 1)))
    )[..., 0]


def readouts(values, packets, packet_time, covariance, variance):
    output = np.repeat(values[:, None], len(NAMES), axis=1)
    for section in spans(np.isfinite(values) & (packets >= 0)):
        readings = values[section]
        packet_ids = packets[section]
        starts = np.r_[0, 1 + np.flatnonzero(np.diff(packet_ids) != 0)]
        observed = readings[starts]
        ids = packet_ids[starts]
        correction = np.zeros((len(starts), len(NAMES) - 1))
        standard_deviation = {}
        for col, (name, (noise, count, degree)) in enumerate(SETTINGS.items()):
            if len(starts) < count:
                continue
            histories = sliding_window_view(ids, count)
            ready = np.all(np.diff(histories, axis=1) == 1, axis=1)
            valid = np.flatnonzero(ready)
            fit = (
                covariance[:count, :count]
                if noise == "rest covariance"
                else np.eye(count)
            )
            weights = endpoint_weights(packet_time[histories[ready]], fit, degree)
            rows = sliding_window_view(observed, count)[ready]
            change = np.sum((rows - rows[:, -1:]) * weights, axis=1)
            correction[valid + count - 1, col] = change
            weights[:, -1] -= 1
            noise_amplitude = np.zeros(len(starts))
            noise_amplitude[valid + count - 1] = np.sqrt(
                variance * np.sum((weights @ fit) * weights, axis=1)
            )
            standard_deviation[name] = noise_amplitude
        for col, (source, limit) in enumerate(LIMITS.values(), start=len(SETTINGS)):
            if source in standard_deviation:
                radius = limit * standard_deviation[source]
                delta = correction[:, NAMES.index(source) - 1]
                correction[:, col] = np.clip(delta, -radius, radius)
        output[section, 1:] += np.repeat(
            correction, np.diff(np.r_[starts, len(readings)]), axis=0
        )
    return output


def simulated_holds(tracking_noise_hz=0.93):
    packet_time = np.arange(-SETUP_SECONDS, PROFILE_S[-1], 0.36)
    tick = np.arange(-SETUP_SECONDS * HZ, PROFILE_S[-1] * HZ) / HZ
    packet = previous_indices(packet_time, tick)
    measured = 0.5 + positions(packet_time) / 8
    frequency = np.where(packet_time < 0, 0.93, tracking_noise_hz)
    sync_error = 0.06 * np.sin(2 * np.pi * frequency * packet_time)
    rng = np.random.default_rng(42)
    noisy = measured + sync_error + rng.normal(0, 0.015, len(packet_time))
    covariance, variance, _ = earlier_covariance(noisy[packet], packet, tick < 0)
    exact = readouts(measured[packet], packet, packet_time, covariance, variance)
    estimates = readouts(noisy[packet], packet, packet_time, covariance, variance)
    truth = 0.5 + positions(tick) / 8
    first = [
        (tick >= start) & (tick < start + 1)
        for start, _ in (*FULL_HOLDS_S, *ADJUSTED_HOLDS_S)
    ]
    final = [
        (tick >= end - 1) & (tick < end)
        for _, end in (*FULL_HOLDS_S, *ADJUSTED_HOLDS_S)
    ]
    one_second = np.max(
        [np.mean(np.abs(estimates[x] - truth[x, None]), axis=0) for x in first], axis=0
    )
    held = np.max(
        [np.max(np.abs(exact[x] - truth[x, None]), axis=0) for x in final], axis=0
    )
    width = np.max([np.ptp(estimates[x], axis=0) for x in final], axis=0)
    start = np.array([3, -2])[:, None]
    finals = np.stack([np.median(exact[x], axis=0) for x in final])
    gain = (finals[2:] - start) / np.array([-0.06, 0.06])[:, None]
    return {
        name: {
            "worst_first_second_mae": float(one_second[col]),
            "worst_clean_last_second_error": float(held[col]),
            "worst_noisy_last_second_width": float(width[col]),
            "small_adjustment_gain": gain[:, col].tolist(),
        }
        for col, name in enumerate(NAMES)
    }


def report(data, replay):
    setup = []

    def build(streams, timeline, parent, tracker, settings):
        before = timeline.periods["pre_baseline"][1]
        early = (timeline.clock >= before - SETUP_SECONDS) & (timeline.clock < before)
        packets = previous_indices(timeline.packet, timeline.clock)
        direct = packet_static_level(tracker, timeline.xyz)
        rest_levels = np.where(packets >= 0, direct[packets], np.nan)
        covariance, variance, count = earlier_covariance(rest_levels, packets, early)
        setup.append(
            {
                "noise_residuals": count,
                "lag_correlation": covariance[0, 1:].tolist(),
                "noise_sd": float(np.sqrt(variance)),
            }
        )
        _, published = levels(
            timeline,
            streams,
            parent,
            settings,
            tilt_training=True,
            recipe=REPLAY_RECIPE,
        ).T
        ready = timeline.clock >= timeline.windows[settings["gain_setup_trial"] - 1][-1]
        estimates = readouts(
            np.where(ready, published, np.nan),
            packets,
            timeline.packet,
            covariance,
            variance * settings["gain"] ** 2,
        )
        estimates[~ready] = published[~ready, None]
        return estimates

    pilots = read_pilots(data, replay, build, chronological=True)
    result = {
        "polar_setup": setup,
        "simulated": simulated_holds(),
        "simulated_changed_jitter": simulated_holds(tracking_noise_hz=0.64),
    }
    for stage, earlier in (("development", True), ("reserved", False)):
        scores, rests = summarize(pilots, earlier, names=NAMES)
        error = np.concatenate([r["errors"] for r in rests])
        width = np.concatenate([r["motion"] for r in rests])
        for i, method in enumerate(NAMES):
            scores[method]["uncued_pace"] = pace_in_pilot_rests(rests, i)
            scores[method]["quiet_height_and_width_pass"] = int(
                ((error[:, i] <= PRIMARY) & (width[:, i] <= PRIMARY)).sum()
            )
        result[stage] = scores
    comparison = {
        BASE if name == PARENT else name: row
        for name, row in result["development"].items()
    }
    selection, _ = choose(comparison, names=tuple(comparison))
    result["selected"] = PARENT if selection == BASE else selection
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    parser.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
