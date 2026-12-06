# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8", "pandas==3.0.1", "pyxdf==1.17.5"]
# ///
"""Select the longest Polar packet window whose level agrees with shorter fits."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import BASE, choose, read_pilots, summarize
from benchmark_causal_trend_filter import PARENT
from benchmark_packet_coupling import levels, pace_in_pilot_rests
from benchmark_packet_noise_fit import (
    SETUP_SECONDS,
    earlier_covariance,
    endpoint_weights,
)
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
from threadpoolctl import threadpool_limits

WINDOWS = (3, 5, 8)
THRESHOLDS = (1, 2, 3)
DEGREES = ("level", "line")
MIX_SPEED = (1, 2)
NAMES = (
    PARENT,
    *(f"{degree}, {n} packets" for degree in DEGREES for n in WINDOWS),
    *(f"adaptive {degree}, {k} SD" for degree in DEGREES for k in THRESHOLDS),
    *(f"mixed level and line, {k} SD" for k in MIX_SPEED),
)


def contrast_sd(difference, covariance, variance):
    return np.sqrt(
        np.maximum(variance * ((difference @ covariance) * difference).sum(axis=-1), 0)
    )


def widest_agreeing_window(fits, weights, covariance, variance):
    """Compare nested estimates using the noise of their difference."""
    shape = (fits.shape[0], len(THRESHOLDS))
    chosen = np.zeros(shape, dtype=int)
    thresholds = np.asarray(THRESHOLDS)
    for longer in range(1, fits.shape[1]):
        difference = weights[:, longer : longer + 1] - weights[:, :longer]
        noise = contrast_sd(difference, covariance, variance)
        movement = abs(fits[:, longer : longer + 1] - fits[:, :longer])
        within = movement[:, :, None] <= noise[:, :, None] * thresholds + 1e-10
        chosen = np.where(within.all(axis=1), longer, chosen)
    return chosen


def mix_lines(fits, weights, adaptive, covariance, variance):
    """Gradually favor the line as short-window slope rises above the noise."""
    movement = abs(fits[1, :, :2] - fits[0, :, :2])
    noise = contrast_sd(weights[1, :, :2] - weights[0, :, :2], covariance, variance)
    evidence = np.max(
        np.where(np.isfinite(movement), movement / (noise + 1e-10), 0), axis=1
    )
    line_share = np.minimum(evidence[:, None] / np.asarray(MIX_SPEED), 1)
    level, line = adaptive[:, :, THRESHOLDS.index(2), None]
    return level + line_share * (line - level)


def packet_filters(values, packets, packet_time, covariance, variance):
    """Apply one correction per received packet and discard fits across missing packets."""
    output = np.repeat(values[:, None], len(NAMES), axis=1)
    used = np.zeros((len(values), len(DEGREES) * len(THRESHOLDS)), dtype=int)
    for section in spans(np.isfinite(values) & (packets >= 0)):
        readings = values[section]
        ids = packets[section]
        starts = np.r_[0, 1 + np.flatnonzero(np.diff(ids) != 0)]
        observed, ids = readings[starts], ids[starts]
        if len(starts) < WINDOWS[0]:
            continue
        fits_by_degree = np.full((len(DEGREES), len(starts), len(WINDOWS)), np.nan)
        weight_by_degree = np.zeros((*fits_by_degree.shape, WINDOWS[-1]))
        adaptive_by_degree = np.zeros((len(DEGREES), len(starts), len(THRESHOLDS)))
        window_choice = np.zeros((len(starts), used.shape[1]), dtype=int)
        for degree, (fits, weights) in enumerate(
            zip(fits_by_degree, weight_by_degree, strict=True)
        ):
            for column, count in enumerate(WINDOWS):
                if len(ids) < count:
                    continue
                history_ids = sliding_window_view(ids, count)
                ready = np.all(np.diff(history_ids, axis=1) == 1, axis=1)
                fit_at = np.flatnonzero(ready) + count - 1
                weight = endpoint_weights(
                    packet_time[history_ids[ready]], covariance[:count, :count], degree
                )
                recent = sliding_window_view(observed, count)[ready]
                fits[fit_at, column] = ((recent - recent[:, -1:]) * weight).sum(axis=1)
                weights[fit_at, column, -count:] = weight

            first = degree * len(THRESHOLDS)
            have_short = np.isfinite(fits[:, 0])
            candidate = fits[have_short]
            chosen = widest_agreeing_window(
                candidate, weights[have_short], covariance, variance
            )
            adaptive_by_degree[degree, have_short] = np.take_along_axis(
                candidate, chosen, axis=1
            )
            window_choice[have_short, first : first + len(THRESHOLDS)] = np.asarray(
                WINDOWS
            )[chosen]
        correction = np.column_stack(
            (
                np.nan_to_num(fits_by_degree)
                .transpose(1, 0, 2)
                .reshape(len(starts), -1),
                adaptive_by_degree.transpose(1, 0, 2).reshape(len(starts), -1),
                mix_lines(
                    fits_by_degree,
                    weight_by_degree,
                    adaptive_by_degree,
                    covariance,
                    variance,
                ),
            )
        )
        repeat = np.diff(np.r_[starts, len(readings)])
        output[section, 1:] += np.repeat(correction, repeat, axis=0)
        used[section] = np.repeat(window_choice, repeat, axis=0)
    return output, used


def simulated(tracking_noise_hz):
    """Use known box levels and a slow-to-fast, freely changing synthetic rate."""
    durations = np.array([10, 9.5, 10.5, 4.5, 3.8, 4.2])
    ends = PROFILE_S[-1] + np.r_[0, np.cumsum(durations)]
    finish = ends[-1]

    def command(time):
        baseline = 0.5 + positions(time) / 8
        # Map elapsed time to its own cycle progress, with no phase jumps at transitions.
        phase = np.interp(time, ends, np.arange(len(ends)))
        return baseline + 0.25 * (1 - np.cos(2 * np.pi * phase))

    packet_time = np.arange(-SETUP_SECONDS, finish, 0.36)
    tick = np.arange(-SETUP_SECONDS * HZ, finish * HZ) / HZ
    packet = previous_indices(packet_time, tick)
    measured = command(packet_time)
    frequency = np.where(packet_time < 0, 0.93, tracking_noise_hz)
    rng = np.random.default_rng(42)
    jitter = 0.06 * np.sin(2 * np.pi * frequency * packet_time)
    noisy = measured + jitter + rng.normal(0, 0.015, len(packet_time))
    covariance, variance, _ = earlier_covariance(noisy[packet], packet, tick < 0)
    exact, _ = packet_filters(
        measured[packet], packet, packet_time, covariance, variance
    )
    estimates, _ = packet_filters(
        noisy[packet], packet, packet_time, covariance, variance
    )
    truth = command(tick)
    holds = (*FULL_HOLDS_S, *ADJUSTED_HOLDS_S)
    first = [(tick >= start) & (tick < start + 1) for start, _ in holds]
    final = [(tick >= end - 1) & (tick < end) for _, end in holds]
    target = np.array([3, -2, 2.94, -1.94])
    first_error = np.max(
        [np.mean(abs(estimates[x] - truth[x, None]), axis=0) for x in first], axis=0
    )
    final_error = np.max(
        [np.max(abs(exact[x] - truth[x, None]), axis=0) for x in final], axis=0
    )
    width = np.max([np.ptp(estimates[x], axis=0) for x in final], axis=0)
    last = np.stack([np.median(exact[x], axis=0) for x in final])
    gain = (last[2:] - last[:2]) / (target[2:, None] - target[:2, None])
    slow = (tick >= ends[0]) & (tick < ends[3])
    fast = (tick >= ends[3]) & (tick < ends[-1])

    def correlations(mask):
        return np.corrcoef(
            np.column_stack((truth[mask], estimates[mask])), rowvar=False
        )[0, 1:]

    return {
        name: {
            "worst_first_second_mae": float(first_error[col]),
            "worst_clean_last_second_error": float(final_error[col]),
            "worst_noisy_last_second_width": float(width[col]),
            "small_adjustment_gain": gain[:, col].tolist(),
            "simulated_slow_r": float(sr),
            "simulated_fast_r": float(fr),
        }
        for col, (name, sr, fr) in enumerate(
            zip(NAMES, correlations(slow), correlations(fast), strict=True)
        )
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
        gain = settings["gain"]
        _, published = levels(
            timeline,
            streams,
            parent,
            settings,
            tilt_training=True,
            recipe=REPLAY_RECIPE,
        ).T
        ready = timeline.clock >= timeline.windows[settings["gain_setup_trial"] - 1][-1]
        estimates, used = packet_filters(
            np.where(ready, published, np.nan),
            packets,
            timeline.packet,
            covariance,
            variance * gain**2,
        )
        estimates[~ready] = published[~ready, None]
        setup.append(
            {
                "noise_residuals": count,
                "noise_sd_display_spans": float(np.sqrt(variance) * gain),
                "window_counts_at_new_packets": [
                    np.bincount(column, minlength=WINDOWS[-1] + 1)[
                        list(WINDOWS)
                    ].tolist()
                    for column in used[np.r_[True, np.diff(packets) != 0]].T
                ],
            }
        )
        return estimates

    pilots = read_pilots(data, replay, build, chronological=True)
    result = {
        "polar_setup": setup,
        "matched_noise": simulated(0.93),
        "changed_noise": simulated(0.64),
    }
    for stage, earlier in (("development", True), ("reserved", False)):
        scores, rests = summarize(pilots, earlier, names=NAMES)
        error = np.concatenate([r["errors"] for r in rests])
        width = np.concatenate([r["motion"] for r in rests])
        samples = np.concatenate([r["quiet_samples"] for r in rests])
        belt = np.concatenate([r["quiet_reference"] for r in rests])
        # A diagnostic idealization that removes all motion while retaining the window's level.
        flattened = np.median(samples, axis=1, keepdims=True)
        flat_error = np.mean(abs(flattened - belt[:, :, None]), axis=1)
        for i, method in enumerate(NAMES):
            scores[method]["uncued_pace"] = pace_in_pilot_rests(rests, i)
            scores[method]["quiet_height_and_width_pass"] = int(
                ((error[:, i] <= PRIMARY) & (width[:, i] <= PRIMARY)).sum()
            )
            scores[method]["quiet_height_pass_if_flattened_in_hindsight"] = int(
                (flat_error[:, i] <= PRIMARY).sum()
            )
            scores[method]["quiet_height_mae_if_flattened_in_hindsight"] = float(
                np.median(flat_error[:, i])
            )
        result[stage] = scores
    comparison = {
        BASE if name == PARENT else name: row
        for name, row in result["development"].items()
    }
    selected, eligible = choose(comparison, names=tuple(comparison))
    result["selected"] = PARENT if selected == BASE else selected
    result["eligible"] = [PARENT if name == BASE else name for name in eligible]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    parser.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
