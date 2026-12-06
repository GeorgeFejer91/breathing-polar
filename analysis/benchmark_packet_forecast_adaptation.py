# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "matplotlib==3.10.8", "numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5",
#     "scikit-learn==1.8.0", "scipy==1.17.1", "threadpoolctl==3.6.0",
# ]
# ///
"""Weight H10 motion forecasts by their error on newly received Polar packets."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import BASE, DIRECT, choose, read_pilots, summarize
from benchmark_packet_band import band_fit
from benchmark_packet_coupling import levels, pace_in_pilot_rests
from benchmark_quiet_levels import PRIMARY
from benchmark_quiet_packet_band import minimum_width_trace, quantile_width
from benchmark_rotor_axis_setup import (
    ADJUSTED_HOLDS_S,
    FULL_HOLDS_S,
    PROFILE_S,
    positions,
)
from benchmark_setup_packet_forecast import (
    CADENCE_TOLERANCE,
    CORRECTION_LIMIT,
    NOMINAL_PERIOD,
    RATE,
    VIBRATION,
)
from polar_repeat_setup import HZ, MAX_AGE
from polar_stage_centers import packet_static_level
from polar_vibration import REPLAY_RECIPE
from reconstruct_pilot_feedback import PACKET_SAMPLES, ROOT
from score_wearer_control import cycle_score, waveform
from threadpoolctl import threadpool_limits

WINDOWS = (12, 24, 36)
HALF_LIVES_S = (0.72, 2.16, 7.20)
LOSS_SCALE = 0.05
BLOCK_ENDS_FROM_LAST = np.array([0.24, 0.12, 0.0])
FORECAST_NAMES = (
    DIRECT,
    "equal weight forecast",
    *(f"{s:g} s loss half-life" for s in HALF_LIVES_S),
)
BLENDS = (0.25, 0.5)
BLEND_NAMES = tuple(
    f"vibration + {weight:g} × {name}"
    for weight in BLENDS
    for name in FORECAST_NAMES[1:]
)
NAMES = (BASE, VIBRATION, *FORECAST_NAMES, *BLEND_NAMES, "maximal forecast endpoint")


def matched_pairs(sample_ends):
    return abs(np.diff(sample_ends) - NOMINAL_PERIOD) <= CADENCE_TOLERANCE + 1e-9


def native_errors(center, slopes, next_levels, sample_ends):
    """Score the preceding packet's predictions at the next packet's three block ends."""
    horizons = np.diff(sample_ends)[:, None] - BLOCK_ENDS_FROM_LAST
    advance = np.clip(horizons, 0.0, NOMINAL_PERIOD)[:, :, None]
    extra = np.clip(advance * slopes[:-1, None, :], -CORRECTION_LIMIT, CORRECTION_LIMIT)
    return center[:-1, None, None] + extra - next_levels[1:, :, None]


def forecast_rates(center, experts, next_levels, sample_ends):
    matched = matched_pairs(sample_ends)
    losses = np.mean(
        native_errors(center, experts, next_levels, sample_ends) ** 2, axis=1
    )
    half_lives = np.asarray(HALF_LIVES_S)[:, None]
    history = None
    velocity = np.zeros((len(center), len(FORECAST_NAMES)))
    for row in range(1, len(center)):
        if not matched[row - 1]:
            history = None
            continue
        loss = losses[row - 1]
        if history is None:
            history = np.broadcast_to(loss, (len(HALF_LIVES_S), len(loss)))
        else:
            retain = np.exp2(-(sample_ends[row] - sample_ends[row - 1]) / half_lives)
            history = retain * history + (1 - retain) * loss
        relative = history - history.min(axis=1, keepdims=True)
        weight = np.exp(-relative / LOSS_SCALE**2)
        velocity[row, 1] = experts[row].mean()
        velocity[row, 2:] = (weight @ experts[row]) / weight.sum(axis=1)
    return velocity


def packet_readouts(packets, sample_ends):
    observed = packets.reshape(-1, 3, 12).mean(axis=-1)
    center = observed[:, -1]
    rates = []
    for width in WINDOWS:
        time = np.arange(width) / RATE
        time -= time.mean()
        slopes = (packets[:, -width:] - packets[:, -1:]) @ time / (time @ time)
        rates.append(slopes)
    newest = rates[0]
    direction = np.sign(newest)
    limited = direction[:, None] * np.clip(
        np.column_stack(rates) * direction[:, None], 0.0, 2 * abs(newest[:, None])
    )
    experts = np.column_stack((np.zeros(len(center)), limited))
    extreme = direction * abs(limited).max(axis=1)
    extreme[~np.r_[False, matched_pairs(sample_ends)]] = 0.0
    blend_rates = forecast_rates(center, experts, observed, sample_ends)
    return center, np.column_stack((blend_rates, extreme)), observed


def render(center, rates, sample_ends, receipts, ticks):
    recent = np.searchsorted(receipts, ticks, side="right") - 1
    rows = np.maximum(0, recent)
    age = ticks - sample_ends[rows]
    lead = np.clip(age, 0.0, NOMINAL_PERIOD)[:, None]
    change = np.clip(lead * rates[rows], -CORRECTION_LIMIT, CORRECTION_LIMIT)
    fresh = (recent >= 0) & (age <= MAX_AGE)
    return np.where(fresh[:, None], center[rows, None] + change, np.nan)


def build_levels(streams, timeline, parent, tracker, settings, diagnostics):
    stamps, raw, rate = streams["Accelerometer"]
    receipts, clock = timeline.packet, timeline.clock
    np.testing.assert_array_equal(
        stamps[PACKET_SAMPLES - 1 :: PACKET_SAMPLES], receipts
    )
    if rate != RATE or raw.shape != (len(receipts) * PACKET_SAMPLES, 3):
        raise ValueError("Expected the two original 100 Hz H10 packet recordings")
    native = raw.reshape(-1, PACKET_SAMPLES, 3) / 1000
    packets = settings["gain"] * packet_static_level(tracker, native)
    center, velocity, observed = packet_readouts(packets, receipts)
    start, stop = timeline.periods["post_baseline"]
    keep = matched_pairs(receipts) & (receipts[:-1] >= start) & (receipts[1:] < stop)
    errors = native_errors(center, velocity, observed, receipts)[keep]
    direct, extreme = errors[:, :, 0], errors[:, :, -1]
    lowest_error = np.maximum(
        0, np.maximum(np.minimum(direct, extreme), -np.maximum(direct, extreme))
    )
    diagnostics.append(
        {
            "forecast_checks": len(errors),
            "next_polar_rmse": dict(
                zip(
                    FORECAST_NAMES,
                    np.sqrt(np.mean(errors[:, :, :-1] ** 2, axis=(0, 1))),
                    strict=True,
                )
            ),
            "lower_rmse_bound_any_weight_per_tick": float(
                np.sqrt(np.mean(lowest_error**2))
            ),
        }
    )

    estimates = render(center, velocity, receipts, receipts, clock)
    baseline, vibration = levels(
        timeline, streams, parent, settings, tilt_training=True, recipe=REPLAY_RECIPE
    ).T
    extra = estimates[:, 1:-1] - estimates[:, :1]
    blended = [vibration[:, None] + gain * extra for gain in BLENDS]
    endpoint = vibration + (estimates[:, -1] - estimates[:, 0])
    return np.column_stack((baseline, vibration, estimates[:, :-1], *blended, endpoint))


def simulation(noisy):
    """Exercise held levels, deliberate tiny changes and variable pace on a native clock."""
    periods = [9.5, 10.5, 9.2, 10.1, 4.2, 3.8, 2.2, 1.65, 1.8, 2.1]
    ends = PROFILE_S[-1] + np.r_[0, np.cumsum(periods)]

    def profile(time):
        phase = np.interp(time, ends, np.arange(len(ends)))
        return 0.5 + positions(time) / 8 + 0.24 * (1 - np.cos(2 * np.pi * phase))

    count = int((ends[-1] + 1) / NOMINAL_PERIOD)
    time = np.arange(-PACKET_SAMPLES, (count - 1) * PACKET_SAMPLES) / RATE
    sample_ends = time[PACKET_SAMPLES - 1 :: PACKET_SAMPLES]
    delay = np.resize([0.02, 0.07, 0.16, 0.06, 0.03], len(sample_ends))
    samples = profile(time)
    if noisy:
        samples += np.random.default_rng(42).normal(0, 0.035, len(samples))
        samples = np.round(samples / 0.015) * 0.015
        samples[792:804] += 0.18  # Movement unrelated to the commanded hold.
    packets = samples.reshape(-1, PACKET_SAMPLES)
    center, rates, _ = packet_readouts(packets, sample_ends)
    ticks = np.arange(0.1, ends[-1], 1 / HZ)
    bank = render(center, rates, sample_ends, sample_ends + delay, ticks)
    truth = profile(ticks)
    hold_windows = (*FULL_HOLDS_S, *ADJUSTED_HOLDS_S)
    entry = [(ticks >= start) & (ticks < start + 1) for start, _ in hold_windows]
    settled = [(ticks >= stop - 1) & (ticks < stop) for _, stop in hold_windows]
    targets = np.array([np.median(truth[w]) for w in settled])
    fast = (ticks >= ends[6]) & (ticks < ends[-1])
    results = {}
    for name, estimate in zip(FORECAST_NAMES, bank[:, :-1].T, strict=True):
        held = np.array([np.median(estimate[w]) for w in settled])
        results[name] = {
            "worst_first_second_mae": max(
                float(np.mean(abs(estimate[w] - truth[w]))) for w in entry
            ),
            "worst_fourth_second_error": max(
                float(np.max(abs(estimate[w] - truth[w]))) for w in settled
            ),
            "small_adjustment_gain": (
                (held[2:] - held[:2]) / (targets[2:] - targets[:2])
            ).tolist(),
            "fast_r": waveform(truth[fast], estimate[fast])["signed_r"],
            "fast_plv": cycle_score(ticks[fast], truth[fast], estimate[fast], 0.10)[
                "phase_locking"
            ],
        }
    return results


def hindsight_bounds(paced, rests):
    correlations, joint_possible = [], []
    for reference, base, extreme in paced:
        midpoint = base + (extreme - base) / 2
        radius = abs(base - extreme) / 2
        correlations.append(band_fit(midpoint, reference, radius)[0])
    for block in rests:
        for wave, reference in zip(
            block["quiet_samples"], block["quiet_reference"], strict=True
        ):
            lo = np.minimum(wave[:, 1], wave[:, -1])
            hi = np.maximum(wave[:, 1], wave[:, -1])
            closest = np.clip(reference, lo, hi)
            quietest, _ = minimum_width_trace(lo, hi)
            joint_possible.append(
                np.mean(abs(closest - reference)) <= PRIMARY
                and quantile_width(quietest) <= PRIMARY
            )
    return {
        "paced_mean_max_r": float(np.mean(correlations)),
        "paced_can_reach_0_90": sum(r >= 0.9 for r in correlations),
        "quiet_neither_limit_rules_out": int(sum(joint_possible)),
        "quiet_windows": len(joint_possible),
    }


def report(data, replay):
    diagnostics, paced = [], []

    def build(streams, timeline, parent, tracker, settings):
        return build_levels(streams, timeline, parent, tracker, settings, diagnostics)

    def observe(trial, _ticks, reference, wave):
        if trial.repeat >= 5:
            paced.append((reference, wave[:, 1], wave[:, -1]))

    pilots = read_pilots(data, replay, build, chronological=True, observe_trial=observe)
    development, _ = summarize(pilots, development=True, names=NAMES)
    reserved, rests = summarize(pilots, development=False, names=NAMES)
    options = {
        BASE: development[VIBRATION],
        **{name: development[name] for name in BLEND_NAMES},
    }
    selected, eligible = choose(options, names=tuple(options))
    width = np.concatenate([r["motion"] for r in rests])
    error = np.concatenate([r["errors"] for r in rests])
    reserved.pop(NAMES[-1])
    for index, name in enumerate(NAMES[:-1]):
        reserved[name]["quiet_height_and_motion_pass"] = int(
            ((width[:, index] <= PRIMARY) & (error[:, index] <= PRIMARY)).sum()
        )
        reserved[name]["pace"] = pace_in_pilot_rests(rests, index)
    return {
        "development_trials": sum(
            repeat < 5 for paced, _ in pilots for repeat, _ in paced
        ),
        "reserved_trials": sum(
            repeat >= 5 for paced, _ in pilots for repeat, _ in paced
        ),
        "selected_blend": VIBRATION if selected == BASE else selected,
        "eligible_blends": [VIBRATION if name == BASE else name for name in eligible],
        "reserved": reserved,
        "forecast_weight_hindsight_bounds": hindsight_bounds(paced, rests),
        "final_rest_polar_prediction": diagnostics,
        "simulation_clean": simulation(False),
        "simulation_noise": simulation(True),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
