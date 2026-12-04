# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Transfer a Vernier-trained, finite-history correction to another Polar-only wearer."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_polar_correlation import balanced, load_trials
from benchmark_polar_only import HZ, packet_grid, spans
from benchmark_volitional_feedback import OUTCOMES, ROOT, pilot_inputs, vernier_scores
from benchmark_volitional_posture import lag_deltas, posture_weight, tilt_coordinates
from polar_signal_processing import ema, trailing_mean
from reconstruct_pilot_feedback import PACKET_SAMPLES
from scipy.signal import detrend
from threadpoolctl import threadpool_limits

DELAYS = ((2, 4, 8), (2, 4, 8, 12, 16, 20))
GAINS = (0.65, 1.0, 1.4, 2.0)
VIBRATION_BANDS = ((3, 8), (8, 17), (17, 31))


def packet_vibration(raw, rate):
    """Measure fast motion independently inside each packet, in acquisition order."""
    xyz = raw.reshape(-1, PACKET_SAMPLES, 3)
    window = np.hanning(PACKET_SAMPLES)
    spectrum = np.fft.rfft(detrend(xyz, axis=1) * window[None, :, None], axis=1)
    power = np.abs(spectrum) ** 2 / (PACKET_SAMPLES * (window @ window))
    frequency = np.fft.rfftfreq(PACKET_SAMPLES, 1 / rate)
    return np.column_stack(
        [
            np.log1p(power[:, (frequency >= low) & (frequency < high)].sum(axis=1))
            for low, high in VIBRATION_BANDS
        ]
    )


def vibration_grid(packet, descriptors, time):
    grid, fresh, _ = packet_grid(packet, descriptors, time)
    for segment in spans(fresh):
        grid[segment] = trailing_mean(grid[segment], HZ)
    return grid


def portable_features(inputs, scored, *, fixed_center=False, vibration=None, fixed_posture=False, scale_motion=False):
    """Keep calibration, baseline and lateral subtraction independent of belt data."""
    packet, xyz, setup, windows, time = inputs
    grid, fresh, _ = packet_grid(packet, xyz, time)
    elapsed = time - windows[0][-2]
    cued = (elapsed >= 0) & (elapsed < 20) & fresh
    phase = np.sin(2 * np.pi * 0.1 * elapsed[cued])
    per_trial = {t.number: indices for t, indices in scored}
    out = {}
    for seconds in (0.12, 0.38):
        points, calibrated = tilt_coordinates(grid, fresh, setup[30], cued, phase, seconds)
        lo, hi = np.quantile(calibrated[:, 0], (0.05, 0.95))
        span = max(0.002, 1.4 * (hi - lo))
        center = np.median(calibrated, axis=0)
        setup_positions = np.median(calibrated.reshape(-1, 5 * HZ, 2), axis=1)
        radial = np.full(len(time), np.nan)
        for segment in spans(fresh):
            radial[segment] = ema(np.linalg.norm(grid[segment], axis=1), seconds)
        for delays, use_radial, shrink in product(DELAYS, (False, True), (None, 0.20)):
            features = points / span
            if use_radial:
                features = np.column_stack((features, radial))
            if vibration is not None:
                features = np.column_stack((features, vibration))
            design = np.full((len(time), features.shape[1] * len(delays)), np.nan)
            for segment in spans(fresh):
                design[segment] = lag_deltas(features[segment], delays)
            if scale_motion:
                # Normalize changes once from the Polar-only setup. The level uses its own fixed scale.
                setup_motion = np.quantile(np.abs(design[cued]), 0.90, axis=0)
                design /= np.maximum(1e-4, setup_motion)
            resting = []
            by_trial = {}
            for number, _, _, begin, _ in windows:
                recent = (time < begin) & (time >= begin - 5) & fresh
                if recent.sum() >= HZ:
                    resting.append(np.median(points[recent], axis=0))
                if number not in per_trial:
                    continue
                postures = setup_positions if fixed_posture else np.asarray(resting)
                weight = posture_weight(postures, shrink)
                base = resting[-1] if not fixed_center and recent.sum() >= HZ else center
                indices = per_trial[number]
                by_trial[number] = ((points[indices] - base) @ weight / span, design[indices])
            out[seconds, delays, use_radial, shrink] = by_trial
    return out


def fit_transfer(base, history, vernier, gain, penalty, fit_offset):
    """Constrain stationary gain to be positive and let only differences alter timing."""
    scale = np.maximum(1e-6, history.std(axis=0))
    x = history / scale
    residual = vernier - 0.5 - gain * base
    intercept = 0.0
    if fit_offset:
        x_center = x.mean(axis=0)
        x = x - x_center
        intercept = residual.mean()
        residual = residual - intercept
    gram = x.T @ x
    w = np.linalg.solve(gram + max(1e-8, penalty * np.trace(gram)) * np.eye(len(gram)), x.T @ residual)
    if fit_offset:
        intercept -= x_center @ w
    return gain, intercept, w / scale


def prediction(base, history, fitted):
    gain, intercept, weight = fitted
    return 0.5 + intercept + gain * base + history @ weight


def train(trials, features, recipe):
    feature_key, gain, penalty, fit_offset = recipe
    design = features[feature_key]
    base = np.concatenate([design[t.number][0] for t in trials])
    history = np.concatenate([design[t.number][1] for t in trials])
    vernier = np.concatenate([t.references[t.score_span, 1] for t in trials])
    return fit_transfer(base, history, vernier, gain, penalty, fit_offset)


def score_recipes(trials, features, recipes, fits):
    rows = []
    for t in trials:
        values = np.column_stack(
            [
                prediction(*features[recipe[0]][t.number], fitted)
                for recipe, fitted in zip(recipes, fits, strict=True)
            ]
        )
        rows.append(vernier_scores(t.references[t.score_span, 1], values))
    return balanced(np.asarray(rows), trials, range(len(trials)))


def held_level_check(fitted, feature_key, *, with_vibration=False, disturbance_grid=None):
    """Feed the donor model wearer-initiated high and low plateaus at new amplitudes."""
    _, delays, radial, _ = feature_key
    time = np.arange(600) / HZ
    level = np.interp(
        time,
        [0, 4, 8, 12, 16, 19, 21, 24, 27, 34, 38, 47, 51, 60],
        [0, 0.45, 0.45, -0.4, -0.4, 0.15, 0.15, -0.15, -0.15, 0.85, 0.85, 0.85, -0.85, -0.85],
    )
    channels = [level, np.zeros(len(level))]
    if radial:
        channels.append(np.ones(len(level)))
    position = np.column_stack(channels)
    settled = position
    if with_vibration:
        settled = np.column_stack((position, np.zeros((len(time), 3 * len(VIBRATION_BANDS)))))
    output = prediction(level, lag_deltas(settled, delays), fitted)
    hold = ((time >= 36) & (time < 46)) | (time >= 54)
    high = output[(time >= 40) & (time < 46)]
    low = output[time >= 54]
    result = {
        "r": float(np.corrcoef(level, output)[0, 1]),
        "high": float(np.median(high)),
        "low": float(np.median(low)),
        "largest_difference_after_settling": float(np.max(np.abs(np.diff(output)[hold[1:] & hold[:-1]]))),
    }
    if with_vibration:
        # Fixed chest angle during the vibration burst. Packet ends date availability.
        rate = 100
        packet = np.arange(0, time[-1] + PACKET_SAMPLES / rate, PACKET_SAMPLES / rate)
        stamp = packet[:, None] + np.arange(1 - PACKET_SAMPLES, 1) / rate
        amplitude = np.where((stamp >= 40) & (stamp < 42), 16, 5)
        carrier = amplitude * np.sin(2 * np.pi * 13 * stamp) * (1 + np.cos(2 * np.pi * 1.13 * stamp))
        raw = carrier.ravel()[:, None] * np.array([1.0, 0.6, 0.4])
        if disturbance_grid is None:
            motion = vibration_grid(packet, packet_vibration(raw, rate), time)
        else:
            motion = disturbance_grid(stamp.ravel(), raw, rate, time)
        disturbed = prediction(level, lag_deltas(np.column_stack((position, motion)), delays), fitted)
        burst_hold = (time >= 40) & (time < 46)
        result["largest_high_hold_displacement_from_simulated_vibration"] = float(
            np.max(np.abs(disturbed[burst_hold] - output[burst_hold]))
        )
    return result


def select_leaders(dev):
    """Give shape, phase and control equal weight on development data."""
    criteria = np.column_stack(
        (
            -dev[:, 0],
            -dev[:, 1],
            (dev[:, 6] + dev[:, 7]) / 2,
            (abs(dev[:, 8] - 1) + abs(dev[:, 9] - 1)) / 2,
        )
    )
    ranks = (criteria[None, :, :] < criteria[:, None, :]).mean(axis=1)
    balanced_rank = (ranks[:, 0] + ranks[:, 1] + (ranks[:, 2] + ranks[:, 3]) / 2) / 3
    return {
        "Vernier correlation": np.argmax(dev[:, 0]),
        "joint shape phase and control": np.argmin(balanced_rank),
    }


def evaluate_receivers(people, *, without_vibration=None, disturbance_grid=None, include_hold_check=True):
    results = {}
    for receiver in (1, 2):
        donor_trials, donor_features = people[3 - receiver]
        receiver_trials, receiver_features = people[receiver]
        training = [t for t in donor_trials if t.repeat <= 3]
        tuning = [t for t in donor_trials if t.repeat == 4]
        assess = [t for t in receiver_trials if t.repeat >= 5]
        recipes = list(product(donor_features, GAINS, (0.03, 0.15, 0.65), (False, True)))
        fits = [train(training, donor_features, recipe) for recipe in recipes]
        dev = score_recipes(tuning, donor_features, recipes, fits)
        leaders = select_leaders(dev)
        details = {}
        for label, i in leaders.items():
            recipe = recipes[i]
            fit = train(training + tuning, donor_features, recipe)
            measures = score_recipes(assess, receiver_features, [recipe], [fit])[0]
            details[label] = {
                "recipe": recipe,
                "reserved": dict(zip(OUTCOMES, measures.tolist(), strict=True)),
            }
            if include_hold_check:
                details[label]["known_input_check"] = held_level_check(
                    fit, recipe[0], with_vibration=without_vibration is not None, disturbance_grid=disturbance_grid
                )
            if without_vibration is not None:
                # Refit the exact winning recipe with no vibration columns.
                _, donor_tilt = without_vibration[3 - receiver]
                _, receiver_tilt = without_vibration[receiver]
                tilt_fit = train(training + tuning, donor_tilt, recipe)
                matched = score_recipes(assess, receiver_tilt, [recipe], [tilt_fit])[0]
                details[label]["same_recipe_without_vibration"] = dict(zip(OUTCOMES, matched.tolist(), strict=True))
        results[receiver] = {
            "donor_fit_trials": len(training),
            "donor_selection_trials": len(tuning),
            "receiver_reserved_trials": len(assess),
            "settings": len(recipes),
            "leaders": details,
        }
    return results


def report(data, replay, *, with_vibration=False):
    trials = load_trials(replay)
    tilt_only, with_fast_motion = {}, {}
    for raw, scored in pilot_inputs(data, trials, with_raw=with_vibration):
        receiver = scored[0][0].pilot
        observed_trials = [t for t, _ in scored]
        inputs = raw[:5]
        tilt_only[receiver] = (observed_trials, portable_features(inputs, scored, fixed_center=with_vibration))
        if with_vibration:
            packet, _, _, _, time = inputs
            fast_motion = vibration_grid(packet, packet_vibration(*raw[6][1:]), time)
            with_fast_motion[receiver] = (
                observed_trials, portable_features(inputs, scored, fixed_center=True, vibration=fast_motion)
            )
    if with_vibration:
        return {
            "fixed_center_tilt_only": evaluate_receivers(tilt_only),
            "fixed_center_with_packet_vibration": evaluate_receivers(with_fast_motion, without_vibration=tilt_only),
        }
    return evaluate_receivers(tilt_only)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    cli.add_argument("--packet-vibration", action="store_true", help="compare tilt-only and tilt-plus-vibration transfer")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay, with_vibration=args.packet_vibration), indent=2, allow_nan=False))
