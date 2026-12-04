# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Fit motion-dependent timing weights with simulated stops and fixed Polar tilt gain."""

import argparse
import json
from copy import deepcopy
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
from benchmark_marked_rest_offset import interval
from benchmark_polar_correlation import load_trials
from benchmark_polar_only import packet_grid
from benchmark_stop_training import stop_features
from benchmark_turn_stops import hold_metrics, summarize as summarize_stops, turns_for
from polar_repeat_setup import DELAYS, HZ, MAX_AGE, unit
from polar_stage_centers import components, packet_static_level
from reconstruct_pilot_feedback import ROOT
from scipy.optimize import lsq_linear
from threadpoolctl import threadpool_limits

MODES = ("fixed axis weights", "motion-dependent weights")
PENALTIES = (0, 0.3, 1, 3, 10)
SETTINGS = tuple(product(MODES, PENALTIES))
DIRECT = "direct tilt, same rest and gain"
MOTION_SCALES = (0, 0.02, 0.08)
MOTION_SPECS = {
    **{
        f"movement-updated timing, scale {scale:g}": (scale, np.inf)
        for scale in MOTION_SCALES
    },
    **{
        f"movement-updated timing, limit {limit:g}": (0, limit)
        for limit in (0.05, 0.10, 0.20)
    },
}
MOTION_NAMES = tuple(MOTION_SPECS)
NAMES = (
    BASE,
    DIRECT,
    *(f"{mode}, stop weight {weight:g}" for mode, weight in SETTINGS),
    *MOTION_NAMES,
)


def axis_history(history, direction, taps):
    """Split the original timing term parallel and perpendicular to the static readout."""
    parallel = direction / np.linalg.norm(direction)
    basis = np.column_stack((parallel, (-parallel[1], parallel[0])))
    deltas = history.reshape((*history.shape[:-1], len(DELAYS), 2)) @ basis
    terms = (deltas * (taps.reshape(len(DELAYS), 2) @ basis)).sum(axis=-2)
    # The first lag is 0.4 s. History is previous minus current.
    return terms, -deltas[..., 0, :]


def by_motion(terms, travel, scale):
    """Soft weights for near-stationary or sideways, rising, and falling motion."""
    along, across = np.moveaxis(travel, -1, 0)
    total = scale + abs(along) + abs(across)
    rise = np.maximum(0, along) / total
    fall = np.maximum(0, -along) / total
    share = np.stack((1 - rise - fall, rise, fall), axis=-1)
    return (share[..., :, None] * terms[..., None, :]).reshape((*terms.shape[:-1], 6))


def fit_weights(static, design, cue, weight):
    """Fit setup heights and penalize movement from the first tick of each simulated stop."""
    count = design.shape[-1]
    entry = design[:, 0]
    timing = entry - entry.mean(axis=0)
    residual = cue - static[:, 0]
    residual -= residual.mean()
    drift = (design[:, 1:] - entry[:, None]).reshape(-1, count)
    height_change = (static[:, 1:] - static[:, :1]).ravel()
    cue_norm = np.sqrt(len(entry))
    stop_norm = np.sqrt(weight / len(drift))
    # Weak shrinkage toward the original correction. The coefficient bounds
    # constrain its strength on each axis, while static height can keep increasing.
    ridge = np.sqrt(0.03 * np.mean((timing.sum(axis=1)) ** 2))
    target = np.r_[
        residual / cue_norm, -height_change * stop_norm, np.full(count, ridge)
    ]
    inputs = np.vstack((timing / cue_norm, drift * stop_norm, ridge * np.eye(count)))
    fit = lsq_linear(inputs, target, bounds=(0.0, 1.5), method="bvls")
    if not fit.success:
        raise ValueError(f"Unable to fit timing weights: {fit.message}")
    return fit.x


def movement_updates(static, full, scale, radius=np.inf):
    """Keep the timing correction constant when the latest packet's height stays fixed."""
    out = np.full_like(full, np.nan, dtype=float)
    state = None
    for i, (height, readout) in enumerate(zip(static, full, strict=True)):
        if not (np.isfinite(height) and np.isfinite(readout)):
            state = None
            continue
        timing = readout - height
        if state is not None:
            previous, stored = state
            change = abs(height - previous)
            weight = change / (change + scale) if change > 0 else 0
            timing = stored + weight * (timing - stored)
        timing = np.clip(timing, -radius, radius)
        out[i] = height + timing
        state = height, timing
    return out


def measure_stops(static, designs, fitted, steady, entry):
    """Each column starts at its own emitted height, so offsets cancel."""
    waves = [static + designs[MODES[0]].sum(axis=-1), static]
    waves.extend(
        static + designs[mode] @ fitted[mode, weight] for mode, weight in SETTINGS
    )
    waves.extend(
        np.broadcast_to(level[:, None], static.shape)
        for level in entry[:, -len(MOTION_NAMES) :].T
    )
    wave = np.stack(waves, axis=-1)
    np.testing.assert_allclose(wave[:, 0], entry, atol=1e-10, rtol=0)
    rows = []
    for stop, final in zip(wave, steady, strict=True):
        scores = hold_metrics(stop, final)
        rows.append(
            {
                name: {
                    key: float(v[col]) if np.isfinite(v[col]) else None
                    for key, v in scores.items()
                }
                for col, name in enumerate(NAMES)
            }
        )
    return rows


def approach_simulation(tracker, settings, setup_vectors):
    """Drive the fitted tracker over two different paths to the same middle angle."""
    center = unit(setup_vectors.mean(axis=0))
    radius = np.median(np.linalg.norm(setup_vectors, axis=1))
    axis = tracker.tangent @ tracker.direction
    axis = unit(axis - center * (axis @ center))
    sample = np.arange(128) * 0.36
    angle = np.interp(
        sample,
        (0, 4, 8, 16, 20, 24, 28, 36, 45),
        (-0.025, -0.025, 0, 0, 0.025, 0.025, 0, 0, 0),
    )
    xyz = radius * (np.cos(angle[:, None]) * center + np.sin(angle[:, None]) * axis)
    clock = np.arange(441) / HZ
    grid, fresh, _ = packet_grid(sample, xyz, clock, max_age=MAX_AGE)
    if not fresh.all():
        raise ValueError("Synthetic approaches must have complete packet coverage")
    track = deepcopy(tracker)
    track.step(None)
    fixed, gain = settings["first_rest"], settings["gain"]
    static = fixed + gain * (packet_static_level(track, grid) - fixed)
    full = fixed + gain * (np.array([track.step(row)[1] for row in grid]) - fixed)
    waves = (
        full,
        *(movement_updates(static, full, *spec) for spec in MOTION_SPECS.values()),
    )
    from_low = (clock >= 12) & (clock <= 15)
    from_high = (clock >= 32) & (clock <= 35)
    return {
        name: {
            "middle_from_below": float(np.median(wave[from_low])),
            "middle_from_above": float(np.median(wave[from_high])),
            "middle_difference_spans": float(
                abs(np.median(wave[from_low]) - np.median(wave[from_high]))
            ),
            "last_three_seconds_movement_spans": [
                float(np.ptp(wave[ix])) for ix in (from_low, from_high)
            ],
        }
        for name, wave in zip((BASE, *MOTION_NAMES), waves, strict=True)
    }


def strengths(timeline, parent, tracker, settings, trials):
    packet, xyz, clock = timeline.packet, timeline.xyz, timeline.clock
    gain = settings["gain"]
    point, history = components(tracker, packet, xyz, clock)
    terms, travel = axis_history(history, tracker.direction, tracker.pause_taps)
    original_static = (
        0.5
        + tracker.normal_shift
        + tracker.pause_gain * (point @ tracker.direction - tracker.pause_center)
    )
    scaled_terms = tracker.pause_gain * terms * gain
    scaled_static = original_static * gain
    ready = np.isfinite(parent)
    np.testing.assert_allclose(
        scaled_static[ready] + scaled_terms[ready].sum(axis=1),
        gain * parent[ready],
        atol=1e-10,
        rtol=0,
    )

    start = timeline.windows[settings["gain_setup_trial"] - 1][-2]
    setup = interval(clock, start, start + 20)
    entries = np.arange(setup.start + max(DELAYS), setup.stop)
    if len(entries) != 18 * HZ:
        raise ValueError("Expected two complete normal setup breaths")
    static, held_history, _ = stop_features(tracker, packet, xyz, clock, entries)
    held_terms, held_travel = axis_history(
        held_history, tracker.direction, tracker.pause_taps
    )
    scale = max(1e-8, float(np.median(abs(held_travel[:, 0, 0]))))
    target = gain * (0.5 + 0.25 * np.sin(2 * np.pi * 0.1 * (clock[entries] - start)))
    setup_terms = gain * tracker.pause_gain * held_terms
    setup_static = gain * (
        0.5
        + tracker.normal_shift
        + tracker.pause_gain * (static - tracker.pause_center)
    )
    np.testing.assert_allclose(
        setup_static[:, 0], scaled_static[entries], atol=1e-10, rtol=0
    )
    setup_design = {
        MODES[0]: setup_terms,
        MODES[1]: by_motion(setup_terms, held_travel, scale),
    }
    fitted = {
        (mode, weight): fit_weights(setup_static, setup_design[mode], target, weight)
        for mode, weight in SETTINGS
    }
    designs = {MODES[0]: scaled_terms, MODES[1]: by_motion(scaled_terms, travel, scale)}
    waves = [gain * parent, np.where(ready, scaled_static, np.nan)]
    for mode, weight in SETTINGS:
        adjustment = scaled_static + designs[mode] @ fitted[mode, weight]
        waves.append(np.where(ready & (clock >= start + 20), adjustment, gain * parent))

    latest, fresh, _ = packet_grid(packet, xyz, clock, max_age=MAX_AGE)
    current = np.where(
        fresh & ready, gain * packet_static_level(tracker, latest), np.nan
    )
    movement = np.column_stack(
        [
            movement_updates(current, gain * parent, *spec)
            for spec in MOTION_SPECS.values()
        ]
    )
    waves.extend(movement.T)
    bank = np.column_stack(waves)
    # Vernier identifies where to start each simulation. No scored turn enters the fit.
    indices = timeline.trial_indices(trials)
    turns = [indices[t.number][tick] for t in trials for _, _, tick in turns_for(t)]
    held_static, held_history, limit = stop_features(tracker, packet, xyz, clock, turns)
    held_terms, held_travel = axis_history(
        held_history, tracker.direction, tracker.pause_taps
    )
    held_terms *= gain * tracker.pause_gain
    held_static *= gain * tracker.pause_gain
    held_offset = gain * (
        0.5 + tracker.normal_shift - tracker.pause_gain * tracker.pause_center
    )
    simulated = measure_stops(
        held_static + held_offset,
        {
            MODES[0]: held_terms,
            MODES[1]: by_motion(held_terms, held_travel, scale),
        },
        fitted,
        held_offset + limit * gain * tracker.pause_gain,
        bank[turns],
    )
    return (
        bank,
        {
            "normal_setup_trial": settings["gain_setup_trial"],
            "setup_stops": len(entries),
            "scale": scale,
            "weights": {
                f"{m}, stop weight {w:g}": v.tolist() for (m, w), v in fitted.items()
            },
            "same_angle_simulation": approach_simulation(
                tracker, settings, xyz[(packet >= start) & (packet < start + 20)]
            ),
        },
        simulated,
    )


def report(data, replay):
    trials = [t for t in load_trials(replay) if t.repeat in (5, 6)]
    fitted, simulated = [], []

    def build(_streams, timeline, parent, tracker, settings):
        selected = [t for t in trials if t.pilot == len(fitted) + 1]
        waves, calibration, stops = strengths(
            timeline, parent, tracker, settings, selected
        )
        fitted.append(calibration)
        simulated.extend(stops)
        return waves

    pilots = read_pilots(data, replay, build, chronological=True)
    development, _ = summarize(pilots, development=True, names=NAMES)
    candidate, eligible = choose(development, names=NAMES)
    reserved, rests = summarize(pilots, development=False, names=NAMES)
    for col, name in enumerate(NAMES):
        reserved[name]["uncued_pace"] = uncued_pace(rests, col)
    return {
        "context": ["near-stationary or sideways", "rising", "falling"],
        "selection": candidate,
        "eligible": eligible,
        "development": development,
        "reserved": reserved,
        "simulated_stops": summarize_stops(simulated, methods=NAMES),
        "setup": fitted,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
