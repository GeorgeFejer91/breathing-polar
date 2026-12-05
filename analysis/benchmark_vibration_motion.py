# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Check if completed-packet tilt motion can guard vibration-corrected feedback."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import (
    BASE,
    DIRECT,
    choose,
    read_pilots,
    summarize,
    uncued_pace,
)
from benchmark_marked_rest_offset import interval
from benchmark_packet_coupling import (
    WINDOWS,
    levels,
    packet_descriptors,
)
from benchmark_polar_only import packet_grid
from benchmark_quiet_levels import PRIMARY
from polar_repeat_setup import HZ, MAX_AGE
from polar_signal_processing import ridge_coefficients
from polar_stage_centers import packet_static_level
from polar_vibration import LEAD_TICKS, REPLAY_RECIPE
from reconstruct_pilot_feedback import PACKET_SAMPLES, ROOT
from threadpoolctl import threadpool_limits
from verify_rest_gain_live import box_hold

CORRECTED = "vibration-corrected tilt"
RECIPES = tuple(
    product(
        ("native", "native + packet step"),
        (0.01, 0.03, 0.06),
        ("vibration", "all timing"),
    )
)
REFITS = tuple(product(("native", "native + packet step"), (0.01, 0.03, 0.06)))
NAMES = (
    BASE,
    DIRECT,
    CORRECTED,
    *(
        f"{motion}, half weight at {half:g}, {target}"
        for motion, half, target in RECIPES
    ),
    *(f"{motion}, half weight at {half:g}, refit vibration" for motion, half in REFITS),
)


def signed_travel(thirds):
    """Twice the smaller signed step when all three medians move one way."""
    first, second = np.diff(thirds, axis=1).T
    same = np.sign(first) == np.sign(second)
    return np.where(same, 2 * np.sign(first) * np.minimum(abs(first), abs(second)), 0)


def movement(travel, step):
    native = abs(travel)
    agreement = np.where(travel * step > 0, np.minimum(native, abs(step)), 0)
    return {"native": native, "native + packet step": agreement}


def blend(direct, parent, corrected, motion):
    """Use observed motion to adjust timing while retaining the direct level scale."""
    out = [parent, direct, corrected]
    for evidence, half, target in RECIPES:
        distance = motion[evidence]
        weight = distance / (distance + half)
        origin = parent if target == "vibration" else direct
        out.append(origin + weight * (corrected - origin))
    return np.column_stack(out)


def refit(design, parent, motion, setup, gain, penalty):
    """Fit each timing correction with its movement weight already in the model."""
    fit = slice(setup.start, setup.stop - LEAD_TICKS)
    observed_ahead = slice(fit.start + LEAD_TICKS, setup.stop)
    future_travel = parent[observed_ahead] - parent[fit]
    centered = design - np.mean(design[fit], axis=0)
    uncorrected = gain * parent
    output = []
    for evidence, half in REFITS:
        distance = motion[evidence]
        weight = distance / (distance + half)
        gated = centered * weight[:, None]
        coefficient = ridge_coefficients(gated[fit], future_travel, penalty)
        adjusted = uncorrected.copy()
        adjusted[setup.stop :] += gain * (gated[setup.stop :] @ coefficient)
        output.append(adjusted)
    return np.column_stack(output)


def motion_inputs(packet, xyz, samples, tracker, gain):
    """Use within-packet medians and the existing 120 ms packet tilt."""
    direct = gain * packet_static_level(tracker, xyz)
    thirds = np.median(samples.reshape(len(packet), 3, PACKET_SAMPLES // 3, 3), axis=2)
    travel = signed_travel(gain * packet_static_level(tracker, thirds))
    step = np.diff(direct, prepend=direct[0])
    step[np.r_[True, np.diff(packet) > MAX_AGE]] = 0
    return np.column_stack((direct, travel, step))


def build(streams, timeline, parent, tracker, settings):
    baseline, corrected = levels(
        timeline, streams, parent, settings, tilt_training=True, recipe=REPLAY_RECIPE
    ).T
    raw = streams["Accelerometer"][1].reshape(-1, PACKET_SAMPLES, 3) / 1000
    packet = timeline.packet
    inputs = motion_inputs(packet, timeline.xyz, raw, tracker, settings["gain"])
    aligned, fresh, _ = packet_grid(packet, inputs, timeline.clock, max_age=MAX_AGE)
    direct, travel, step = aligned.T
    motion = movement(travel, step)
    descriptors, _ = packet_descriptors(timeline, streams)
    _, count, penalty = REPLAY_RECIPE  # Both power and cross terms at this window.
    column = 6 * WINDOWS.index(count)
    start = timeline.windows[settings["gain_setup_trial"] - 1][-2]
    setup = interval(timeline.clock, start, start + 20)
    fitted = refit(
        descriptors[:, column : column + 6],
        parent,
        motion,
        setup,
        settings["gain"],
        penalty,
    )
    result = np.column_stack((blend(direct, baseline, corrected, motion), fitted))
    result[~fresh | ~np.isfinite(baseline)] = np.nan
    return result


def simulation():
    # Box holds beyond setup plus a chosen small level shift. The timing terms
    # contain an imposed varying error even when the measured level is stable.
    clock = np.arange(351) / HZ
    changes = [0, 4, 8, 12, 16, 20, 21, 25, 27, 31, 35]
    levels = [-1.4, -1.4, 2.2, 2.2, -1.4, -1.4, -1.28, -1.28, 0.6, 0.6, 0.6]
    position = np.interp(clock, changes, levels)
    thirds = np.interp(clock[:, None] + [-0.24, -0.12, 0], changes, levels)
    travel = signed_travel(thirds)
    step = position - np.interp(clock - 0.36, changes, levels)
    parent = position + 0.08 * np.sin(2 * np.pi * 0.8 * clock)
    corrected = parent + 0.12 * np.cos(2 * np.pi * 1.1 * clock)
    waves = blend(position, parent, corrected, movement(travel, step))
    return {
        name: {
            hold: box_hold(waves[:, col], target, round(start * HZ))
            for hold, start, target in (
                ("high", 8, 2.2),
                ("low", 16, -1.4),
                ("small rise", 21, -1.28),
                ("middle", 27, 0.6),
            )
        }
        for col, name in enumerate(NAMES[: waves.shape[1]])
    }


def report(data, replay):
    pilots = read_pilots(data, replay, build, chronological=True)
    development, _ = summarize(pilots, development=True, names=NAMES)
    selected, eligible = choose(development, names=NAMES)
    reserved, rests = summarize(pilots, development=False, names=NAMES)
    steadiness = np.concatenate([r["motion"] for r in rests]) <= PRIMARY
    close = np.concatenate([r["errors"] for r in rests]) <= PRIMARY
    for col, name in enumerate(NAMES):
        reserved[name]["uncued_pace"] = uncued_pace(rests, col)
        reserved[name]["quiet_and_close"] = int(np.sum((steadiness & close)[:, col]))
    return {
        "selection": selected,
        "eligible": eligible,
        "selection_trials": sum(
            repeat < 5 for paced, _ in pilots for repeat, _ in paced
        ),
        "reserved_trials": sum(
            repeat >= 5 for paced, _ in pilots for repeat, _ in paced
        ),
        "development": development,
        "reserved": reserved,
        "simulated_box": simulation(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
