# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare frequency-specific H10 vibration corrections on the original timeline."""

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
from benchmark_marked_rest_offset import interval
from benchmark_packet_coupling import trailing_matrices
from benchmark_paired_deviations import evaluate
from benchmark_polar_only import packet_grid
from benchmark_volitional_feedback import OUTCOMES
from polar_repeat_setup import HZ, MAX_AGE
from polar_vibration import (
    AXIS_PAIRS,
    NOISE_G,
    VIBRATION_HZ,
    VIBRATION_PACKET_SAMPLES,
    fit_tilt_lead,
    packet_spectrum,
)
from reconstruct_pilot_feedback import ROOT
from threadpoolctl import threadpool_limits

BANDS = ((5, 13), (13, 21), (21, 30), (30, 45))
BAND_GROUPS = {
    "5–13 Hz": (0,),
    "13–21 Hz": (1,),
    "21–30 Hz": (2,),
    "30–45 Hz": (3,),
    "5–30 Hz": (4,),
    "split 5–30 Hz": (0, 1, 2),
    "split 5–45 Hz": (0, 1, 2, 3),
}
MODES = ("real", "quadrature", "real + quadrature", "relative power + both")
RECIPES = tuple(product(BAND_GROUPS, MODES, (3, 5), (0.1, 1.0)))
PUBLISHED = ("5–30 Hz", "real", 5, 0.1)


def label(recipe):
    band, group, count, penalty = recipe
    return f"{band}, {group}, {count} packets, ridge {penalty:g}"


NAMES = (BASE, *(label(recipe) for recipe in RECIPES))


def matrices(raw, rate):
    """Keep the complex cross products at selected FFT bins."""
    frequencies, spectrum, power_scale = packet_spectrum(raw, rate)
    result = []
    for lower, upper in (*BANDS, (5, 30)):
        selected = spectrum[:, (frequencies >= lower) & (frequencies < upper)]
        result.append(power_scale * (selected.conj().transpose(0, 2, 1) @ selected))
    return result


def features(band, broadband, mode):
    powers = np.maximum(band.diagonal(axis1=1, axis2=2).real, 0)
    log_power = np.log(powers + NOISE_G**2)
    left, right = AXIS_PAIRS
    coupling = band[:, left, right] * np.exp(
        -0.5 * (log_power[:, left] + log_power[:, right])
    )
    if mode == "relative power + both":
        total = np.maximum(broadband.diagonal(axis1=1, axis2=2).real, 0)
        log_power -= np.log(total + NOISE_G**2)
    parts = [log_power]
    if mode != "quadrature":
        parts.append(coupling.real)
    if mode != "real":
        parts.append(coupling.imag)
    return np.column_stack(parts)


def packet_designs(packet, raw, rate):
    bands = matrices(raw, rate)
    designs = {}
    for count in (3, 5):
        pooled = [trailing_matrices(packet, m, count) for m in bands]
        # Relative power uses total 5–45 Hz vibration, including the upper band.
        total = pooled[-1] + pooled[3]
        bank = {
            (i, mode): features(m, total, mode)
            for i, m in enumerate(pooled)
            for mode in MODES
        }
        for group, members in BAND_GROUPS.items():
            for mode in MODES:
                designs[group, mode, count] = np.column_stack(
                    [bank[i, mode] for i in members]
                )
    return designs


def levels(timeline, streams, parent, settings):
    stamps, raw, rate = streams["Accelerometer"]
    packet, clock = timeline.packet, timeline.clock
    size = VIBRATION_PACKET_SAMPLES
    if rate != VIBRATION_HZ or raw.shape != (len(packet) * size, 3):
        raise ValueError("Expected complete native H10 packets")
    np.testing.assert_array_equal(stamps[size - 1 :: size], packet)
    native = raw.reshape(-1, size, 3) / 1000
    designs = packet_designs(packet, native, rate)
    start = timeline.windows[settings["gain_setup_trial"] - 1][-2]
    setup = interval(clock, start, start + 20)
    gain = settings["gain"]
    estimates = [gain * parent]
    fitted = {}
    for group, mode, count, penalty in RECIPES:
        aligned, fresh, _ = packet_grid(
            packet, designs[group, mode, count], clock, max_age=MAX_AGE
        )
        if not fresh[setup].all():
            raise ValueError("Expected complete normal-breath setup")
        center, coef = fit_tilt_lead(aligned[setup], parent[setup], penalty)
        fitted[group, mode, count, penalty] = (center, coef)
        correction = np.where(
            fresh & (clock >= start + 20), (aligned - center) @ coef, 0.0
        )
        estimates.append(gain * (parent + correction))
    template = native[packet.searchsorted(start + 10, side="right") - 1]
    return np.column_stack(estimates), (fitted, template - template.mean(axis=0), gain)


def simulation(names, calibration):
    """Change vibration at a fixed measured tilt to isolate the correction's response."""
    fitted, template, gain = calibration
    clock = np.arange(351) / HZ
    packet = np.arange(-2, 35.01, 0.36)
    sample_time = (
        packet[:, None] - np.arange(VIBRATION_PACKET_SAMPLES - 1, -1, -1) / VIBRATION_HZ
    )
    boundaries = [0, 4, 8, 12, 16, 20, 21, 25, 27, 31, 35]
    heights = [-1.4, -1.4, 2.2, 2.2, -1.4, -1.4, -1.28, -1.28, 0.6, 0.6, 0.6]

    position = np.interp(clock, boundaries, heights)
    angle = 0.12 * np.interp(sample_time, boundaries, heights)
    raw = (
        np.stack((np.sin(angle), np.zeros_like(angle), np.cos(angle)), axis=-1)
        + template
    )
    disturbance = ((sample_time >= 9) & (sample_time < 11.5)) | (
        (sample_time >= 17) & (sample_time < 19.5)
    )
    frequencies = np.array([3, 6, 9, 14]) * VIBRATION_HZ / VIBRATION_PACKET_SAMPLES
    inputs = [raw]
    for f in frequencies:
        tone = 0.003 * np.sin(2 * np.pi * f * sample_time) * disturbance
        inputs.append(raw + tone[..., None] * [1, 0.7, -0.5])
    predictions = {name: [] for name in names if name != BASE}
    for samples in inputs:
        bank = packet_designs(packet, samples, VIBRATION_HZ)
        for recipe in RECIPES:
            name = label(recipe)
            if name in predictions:
                design, _, _ = packet_grid(
                    packet, bank[recipe[:3]], clock, max_age=MAX_AGE
                )
                center, coef = fitted[recipe]
                predictions[name].append(position + gain * ((design - center) @ coef))
    high = (clock >= 9) & (clock < 12)
    low = (clock >= 17) & (clock < 20)
    return {
        name: {
            hold: {
                "baseline_vibration_mae": float(
                    np.mean(abs(waves[0][take] - position[take]))
                ),
                "max_shift_due_to_vibration": {
                    f"{f:.2f} Hz": float(np.max(abs(wave[take] - waves[0][take])))
                    for f, wave in zip(frequencies, waves[1:], strict=True)
                },
            }
            for hold, take in (("high", high), ("low", low))
        }
        for name, waves in predictions.items()
    }


def report(data, replay):
    matched_trials, estimates = [], {}
    calibrations = []

    def build(streams, timeline, parent, _tracker, settings):
        waves, calibration = levels(timeline, streams, parent, settings)
        calibrations.append(calibration)
        return waves

    def observe(trial, _indices, _reference, wave):
        if trial.repeat >= 5:
            full = np.full((len(trial.elapsed_ms), len(NAMES)), np.nan)
            full[trial.score_span] = wave
            matched_trials.append(trial)
            estimates[trial.pilot, trial.number] = full

    pilots = read_pilots(data, replay, build, chronological=True, observe_trial=observe)
    development, _ = summarize(pilots, development=True, names=NAMES)
    hold_first, eligible = choose(
        {**development, BASE: development[label(PUBLISHED)]}, names=NAMES[1:]
    )
    shape_first = max(eligible, key=lambda n: development[n]["paced"]["r"])
    reserved, rests = summarize(pilots, development=False, names=NAMES)
    retrospective = max(NAMES, key=lambda n: reserved[n]["paced"]["r"])
    leaders = tuple(
        dict.fromkeys((BASE, label(PUBLISHED), hold_first, shape_first, retrospective))
    )
    repeats = evaluate(matched_trials, estimates, NAMES)["balanced"]["methods"]
    r_col = OUTCOMES.index("r")
    for name in leaders:
        i = NAMES.index(name)
        row = reserved[name]
        row["uncued_pace"] = uncued_pace(rests, i)
        row["repeat_difference_r"] = repeats[name]["delta_r"]
        row["r_by_pilot"] = [
            float(np.mean([score[i, r_col] for repeat, score in paced if repeat >= 5]))
            for paced, _ in pilots
        ]
    return {
        "hold_first": hold_first,
        "shape_first": shape_first,
        "retrospective": retrospective,
        "eligible": eligible,
        "development": development,
        "reserved": reserved,
        "simulated_fixed_tilt": [
            simulation(leaders, calibration) for calibration in calibrations
        ],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
