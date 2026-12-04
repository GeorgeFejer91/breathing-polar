# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Test whether motion inside a completed H10 packet helps live breath feedback."""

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
from benchmark_polar_correlation import load_trials
from benchmark_polar_only import packet_grid
from polar_repeat_setup import HZ, MAX_AGE
from reconstruct_pilot_feedback import PACKET_SAMPLES, ROOT, previous_indices
from threadpoolctl import threadpool_limits

GROUPS = (
    "packet averages",
    "native 12 samples",
    "native 36 samples",
    "combined 36 samples",
)
PENALTIES = (0.1, 1, 10)
SETTINGS = tuple(product(GROUPS, PENALTIES))
NAMES = (BASE, *(f"{group}, ridge {penalty:g}" for group, penalty in SETTINGS))
BENCHMARK = "earlier Vernier fit of all native samples"


def local_motion(samples, hz):
    """Linear and quadratic time contrasts, fitted separately on all three axes."""
    time = (np.arange(samples.shape[1]) - (samples.shape[1] - 1) / 2) / hz
    curvature = time**2 - np.mean(time**2)
    weights = np.column_stack(
        (time / (time @ time), 2 * curvature / (curvature @ curvature))
    )
    # Remove the first sample, so perfectly constant input produces exact zeros.
    centered = samples - samples[:, :1]
    return (weights.T @ centered).reshape(len(samples), 6)


def packet_motion(stamps, mean):
    """Use only the last three packet averages and withdraw history after a gap."""
    spacing = np.diff(stamps)
    if len(stamps) < 3 or not (np.isfinite(spacing) & (spacing > 0)).all():
        raise ValueError("Expected at least three ordered packet clocks")
    continuing = spacing <= MAX_AGE
    v = np.divide(
        np.diff(mean, axis=0),
        spacing[:, None],
        where=continuing[:, None],
        out=np.zeros_like(mean[1:]),
    )
    a = 2 * np.diff(v, axis=0) / (spacing[1:] + spacing[:-1])[:, None]
    a[~(continuing[1:] & continuing[:-1])] = 0
    return np.column_stack((np.pad(v, ((1, 0), (0, 0))), np.pad(a, ((2, 0), (0, 0)))))


def motion_bank(stamps, mean, native, hz):
    average_motion = packet_motion(stamps, mean)
    native36 = local_motion(native, hz)
    return dict(
        zip(
            GROUPS,
            (
                average_motion,
                local_motion(native[:, -12:], hz),
                native36,
                np.column_stack((average_motion, native36)),
            ),
            strict=True,
        )
    )


def ridge_coefficients(design, residual, penalty):
    """Estimate a correction on setup only. Center for fitting, then omit the intercept."""
    x = design - np.mean(design, axis=0)
    y = residual - np.mean(residual)
    scale = np.maximum(1e-10, np.sqrt(np.mean(x**2, axis=0)))
    x /= scale
    ridge = penalty * len(x) * np.eye(x.shape[1])
    return np.linalg.solve(x.T @ x + ridge, x.T @ y) / scale


def fit_diagnostic(
    timeline, parent, settings, gain_end, native, trials, average_motion
):
    """Vernier-trained diagnostic for whether the cue is the limiting setup target."""
    clock = timeline.clock
    packet = timeline.packet
    latest = previous_indices(packet, clock)
    clean = native - native[:, :1]
    detail = clean - clean.mean(axis=1, keepdims=True)
    features = np.column_stack((average_motion, detail.reshape(len(packet), -1)))
    fresh = (latest >= 0) & (clock - packet[np.maximum(latest, 0)] <= MAX_AGE)
    design = features[np.maximum(latest, 0)]
    starts = {window[0]: window[-2] for window in timeline.windows}
    first_reserved = min(t.number for t in trials if t.repeat in (5, 6))
    eligible = [
        t
        for t in trials
        if t.number < first_reserved
        and starts[t.number] >= gain_end
        and t.repeat in (2, 3, 4)
    ]
    indices = timeline.trial_indices(eligible)
    design_rows, target_rows = [], []
    for trial in eligible:
        ix = indices[trial.number][trial.score_span]
        if not (
            clock[ix][0] >= gain_end
            and fresh[ix].all()
            and np.isfinite(parent[ix]).all()
        ):
            raise ValueError(
                "Unexpected gaps in the paired diagnostic's earlier training data"
            )
        # Per-trial mean removal removes any constant discrepancy from resting height.
        residual = trial.references[trial.score_span, 1] - settings["gain"] * parent[ix]
        design_rows.append(design[ix] - np.mean(design[ix], axis=0))
        target_rows.append(residual - np.mean(residual))
    coef = ridge_coefficients(np.vstack(design_rows), np.concatenate(target_rows), 1)
    fit_end = max(timeline.windows[t.number - 1][-1] for t in eligible)
    return np.where(fresh, design @ coef, 0.0), fit_end, len(eligible)


def levels(timeline, streams, parent, settings, diagnostic_trials=None):
    packet, mean, clock = timeline.packet, timeline.xyz, timeline.clock
    stamps, raw, rate = streams["Accelerometer"]
    if rate != 100 or raw.shape != (len(packet) * PACKET_SAMPLES, 3):
        raise ValueError("Expected complete 100 Hz XYZ packets from the two pilots")
    native = raw.reshape(-1, PACKET_SAMPLES, 3) / 1000
    np.testing.assert_array_equal(stamps[PACKET_SAMPLES - 1 :: PACKET_SAMPLES], packet)
    np.testing.assert_allclose(native[:, -12:].mean(axis=1), mean, atol=1e-12, rtol=0)
    by_packet = motion_bank(packet, mean, native, rate)
    take_all, fresh, _ = packet_grid(
        packet, np.column_stack(tuple(by_packet.values())), clock, max_age=MAX_AGE
    )

    gain = settings["gain"]
    start = timeline.windows[settings["gain_setup_trial"] - 1][-2]
    setup = interval(clock, start, start + 20)
    if (
        setup.stop - setup.start != 20 * HZ
        or not fresh[setup].all()
        or not np.isfinite(parent[setup]).all()
    ):
        raise ValueError("The fit needs both complete normal setup breaths")
    # Fit the missing dynamic part of the unadjusted Polar readout. The additional
    # rest offset and gain remain exactly the reference method's for every variant.
    target = 0.5 + 0.25 * np.sin(2 * np.pi * 0.1 * (clock[setup] - start))
    residual = target - parent[setup]
    wave, coefficients = [gain * parent], {}
    offset = 0
    for group, packet_values in by_packet.items():
        width = packet_values.shape[1]
        design = take_all[:, offset : offset + width]
        offset += width
        for penalty in PENALTIES:
            coef = ridge_coefficients(design[setup], residual, penalty)
            correction = np.where(fresh & (clock >= start + 20), design @ coef, 0.0)
            wave.append(gain * (parent + correction))
            coefficients[f"{group}, ridge {penalty:g}"] = coef.tolist()
    diagnostic = None
    if diagnostic_trials is not None:
        correction, fit_end, fit_trials = fit_diagnostic(
            timeline,
            parent,
            settings,
            start + 20,
            native,
            diagnostic_trials,
            by_packet["packet averages"],
        )
        reserved_start = min(
            timeline.windows[t.number - 1][-2]
            for t in diagnostic_trials
            if t.repeat in (5, 6)
        )
        if fit_end >= reserved_start:
            raise ValueError("The diagnostic consumed a reserved observation")
        diagnostic = {"paired_earlier_trials": fit_trials, "columns": 114, "ridge": 1}
        wave.append(gain * parent + np.where(clock >= fit_end, correction, 0.0))
    return np.column_stack(wave), coefficients, diagnostic


def simulation(coefficients):
    """Over-range, four-second and sustained plateaus, with known small reversals."""
    # Non-periodic 100 Hz tilt; smooth ramps are followed by steady fresh input.
    hz = 100
    time = np.arange(4608) / hz
    level = np.interp(
        time,
        (0, 4, 8, 12, 16, 20, 24, 25.5, 30, 34, 39, 43),
        (0, 0, 1.8, 1.8, -0.8, -0.8, -0.8, -0.66, -0.66, 0.7, 0.7, 0.7),
    )
    angle = 0.04 * level
    native = np.column_stack((np.sin(angle), np.zeros_like(angle), np.cos(angle)))
    native = native.reshape(-1, PACKET_SAMPLES, 3)
    stamps = time[PACKET_SAMPLES - 1 :: PACKET_SAMPLES]
    bank = motion_bank(stamps, native[:, -12:].mean(axis=1), native, hz)
    report = {}
    for group, penalty in SETTINGS:
        name = f"{group}, ridge {penalty:g}"
        correction = bank[group] @ coefficients[name]
        report[name] = {
            "peak_abs_ramp_correction": float(np.max(abs(correction))),
            "settled_hold_correction": {
                label: float(
                    np.max(abs(correction[(stamps >= start) & (stamps < end)]))
                )
                for label, start, end in (
                    ("high", 9.5, 12),
                    ("low", 18, 24),
                    ("small_rise", 27, 30),
                    ("middle", 36, 39),
                )
            },
        }
    return report


def report(data, replay, *, vernier_diagnostic=False):
    fitted = []
    diagnostics = []
    trials = load_trials(replay) if vernier_diagnostic else []

    def build(streams, timeline, parent, _tracker, settings):
        pilot = len(fitted) + 1
        matching = (
            [t for t in trials if t.pilot == pilot] if vernier_diagnostic else None
        )
        bank, coefficients, diagnostic = levels(
            timeline, streams, parent, settings, matching
        )
        fitted.append(coefficients)
        diagnostics.append(diagnostic)
        return bank

    pilots = read_pilots(data, replay, build, chronological=True)
    names = (*NAMES, BENCHMARK) if vernier_diagnostic else NAMES
    development, _ = summarize(pilots, development=True, names=names)
    development.pop(BENCHMARK, None)
    selected, eligible = choose(development, names=NAMES)
    reserved, rests = summarize(pilots, development=False, names=names)
    for i, name in enumerate(NAMES):
        reserved[name]["uncued_pace"] = uncued_pace(rests, i)
    result = {
        "development_paced_trials": sum(
            repeat < 5 for paced, _ in pilots for repeat, _ in paced
        ),
        "reserved_paced_trials": sum(
            repeat >= 5 for paced, _ in pilots for repeat, _ in paced
        ),
        "selection": selected,
        "eligible": eligible,
        "development": development,
        "reserved": reserved,
        "setup_coefficients": fitted,
        "simulation": [simulation(coef) for coef in fitted],
    }
    if vernier_diagnostic:
        # Later *paced* repeats follow this fit. Some rest blocks precede it.
        result["vernier_diagnostic"] = {
            "fit": diagnostics,
            "reserved_paced_only": reserved[BENCHMARK]["paced"],
        }
        del reserved[BENCHMARK]
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    cli.add_argument(
        "--vernier-diagnostic",
        action="store_true",
        help="Fit all native samples to earlier Vernier with later paced scoring only",
    )
    args = cli.parse_args()
    with threadpool_limits(1):
        print(
            json.dumps(
                report(
                    args.data, args.replay, vernier_diagnostic=args.vernier_diagnostic
                ),
                indent=2,
                allow_nan=False,
            )
        )
