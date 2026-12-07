# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0"]
# ///
"""Measure whether the Auricle reference preserves a level during annotated holds."""

import argparse
import json
import re
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

HZ = 10
BREATH_HOLD = 1
CHANNELS = ("Respiration_Belt", "Activity_Annotations")


def decode_record(header):
    time, decoded = read_channels(header, CHANNELS)
    return time, decoded["Respiration_Belt"], np.round(decoded["Activity_Annotations"])


def read_channels(header, channels, *, average_channels=()):
    """Read the release's interleaved little-endian WFDB format 32."""
    lines = header.read_text(encoding="ascii").splitlines()
    name, count, rate, samples = lines[0].split()
    count, rate, samples = int(count), int(rate), int(samples)
    if name != header.stem or rate != 1000:
        raise ValueError(f"{header.name}: expected an Auricle 1 kHz record")
    signals = [line.split() for line in lines[1 : count + 1]]
    if len(signals) != count or any(
        line[:2] != [f"{name}.dat", "32"] for line in signals
    ):
        raise ValueError(f"{header.name}: expected one WFDB format 32 data file")
    by_name = {line[-1]: i for i, line in enumerate(signals)}
    missing = set(channels) - by_name.keys()
    if missing:
        raise ValueError(
            f"{header.name}: missing channels {', '.join(sorted(missing))}"
        )
    data = header.with_suffix(".dat")
    if data.stat().st_size != samples * count * 4:
        raise ValueError(f"{header.name}: data length does not match header")
    raw = np.memmap(data, dtype="<i4", mode="r", shape=(samples, count))
    stride = rate // HZ
    blocks = samples // stride
    decoded = {}
    for channel in channels:
        index = by_name[channel]
        gain, zero = map(float, re.split("[()]", signals[index][2])[:2])
        digital = (
            raw[: blocks * stride, index].astype(float).reshape(blocks, stride)
            if channel in average_channels
            else raw[stride - 1 :: stride, index].astype(float)
        )
        digital[digital == np.iinfo(np.int32).min] = np.nan
        values = digital.mean(axis=1) if channel in average_channels else digital
        decoded[channel] = (values - zero) / gain
    time = (np.arange(1, blocks + 1) * stride - 1) / rate
    return time, decoded


def residual(parameters, time, values):
    offset, amplitude, tau = parameters
    return (offset + amplitude * np.exp(-time / tau)) - values


def retention(early, later, baseline):
    """Fraction of the earlier level change still present, preserving its sign."""
    change = early - baseline
    return float((later - baseline) / change) if abs(change) > 1e-8 else None


def inspect_hold(time, reference):
    """Compare equal windows four seconds apart, then inspect the rest of the hold."""
    if len(time) < 20 * HZ or not np.isfinite(reference).all():
        return None
    early = float(np.median(reference[2 * HZ : 3 * HZ]))
    later = float(np.median(reference[6 * HZ : 7 * HZ]))
    late = float(np.median(reference[-6 * HZ : -2 * HZ]))
    fit_stop = min(len(time) - HZ, 20 * HZ)
    fit_band = slice(2 * HZ, fit_stop)
    fitted_time = time[fit_band] - time[2 * HZ]
    fitted_values = reference[fit_band]
    variance = np.sum((fitted_values - fitted_values.mean()) ** 2)
    fit = (
        least_squares(
            residual,
            (late, early - late, 3.2),
            bounds=([-np.inf, -np.inf, 0.2], [np.inf, np.inf, 20.0]),
            args=(fitted_time, fitted_values),
        )
        if variance > 1e-12
        else None
    )
    return {
        "start_s": float(time[0]),
        "sample_support_s": len(time) / HZ,
        "early_belt_level": early,
        "belt_level_four_seconds_later": later,
        "late_belt_level": late,
        "four_second_retention_relative_to_late_level": retention(early, later, late),
        "exponential_tau_s": float(fit.x[2])
        if fit is not None and fit.success
        else None,
        "exponential_r_squared": float(1 - 2 * fit.cost / variance)
        if fit is not None and fit.success
        else None,
    }


def hold_windows(activity):
    edges = np.flatnonzero(np.diff(np.r_[False, activity == BREATH_HOLD, False]))
    return edges.reshape(-1, 2)


def audit_record(header):
    time, reference, activity = decode_record(header)
    windows = hold_windows(activity)
    bouts = [
        result
        for start, stop in windows
        if (result := inspect_hold(time[start:stop], reference[start:stop])) is not None
    ]
    return {"record": header.stem, "annotated_bouts": len(windows), "bouts": bouts}


def relative_reconstruction(values, baseline, tau):
    """Invert an assumed first-order high pass up to an unknown starting level."""
    values = np.asarray(values, dtype=float)
    if (
        values.ndim != 1
        or not len(values)
        or not np.isfinite(values).all()
        or not np.isfinite([baseline, tau]).all()
        or tau <= 0
    ):
        raise ValueError(
            "Supply finite uninterrupted samples, a baseline and positive tau"
        )
    centered = values - baseline
    previous_weight = np.exp(-1 / (HZ * tau))
    return np.r_[0.0, np.cumsum(centered[1:] - previous_weight * centered[:-1])]


def four_second_change(values, span):
    early = np.median(values[2 * HZ : 3 * HZ])
    later = np.median(values[6 * HZ : 7 * HZ])
    return float((later - early) / span)


def inverse_record(header, tau):
    time, reference, activity = decode_record(header)
    windows = [
        (a, b)
        for a, b in hold_windows(activity)
        if b - a >= 20 * HZ and np.isfinite(reference[a:b]).all()
    ]
    result = {"record": header.stem, "eligible_bouts": len(windows), "scored_bouts": []}
    if not windows:
        return {**result, "status": "no_eligible_holds"}
    start, stop = windows[0]
    regions = np.r_[0, np.flatnonzero(np.diff(activity[:start]) != 0) + 1, start]
    quiet = next(
        (
            reference[a : a + 30 * HZ]
            for a, b in pairwise(regions)
            if b - a >= 30 * HZ
            and activity[a] == 0
            and np.isfinite(reference[a : a + 30 * HZ]).all()
        ),
        None,
    )
    if quiet is None:
        return {**result, "status": "no_prior_rest_scale"}
    span = float(np.ptp(np.percentile(quiet, (5, 95))))
    if span <= 1e-8:
        return {**result, "status": "no_prior_rest_scale"}
    baseline = float(np.median(reference[stop - 6 * HZ : stop - 2 * HZ]))
    result["setup"] = {
        "reference_span": span,
        "baseline": baseline,
        "complete_s": float(time[stop - 1]),
    }
    for start, _ in windows[1:]:
        values = reference[start : start + 8 * HZ]
        reconstructed = relative_reconstruction(values, baseline, tau)
        result["scored_bouts"].append(
            {
                "start_s": float(time[start]),
                "raw_four_second_change": four_second_change(values, span),
                "inverse_four_second_change": four_second_change(reconstructed, span),
            }
        )
    return {
        **result,
        "status": "scored" if result["scored_bouts"] else "no_later_holds",
    }


def inverse_diagnostic(development, reserved):
    # Session suffixes must not turn repetitions from one participant into held-out data.
    participants = [path.stem.rsplit("_", 1)[0] for path in (*development, *reserved)]
    if not development or not reserved or len(participants) != len(set(participants)):
        raise ValueError("Use distinct development and reserved Auricle participants")
    fit = audit(development)
    tau = fit["median_across_scored_bouts"]["exponential_tau_s"]
    if tau is None:
        raise ValueError("The development records did not yield an exponential fit")
    records = [inverse_record(path, tau) for path in reserved]
    scored = [bout for record in records for bout in record["scored_bouts"]]
    return {
        "development": [p.stem for p in development],
        "development_bouts": fit["scored_bouts"],
        "tau_s": tau,
        "reserved": records,
        "reserved_bouts": len(scored),
        "four_second_median_absolute_change": {
            name: float(np.median([abs(bout[name]) for bout in scored]))
            if scored
            else None
            for name in ("raw_four_second_change", "inverse_four_second_change")
        },
        "bouts_with_change_at_most_0_10_span": {
            name: sum(abs(bout[name]) <= 0.10 for bout in scored)
            for name in ("raw_four_second_change", "inverse_four_second_change")
        },
    }


def audit(headers):
    records = [audit_record(path) for path in headers]
    bouts = [bout for record in records for bout in record["bouts"]]
    fields = (
        "four_second_retention_relative_to_late_level",
        "exponential_tau_s",
        "exponential_r_squared",
    )
    medians = {}
    for key in fields:
        values = [bout[key] for bout in bouts if bout[key] is not None]
        medians[key] = float(np.median(values)) if values else None
    return {
        "records": records,
        "annotated_bouts": sum(record["annotated_bouts"] for record in records),
        "scored_bouts": len(bouts),
        "median_across_scored_bouts": medians,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("headers", nargs="+", type=Path)
    cli.add_argument(
        "--inverse-development",
        nargs="+",
        type=Path,
        help="run the inverse-filter diagnostic using these separate training records",
    )
    args = cli.parse_args()
    result = audit(args.headers)
    if args.inverse_development:
        result["inverse_diagnostic"] = inverse_diagnostic(
            args.inverse_development, args.headers
        )
    print(json.dumps(result, indent=2, allow_nan=False))
