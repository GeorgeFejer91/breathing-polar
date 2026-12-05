# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0"]
# ///
"""Measure whether the Auricle reference preserves a level during annotated holds."""

import argparse
import json
import re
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


def audit_record(header):
    time, reference, activity = decode_record(header)
    edges = np.flatnonzero(np.diff(np.r_[False, activity == BREATH_HOLD, False]))
    windows = edges.reshape(-1, 2)
    bouts = [
        result
        for start, stop in windows
        if (result := inspect_hold(time[start:stop], reference[start:stop])) is not None
    ]
    return {"record": header.stem, "annotated_bouts": len(windows), "bouts": bouts}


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
    args = cli.parse_args()
    print(json.dumps(audit(args.headers), indent=2, allow_nan=False))
