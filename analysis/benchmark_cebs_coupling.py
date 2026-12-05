# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1"]
# ///
"""Test causal compensation for an AC-coupled chest accelerometer in CEBSDB."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from benchmark_circumference_linkage import median_or_none, robust_span
from scipy.signal import butter, lfilter, sosfilt
from score_wearer_control import cycle_intervals, cycle_score, waveform

HZ = 10
ACCEL_CUTOFF_HZ = 0.50
BELT_CUTOFF_HZ = 0.05
SETUP = slice(5 * HZ, 35 * HZ)
TRACKING = slice(40 * HZ, None)
METHODS = (
    "measured",
    "match belt cutoff",
    "restore slow levels",
    "restore after bias removal",
    "vibration energy",
)
LATE_MUSIC = slice(-300 * HZ, None)


def inverse_highpass(values, cutoff_hz):
    """Apply a ratio of first-order high-pass filters in arrival order."""
    measured = np.exp(-2 * np.pi * ACCEL_CUTOFF_HZ / HZ)
    target = np.exp(-2 * np.pi * cutoff_hz / HZ)
    return lfilter([target / measured, -target], [1, -target], values)


def verified_bytes(path, checksums):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != checksums[path.name]:
        raise ValueError(f"Checksum mismatch: {path.name}")
    return content


def read_pair(directory, checksums, record):
    header = directory / f"{record}.hea"
    data = directory / f"{record}.dat"
    lines = verified_bytes(header, checksums).decode("ascii").splitlines()
    name, channels, hz, count = lines[0].split()
    labels = [r.split()[-1] for r in lines[1:5]]
    if (name, channels, hz, labels) != (
        record,
        "4",
        "5000",
        ["I", "II", "RESP", "SCG"],
    ):
        raise ValueError(f"Unexpected header: {record}")
    samples = np.frombuffer(verified_bytes(data, checksums), dtype="<i2").reshape(-1, 4)
    if len(samples) != int(count) or any(
        row.split()[:2] != [data.name, "16"] for row in lines[1:5]
    ):
        raise ValueError(f"Unexpected waveform layout: {record}")
    complete = len(samples) // 50 * 50
    if np.any(samples[:complete, 2:] == -32768):
        raise ValueError(f"Unexpected missing RESP or SCG samples: {record}")
    blocks = samples[:complete, 2:].reshape(-1, 50, 2).mean(axis=1)
    for column, line in enumerate(lines[3:5]):
        match = re.fullmatch(r"([0-9.]+)\((-?\d+)\)/mV", line.split()[2])
        if match is None or float(match[1]) <= 0:
            raise ValueError(f"Unexpected voltage scale: {record}")
        blocks[:, column] = (blocks[:, column] - int(match[2])) / float(match[1])
    return blocks.T


def lowpass(values, tau):
    alpha = -np.expm1(-1 / (HZ * tau))
    return values[0] + lfilter([alpha], [1, alpha - 1], values - values[0])


def readouts(reference, acceleration, bias=None):
    size = len(acceleration) // 10 * 10
    belt = reference[:size].reshape(-1, 10).mean(axis=1)
    blocks = acceleration[:size].reshape(-1, 10).mean(axis=1)
    if bias is None:
        bias = float(blocks[SETUP].mean())
    fast = sosfilt(
        butter(2, (5, 25), fs=100, btype="bandpass", output="sos"), acceleration[:size]
    )
    energy = np.log(np.maximum(1e-12, (fast.reshape(-1, 10) ** 2).mean(axis=1)))
    signals = (
        lowpass(blocks, 0.20),
        lowpass(inverse_highpass(blocks, BELT_CUTOFF_HZ), 0.20),
        lowpass(inverse_highpass(blocks, 0), 0.20),
        lowpass(inverse_highpass(blocks - bias, 0), 0.20),
        lowpass(energy, 0.35),
    )
    return belt, dict(zip(METHODS, signals, strict=True)), bias


def score(time, reference, signal):
    cycles = cycle_intervals(time, reference, 0.10, 0.11)
    left, top, right = cycles.T
    rises = (signal[top] - signal[left]) / (reference[top] - reference[left])
    falls = (signal[top] - signal[right]) / (reference[top] - reference[right])
    # Give a separate hindsight check the same overlap at every fixed shift.
    edge = round(1.5 * HZ)
    central = reference[edge:-edge]
    shifted = [
        waveform(central, signal[start : start + len(central)])["signed_r"]
        for start in range(2 * edge + 1)
    ]
    return {
        **waveform(reference, signal),
        **cycle_score(time, reference, signal, 0.10, max_gap=0.11),
        "rise_gain": median_or_none(rises),
        "fall_gain": median_or_none(falls),
        "best_hindsight_abs_r": max(
            (abs(r) for r in shifted if r is not None), default=None
        ),
    }


def normalize(values, setup):
    baseline = setup[SETUP]
    span = robust_span(baseline)
    if span <= 1e-10:
        raise ValueError("Unusable setup range")
    return (values - np.median(baseline)) / span


def benchmark(directory):
    manifest = {
        name: value
        for value, name in (
            row.split()
            for row in (directory / "SHA256SUMS.txt").read_text().splitlines()
        )
    }
    signs = {method: [] for method in METHODS}
    records = {
        period: {method: [] for method in METHODS}
        for period in ("baseline", "late music")
    }
    duplicated = []
    for person in range(1, 21):
        first, after, music = (f"{prefix}{person:03d}.dat" for prefix in "bpm")
        verified_bytes(directory / after, manifest)
        if manifest[first] == manifest[after]:
            duplicated.append(person)
        reference, signals, bias = readouts(
            *read_pair(directory, manifest, f"b{person:03d}")
        )
        if person <= 5:
            for method, signal in signals.items():
                signs[method].append(
                    waveform(reference[TRACKING], signal[TRACKING])["signed_r"]
                )
            continue
        if manifest[music] in (manifest[first], manifest[after]):
            raise ValueError(f"The long waveform duplicates another file: {music}")
        later_ref, later_signals, _ = readouts(
            *read_pair(directory, manifest, f"m{person:03d}"), bias=bias
        )
        for period, (belt, readings, region) in zip(
            records,
            ((reference, signals, TRACKING), (later_ref, later_signals, LATE_MUSIC)),
            strict=True,
        ):
            target = normalize(belt, reference)[region]
            times = np.arange(len(target)) / HZ
            for method, signal in readings.items():
                polarity = 1 if median_or_none(signs[method]) >= 0 else -1
                estimate = polarity * normalize(signal, signals[method])[region]
                records[period][method].append(score(times, target, estimate))
    metrics = (
        "signed_r",
        "phase_locking",
        "phase_coverage",
        "mean_phase_offset_degrees",
        "rise_gain",
        "fall_gain",
        "level_rmse",
        "best_hindsight_abs_r",
    )
    scores = {
        period: {
            method: {
                "people": len(rows),
                "r_at_least_090": sum(
                    x["signed_r"] is not None and x["signed_r"] >= 0.90 for x in rows
                ),
                **{
                    metric: median_or_none(
                        [x[metric] for x in rows if x[metric] is not None]
                    )
                    for metric in metrics
                },
            }
            for method, rows in methods.items()
        }
        for period, methods in records.items()
    }
    return {"identical_baseline_and_after_music_files": duplicated, "scores": scores}


def synthetic_holds():
    level = np.repeat([0.0, 1.5, -0.5], 4 * HZ)
    alpha = np.exp(-2 * np.pi * ACCEL_CUTOFF_HZ / HZ)
    measured = lfilter([alpha, -alpha], [1, -alpha], level)
    predictions = {
        "restore exact model": inverse_highpass(measured, 0),
        "restore with offset": inverse_highpass(measured + 0.005, 0),
        "match belt cutoff": inverse_highpass(measured, BELT_CUTOFF_HZ),
    }
    return {
        name: {
            "last_second_high": float(np.median(signal[70:80])),
            "last_second_low": float(np.median(signal[110:120])),
        }
        for name, signal in predictions.items()
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    print(
        json.dumps(
            {
                "humans": benchmark(cli.parse_args().archive),
                "simulation": synthetic_holds(),
            },
            indent=2,
            allow_nan=False,
        )
    )
