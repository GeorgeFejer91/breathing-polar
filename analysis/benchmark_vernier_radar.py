# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Audit force references and compare radar displacement in Figshare release 33286755 v2."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from benchmark_feedback_agreement import score_block
from benchmark_uncued_breaths import turns
from numpy.lib.stride_tricks import sliding_window_view
from scipy import fft
from scipy.signal import butter, sosfiltfilt

RADAR_HZ = 20
FORCE_HZ = 10
SETUP = 30 * RADAR_HZ
ANGLES = np.arange(-60, 61, 2)
STEERING = (
    np.exp(1j * np.pi * np.arange(4)[:, None] * np.sin(np.deg2rad(ANGLES))) / 4
).astype(np.complex64)
RANGES_M = np.arange(512) * (3e8 * 4e6 / (2 * 70.175e12 * 1024))
RANGE_BINS = np.flatnonzero((RANGES_M >= 0.4) & (RANGES_M <= 2.5))
SHIFTS = np.arange(-80, 81) / FORCE_HZ
EARLY = np.arange(40, 84, 0.1)
LATE = np.arange(94, 170, 0.1)
ALIGNMENT_FILTER = butter(3, (0.08, 0.55), btype="bandpass", fs=FORCE_HZ, output="sos")
METHODS = ("phase", "phase with setup center", "phase increments")


def read_force(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        time, force = "Data Set 1:Time(s)", "Data Set 1:Force(N)"
        data = np.asarray(
            [
                [float(row[time]), float(row[force])]
                for row in rows
                if row[time] and row[force]
            ]
        )
    if (
        len(data) < 1801
        or not np.isfinite(data).all()
        or not np.allclose(np.diff(data[:, 0]), 0.1)
    ):
        raise ValueError(
            f"{path.name} lacks 180 seconds of consecutive 10 Hz force samples"
        )
    return data


def duplicate_force_files(references):
    groups = defaultdict(list)
    for label, data in references.items():
        groups[data[:, 1].tobytes()].append(label)
    return [names for names in groups.values() if len(names) > 1]


def tx0(frame_words):
    """Unpack the first transmit chirp. The four ADC words are I0, I1, Q0, Q1."""
    data = frame_words.reshape(-1, 3, 4, 100, 4)[:, 0]
    iq = np.empty((*data.shape[:2], 200), dtype=np.complex64)
    iq.real[..., 0::2], iq.real[..., 1::2] = data[..., 0], data[..., 1]
    iq.imag[..., 0::2], iq.imag[..., 1::2] = data[..., 2], data[..., 3]
    return iq


def range_channels(path):
    words = np.fromfile(path, dtype="<i2")
    frames, discarded_words = divmod(words.size, 4800)
    if frames < 178 * RADAR_HZ:
        raise ValueError(f"{path.name} lacks enough complete radar frames")
    iq = tx0(words[: frames * 4800])
    iq -= iq.mean(axis=-1, keepdims=True)
    iq *= np.blackman(200).astype(np.float32)
    ranges = fft.fft(iq, n=1024, axis=-1)[..., RANGE_BINS].transpose(0, 2, 1)
    return ranges, discarded_words * words.itemsize


def tracked_returns(ranges):
    """Pick a range and look angle on each side using only 30 seconds of radar."""
    freq = abs(fft.fftfreq(SETUP, 1 / RADAR_HZ))
    window = np.hanning(SETUP).astype(np.float32)
    motion = fft.fft(ranges[:SETUP] * window[:, None, None], axis=0)
    energy = (abs(motion[(freq >= 0.08) & (freq <= 0.55)] @ STEERING) ** 2).mean(axis=0)
    for side in (-1, 1):
        columns = np.flatnonzero(side * ANGLES >= 20)
        rb, ab = np.unravel_index(
            energy[:, columns].argmax(), (len(RANGE_BINS), len(columns))
        )
        column = columns[ab]
        z = ranges[:, max(0, rb - 1) : rb + 2].mean(axis=1) @ STEERING[:, column]
        yield float(RANGES_M[RANGE_BINS[rb]]), int(ANGLES[column]), z


def radar_displacement(z):
    """Freeze a circle center from setup and compare phase with two raw readouts."""
    center = z[:SETUP].mean()
    setup = z[:SETUP] - center
    xy = np.column_stack((setup.real, setup.imag))
    energy = abs(setup) ** 2
    offset, _, rank, _ = np.linalg.lstsq(xy, (energy - energy.mean()) / 2, rcond=None)
    if rank == 2:
        center += complex(*offset)
    else:
        center = 0
    denominator = np.maximum(abs(z[1:]) ** 2, np.finfo(np.float32).tiny)
    steps = (z[:-1].conj() * z[1:]).imag / denominator
    return (
        np.unwrap(np.angle(z).astype(float)),
        np.unwrap(np.angle(z - center).astype(float)),
        np.r_[0.0, np.cumsum(steps, dtype=float)],
    )


def unit(values):
    centered = values - values.mean(axis=-1, keepdims=True)
    norms = np.linalg.norm(centered, axis=-1, keepdims=True)
    return np.divide(centered, norms, out=np.zeros_like(centered), where=norms > 1e-10)


def force_time(data):
    times, values = data.T
    first = np.searchsorted(times, times[-1] - 180 - 1e-9)
    return times[first:] - times[first], values[first:]


def early_alignment(radar, force):
    """Diagnostic only. Select the sign and clock shift using the early overlap."""
    waveform = unit(sosfiltfilt(ALIGNMENT_FILTER, radar))
    references = unit(sosfiltfilt(ALIGNMENT_FILTER, force, axis=1))
    correlations = references @ waveform
    chosen = abs(correlations).argmax()
    return chosen, 1 if correlations[chosen] >= 0 else -1


def scale_from_early(early, later):
    bottom, top = np.percentile(early, (5, 95))
    return (
        (later - bottom) / (top - bottom)
        if top > bottom
        else np.full_like(later, np.nan)
    )


def steady_extremes(reference, step):
    samples = 4 * FORCE_HZ
    windows = sliding_window_view(reference, samples + 1)[::step]
    median = np.median(windows, axis=1)
    steady = np.ptp(windows, axis=1) <= 0.1
    indices = np.flatnonzero(steady & ((median <= 0.25) | (median >= 0.75)))
    for index in indices:
        start = index * step
        yield (
            slice(start, start + samples + 1),
            "high" if median[index] >= 0.75 else "low",
        )


def reference_plateaus(force):
    time, values = force_time(force)
    early = values[(time >= EARLY[0] - 1e-9) & (time <= EARLY[-1] + 1e-9)]
    scored = scale_from_early(early, values[time >= 30 - 1e-9])
    return sorted({level for _, level in steady_extremes(scored, step=1)})


def amplitude(reference, output):
    if not np.isfinite(output).all():
        return {
            key: None
            for key in (
                "peak_error",
                "trough_error",
                "rise_gain",
                "fall_gain",
                "amplitude_pass",
            )
        }, []
    peaks, troughs, cycles = turns(
        reference, (slice(0, len(reference)),), 0.2, 0.12, 0.7
    )
    metrics = {}
    for key, indices in (("peak_error", peaks), ("trough_error", troughs)):
        metrics[key] = (
            float(np.median(abs(reference[indices] - output[indices])))
            if len(indices)
            else None
        )
    for key, left, right in (
        ("rise_gain", cycles[:, 0], cycles[:, 1]),
        ("fall_gain", cycles[:, 1], cycles[:, 2]),
    ):
        change = reference[right] - reference[left]
        valid = abs(change) >= 0.2
        gains = (output[right[valid]] - output[left[valid]]) / change[valid]
        metrics[key] = float(np.median(gains)) if len(gains) else None
    metrics["amplitude_pass"] = all(
        metrics[key] is not None and low <= metrics[key] <= high
        for key, low, high in (
            ("peak_error", 0, 0.15),
            ("trough_error", 0, 0.15),
            ("rise_gain", 0.8, 1.2),
            ("fall_gain", 0.8, 1.2),
        )
    )
    windows = []
    for segment, level in steady_extremes(reference, step=4 * FORCE_HZ):
        belt, motion = reference[segment], output[segment]
        windows.append(
            {
                "level": level,
                "pass": bool(
                    np.ptp(motion) <= 0.10 and np.max(abs(motion - belt)) <= 0.15
                ),
            }
        )
    return metrics, windows


def compare(time, motion, force):
    force_t, force_y = force_time(force)
    early_radar = np.interp(EARLY, time, motion)
    late_radar = np.interp(LATE, time, motion)
    early_force = np.interp(EARLY[None, :] + SHIFTS[:, None], force_t, force_y)
    shift_idx, sign = early_alignment(early_radar, early_force)
    shift = SHIFTS[shift_idx]
    late_force = np.interp(LATE + shift, force_t, force_y)
    belt = scale_from_early(early_force[shift_idx], late_force)
    radar = scale_from_early(sign * early_radar, sign * late_radar)
    amplitude_metrics, quiet = amplitude(belt, radar)
    r = unit(late_force) @ unit(sign * late_radar)
    nominal_r = unit(np.interp(LATE, force_t, force_y)) @ unit(late_radar)
    # The shared scorer expects a cue column. Only its Vernier-based PLV is used.
    locking = score_block(
        np.column_stack((late_force, late_force, sign * late_radar)), 0
    )[4][-1]
    return {
        "shift_s": float(shift),
        "sign": sign,
        "absolute_nominal_r": float(abs(nominal_r)),
        "later_signed_r": float(r),
        "later_plv": float(locking) if np.isfinite(locking) else None,
        **amplitude_metrics,
        "quiet": quiet,
    }


def summarize(rows):
    medians = {}
    for key in (
        "absolute_nominal_r",
        "later_signed_r",
        "later_plv",
        "peak_error",
        "trough_error",
        "rise_gain",
        "fall_gain",
    ):
        values = [row[key] for row in rows if row[key] is not None]
        medians[key] = float(np.median(values)) if values else None
    quiet = [window for row in rows for window in row["quiet"]]
    return {
        "n": len(rows),
        **medians,
        "correlation_at_least_point_90": int(
            sum(row["later_signed_r"] >= 0.9 for row in rows)
        ),
        "amplitude_pass": sum(row["amplitude_pass"] is True for row in rows),
        "shift_absolute_median_s": float(
            np.median([abs(row["shift_s"]) for row in rows])
        ),
        "quiet": {
            level: {
                "n": sum(window["level"] == level for window in quiet),
                "passed": sum(
                    window["level"] == level and window["pass"] for window in quiet
                ),
            }
            for level in ("high", "low")
        },
    }


def run(folder):
    references = {
        f"P{pair}_S{side}": read_force(folder / f"P{pair}_S{side}_Vernier.csv")
        for pair in range(1, 11)
        for side in (1, 2)
    }
    duplicates = duplicate_force_files(references)
    excluded = {label for names in duplicates for label in names}
    pairs, rows = [], []
    for pair in range(1, 11):
        ranges, trailing_bytes = range_channels(
            folder / f"P{pair}_S1_Raw Data FMCW Radar.bin"
        )
        returns = list(tracked_returns(ranges))
        time = np.arange(len(ranges)) / RADAR_HZ
        pairs.append(
            {
                "pair": pair,
                "complete_frames": len(ranges),
                "discarded_bytes": trailing_bytes,
                "receive_beams": [(radius, angle) for radius, angle, _ in returns],
            }
        )
        for side, (_, _, z) in enumerate(returns, 1):
            assigned, other = f"P{pair}_S{side}", f"P{pair}_S{3 - side}"
            for method, motion in zip(METHODS, radar_displacement(z), strict=True):
                for match, label in (
                    ("assigned side", assigned),
                    ("opposite side", other),
                ):
                    if label not in excluded:
                        rows.append(
                            {
                                "radar_side": assigned,
                                "reference": label,
                                "pairing": match,
                                "method": method,
                                **compare(time, motion, references[label]),
                            }
                        )
    return {
        "duplicate_force_files": duplicates,
        "force_only_four_second_plateaus": {
            label: reference_plateaus(force)
            for label, force in references.items()
            if label not in excluded
        },
        "pairs": pairs,
        "summary": {
            method: {
                match: summarize(
                    [
                        row
                        for row in rows
                        if row["method"] == method and row["pairing"] == match
                    ]
                )
                for match in ("assigned side", "opposite side")
            }
            for method in METHODS
        },
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(
        json.dumps(run(args.folder), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
