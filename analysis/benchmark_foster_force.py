# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0", "pandas==3.0.1"]
# ///

"""Compare acceleration and same-site contact force on reserved human holds."""

import argparse
import json
from hashlib import file_digest
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
import pandas as pd
from audit_foster_holds import (
    INPUT_HZ,
    estimates,
    hold_summary,
    normalized,
    reference_pair,
)
from polar_signal_processing import HZ, ema
from scipy.signal import butter, find_peaks, hilbert, sosfilt, sosfilt_zi, sosfiltfilt
from scipy.stats import spearmanr

ARCHIVE_SHA256 = "f2eeb30d5f2f7e2ab912d289e7fac0fd72bc35b7c31a2acbe55f03fe97f78c6b"
CHANNELS = ("Time", "ACC", "PVDF", "PZT", "ERB")
DEVELOPMENT = tuple(range(1, 9))
RESERVED = tuple(range(9, 41))
ACC_RATE = 100
WEIGHTS = (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0)
NORMAL_START, NORMAL_END = 65, 275
DIAGNOSTIC_SHIFT = 15


def load_recording(source):
    """Reduce completed 10 ms means, then estimate vibration from acceleration alone."""
    hop = INPUT_HZ // ACC_RATE
    reduced = []
    seen = 0
    for frame in pd.read_csv(
        source, usecols=CHANNELS, dtype=float, chunksize=5000 * hop
    ):
        data = frame[list(CHANNELS)].to_numpy()
        expected = np.arange(seen, seen + len(data)) / INPUT_HZ
        if not np.isfinite(data).all() or not np.allclose(
            data[:, 0], expected, atol=1e-6, rtol=0
        ):
            raise ValueError(f"{source.name} does not have a complete 10 kHz clock")
        seen += len(data)
        used = len(data) // hop * hop
        blocks = data[:used].reshape(-1, hop, len(CHANNELS))
        reduced.append(
            np.column_stack((blocks[:, -1, 0], blocks[:, :, 1:].mean(axis=1)))
        )
    transformed = np.concatenate(reduced)
    acceleration = transformed[:, 1]
    sos = butter(2, (5, 30), "bandpass", fs=ACC_RATE, output="sos")
    vibration, _ = sosfilt(sos, acceleration, zi=sosfilt_zi(sos) * acceleration[0])
    by_display = ACC_RATE // HZ
    frames = len(transformed) // by_display
    raw = transformed[: frames * by_display].reshape(frames, by_display, len(CHANNELS))
    energy = np.mean(
        vibration[: frames * by_display].reshape(frames, by_display) ** 2, axis=1
    )
    return (raw[:, -1, 0], raw[:, :, 1:].mean(axis=1), energy)


def corr(a, b):
    if np.ptp(a) <= 1e-12 or np.ptp(b) <= 1e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def phase_agreement(a, b):
    sos = butter(2, (0.04, 0.45), "bandpass", fs=HZ, output="sos")
    phase = np.angle(hilbert(sosfiltfilt(sos, np.column_stack((a, b)), axis=0), axis=0))
    inner = phase[4 * HZ : -4 * HZ]
    difference = np.mean(np.exp(1j * np.diff(inner, axis=1)))
    return {
        "plv": float(abs(difference)),
        "abs_phase_offset_deg": float(abs(np.rad2deg(np.angle(difference)))),
    }


def oracle_time_shift(wave, belt):
    """Best retrospective signed r with one constant shift and common overlap."""
    at = np.arange(DIAGNOSTIC_SHIFT, len(wave) - DIAGNOSTIC_SHIFT)
    shifts = np.arange(-DIAGNOSTIC_SHIFT, DIAGNOSTIC_SHIFT + 1)
    reference = belt[at] - belt[at].mean()
    candidate = wave[at + shifts[:, None]]
    candidate -= candidate.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(candidate, axis=1) * np.linalg.norm(reference)
    scores = np.divide(
        candidate @ reference, norm, out=np.full(len(shifts), np.nan), where=norm > 0
    )
    return float(np.nanmax(scores)) if np.isfinite(scores).any() else None


def setup_mask(time):
    return (time >= 5) & (time < NORMAL_START)


def frozen_signs(development):
    evidence = []
    for time, data, _ in development:
        samples = data[setup_mask(time)]
        evidence.append(
            [corr(ema(samples[:, i], 0.20), samples[:, -1]) for i in range(3)]
        )
    return np.where(np.median(np.asarray(evidence, dtype=float), axis=0) >= 0, 1, -1)


def vibration_adjustment(level, energy, setup):
    """A transient correction that is zero on a steady observed level."""
    noise = max(float(np.median(energy[setup])) * 1e-6, np.finfo(float).tiny)
    log_energy = normalized(np.log(energy + noise), setup)
    slow = ema(log_energy, 1.2)
    faster = ema(log_energy, 0.3)
    past = level[np.maximum(np.arange(len(level)) - 4, 0)]
    slip = abs(level - past)
    return (faster - slow) * slip / (slip + 0.15)


def breath_turns(belt):
    troughs, _ = find_peaks(-belt, prominence=0.15, distance=1.1 * HZ)
    starts, stops = troughs[:-1], troughs[1:]
    peaks = np.array(
        [
            start + np.argmax(belt[start:stop])
            for start, stop in zip(starts, stops, strict=True)
        ],
        dtype=int,
    )
    keep = (belt[peaks] - belt[starts] >= 0.15) & (belt[peaks] - belt[stops] >= 0.15)
    return starts[keep], peaks[keep], stops[keep]


def breath_gains(wave, belt, turns):
    start, peak, stop = turns
    expected_rise, expected_fall = belt[peak] - belt[start], belt[peak] - belt[stop]
    rise, fall = wave[peak] - wave[start], wave[peak] - wave[stop]
    depth, target_depth = (rise + fall) / 2, (expected_rise + expected_fall) / 2
    return {
        "rise_gain": median_or_none(rise / expected_rise),
        "fall_gain": median_or_none(fall / expected_fall),
        "depth_rank_r": float(spearmanr(depth, target_depth).statistic)
        if len(depth) >= 3 and np.ptp(depth) > 0 and np.ptp(target_depth) > 0
        else None,
    }


def window_scores(time, data, energy, signs):
    setup = setup_mask(time)
    normal = (time >= NORMAL_START) & (time < NORMAL_END)
    acc, pvdf, pzt = (
        normalized(sign * motion, setup)
        for sign, motion in zip(signs, data.T[:3], strict=True)
    )
    belt = normalized(data[:, -1], setup)
    pair = reference_pair(time, belt)
    turns = breath_turns(belt[normal])
    base = estimates(acc)["ema_with_gated_lead"]
    correction = vibration_adjustment(ema(acc, 0.2), energy, setup)
    waves = {
        "acceleration direct": acc,
        "acceleration gated lead": base,
        "PVDF contact force": ema(pvdf, 0.2),
        "PZT contact force": ema(pzt, 0.2),
        **{
            f"acceleration vibration {weight:g}": base
            + np.clip(weight * correction, -0.25, 0.25)
            for weight in WEIGHTS
            if weight
        },
    }
    return {
        key: {
            "r": corr(wave[normal], belt[normal]),
            **phase_agreement(wave[normal], belt[normal]),
            "hindsight_shift_r": oracle_time_shift(wave[normal], belt[normal]),
            **breath_gains(wave[normal], belt[normal], turns),
            "excursion_ratio": float(
                np.ptp(np.quantile(wave[normal], [0.05, 0.95]))
                / np.ptp(np.quantile(belt[normal], [0.05, 0.95]))
            ),
            "plateaus": hold_summary(wave, belt, pair) if pair else None,
        }
        for key, wave in waves.items()
    }


def median_or_none(values):
    shifted = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.median(shifted)) if shifted else None


def summarize(rows):
    result = {}
    for name in rows[0]:
        wave = [row[name] for row in rows]
        holds = [w["plateaus"] for w in wave if w["plateaus"] is not None]
        errors = ("high_level_error", "low_level_error", "high_drift", "low_drift")
        result[name] = {
            **{
                metric: median_or_none([w[metric] for w in wave])
                for metric in (
                    "r",
                    "plv",
                    "abs_phase_offset_deg",
                    "hindsight_shift_r",
                    "excursion_ratio",
                    "rise_gain",
                    "fall_gain",
                    "depth_rank_r",
                )
            },
            "people": len(wave),
            "r_at_least_0p90": sum(w["r"] is not None and w["r"] >= 0.9 for w in wave),
            "hold_pairs": len(holds),
            "high_to_low_gain": median_or_none([q["high_to_low_gain"] for q in holds]),
            **{
                f"abs_{metric}": median_or_none([abs(q[metric]) for q in holds])
                for metric in errors
            },
            "level_and_drift_within_0p10_both_holds": sum(
                all(abs(row[m]) <= 0.10 for m in errors) for row in holds
            ),
        }
    return result


def select(summary):
    baseline = "acceleration gated lead"
    prior = summary[baseline]
    admissible = [baseline]
    for name, row in summary.items():
        if name.startswith("acceleration vibration ") and all(
            row[key] is not None
            and prior[key] is not None
            and row[key] <= prior[key] + 0.02
            for key in (
                "abs_high_level_error",
                "abs_low_level_error",
                "abs_high_drift",
                "abs_low_drift",
            )
        ):
            admissible.append(name)
    return max(admissible, key=lambda name: summary[name]["r"])


def run(archive_path):
    with archive_path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("The FOSTER ZIP differs from the published OSF checksum")
    with ZipFile(archive_path) as archive:
        members = {PurePosixPath(name).name: name for name in archive.namelist()}

        def recording(number):
            with archive.open(members[f"sub{number:03}.csv"]) as session:
                return load_recording(session)

        development = [recording(n) for n in DEVELOPMENT]
        signs = frozen_signs(development)
        training = summarize([window_scores(*data, signs) for data in development])
        selected = select(training)
        reserved = summarize([window_scores(*recording(n), signs) for n in RESERVED])
    return {
        "signs_acc_pvdf_pzt": signs.tolist(),
        "selected": selected,
        "development": training,
        "reserved": reserved,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    print(json.dumps(run(cli.parse_args().archive), indent=2, allow_nan=False))
