# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0", "pandas==3.0.1"]
# ///
"""Measure fixed-scale acceleration on independently selected human hold plateaus."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from polar_signal_processing import HZ, ema
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

INPUT_HZ = 10_000
HOLD_SAMPLES = 4 * HZ + 1
COHORT = range(1, 9)


def load_recording(source):
    """Reduce completed acquisition blocks and date them at the last input sample."""
    hop = INPUT_HZ // HZ
    reduced = []
    seen = 0
    for frame in pd.read_csv(
        source, usecols=["Time", "ACC", "ERB"], dtype=float, chunksize=100 * hop
    ):
        data = frame[["Time", "ACC", "ERB"]].to_numpy()
        expected = np.arange(seen, seen + len(data)) / INPUT_HZ
        if not np.isfinite(data).all() or not np.allclose(
            data[:, 0], expected, atol=1e-6, rtol=0
        ):
            raise ValueError(f"{source.name} does not have a complete 10 kHz clock")
        seen += len(data)
        used = len(data) // hop * hop
        blocks = data[:used].reshape(-1, hop, 3)
        reduced.append(
            np.column_stack((blocks[:, -1, 0], blocks[:, :, 1:].mean(axis=1)))
        )
    return np.concatenate(reduced).T


def normalized(values, setup):
    bottom, center, top = np.quantile(values[setup], (0.05, 0.50, 0.95))
    if top == bottom:
        raise ValueError("Constant setup signal")
    return (values - center) / (top - bottom)


def reference_pair(time, belt):
    """Find ordered upper and lower plateaus using the belt alone."""
    steady_quiet = np.median(belt[(time >= 215) & (time < 275)])
    starts = np.flatnonzero(time[: 1 - HOLD_SAMPLES] >= 295)[::5]
    if not len(starts):
        return None
    candidates = belt[starts[:, None] + np.arange(HOLD_SAMPLES)]
    lower, levels, upper = np.quantile(candidates, (0.05, 0.50, 0.95), axis=1)
    stable = upper - lower <= 0.25
    # Keep a pairing only when both windows are flat and distinct from one another.
    high, low = np.nonzero(
        (stable & (levels >= steady_quiet + 0.80))[:, None]
        & stable[None, :]
        & (starts[None, :] >= starts[:, None] + 12 * HZ)
        & (levels[:, None] - levels[None, :] >= 0.80)
    )
    if not len(high):
        return None
    winner = np.argmax(levels[high] - levels[low])
    return tuple(
        slice(start, start + HOLD_SAMPLES)
        for start in starts[[high[winner], low[winner]]]
    )


def estimates(acc):
    smoothed = ema(acc, 0.20)
    past = smoothed[np.maximum(0, np.arange(len(acc)) - 4)]
    delta = smoothed - past
    return {
        "latest_completed_block": acc,
        "ema_0p2_s": smoothed,
        "trailing_median_0p9_s": median_filter(acc, size=9, origin=4, mode="nearest"),
        "ema_with_gated_lead": smoothed
        + delta * np.abs(delta) / (np.abs(delta) + 0.15),
    }


def hold_summary(wave, belt, pair):
    high, low = pair
    high_level, low_level = np.median(wave[high]), np.median(wave[low])
    high_reference, low_reference = np.median(belt[high]), np.median(belt[low])
    return {
        "high_to_low_gain": float(
            (high_level - low_level) / (high_reference - low_reference)
        ),
        "high_level_error": float(high_level - high_reference),
        "low_level_error": float(low_level - low_reference),
        "high_drift": float(np.median(wave[high][-HZ:]) - np.median(wave[high][:HZ])),
        "low_drift": float(np.median(wave[low][-HZ:]) - np.median(wave[low][:HZ])),
    }


def evaluate(recordings, readouts=estimates):
    # Fix one axis polarity from the two donor hardware recordings.
    donor_r = []
    for time, acc, belt in recordings[:2]:
        setup = (time >= 5) & (time < 65)
        donor_r.append(float(np.corrcoef(ema(acc, 0.20)[setup], belt[setup])[0, 1]))
    polarity = 1 if np.mean(donor_r) >= 0 else -1
    recipients = []
    for wearer, (time, acc, belt) in enumerate(recordings[2:], 3):
        setup = (time >= 5) & (time < 65)
        quiet = (time >= 65) & (time < 275)
        acc = normalized(polarity * acc, setup)
        belt = normalized(belt, setup)
        pair = reference_pair(time, belt)
        peaks, _ = find_peaks(belt[quiet], prominence=0.25, distance=1.1 * HZ)
        rate_interval = np.diff(time[quiet][peaks])
        row = {
            "recording": f"sub{wearer:03}",
            "quiet_breathing_interval_p10_p90_s": np.quantile(
                rate_interval, [0.1, 0.9]
            ).tolist(),
            "comparison": {},
            "reference_plateaus": None,
        }
        if pair:
            row["reference_plateaus"] = {
                name: {
                    "start_s": float(time[span.start]),
                    "level": float(np.median(belt[span])),
                    "drift": float(
                        np.median(belt[span][-HZ:]) - np.median(belt[span][:HZ])
                    ),
                }
                for name, span in zip(("upper", "lower"), pair, strict=True)
            }
        for name, wave in readouts(acc).items():
            row["comparison"][name] = {
                "quiet_signed_r": float(np.corrcoef(wave[quiet], belt[quiet])[0, 1]),
                "plateaus": hold_summary(wave, belt, pair) if pair else None,
            }
        # A separate diagnostic removes offsets between short chronological windows.
        quiet_ticks = np.flatnonzero(quiet)
        quiet_blocks = quiet_ticks.reshape(-1, 30 * HZ)
        paired = np.stack((acc[quiet_blocks], belt[quiet_blocks]), axis=-1)
        centered = paired - paired.mean(axis=1, keepdims=True)
        row["short_window_centered_r_diagnostic"] = float(
            np.corrcoef(centered.reshape(-1, 2).T)[0, 1]
        )
        recipients.append(row)
    return {
        "polarity_donor_r": donor_r,
        "axis_polarity": polarity,
        "recipients": recipients,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "directory", type=Path, help="directory with the original FOSTER CSVs"
    )
    args = cli.parse_args()
    samples = [load_recording(args.directory / f"sub{i:03}.csv") for i in COHORT]
    print(json.dumps(evaluate(samples), indent=2, allow_nan=False))
