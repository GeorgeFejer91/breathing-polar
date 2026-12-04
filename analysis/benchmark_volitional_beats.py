# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare accelerometer-only beat windows with an ECG-timed diagnostic."""

import argparse
import json
from functools import partial
from itertools import pairwise
from pathlib import Path

import numpy as np
from benchmark_polar_correlation import load_trials
from benchmark_polar_only import HZ, MAX_AGE, packet_grid, spans
from benchmark_volitional_feedback import ROOT, pilot_inputs
from benchmark_volitional_transfer import evaluate_receivers, portable_features
from polar_signal_processing import trailing_mean
from reconstruct_pilot_feedback import PACKET_SAMPLES, correct_clock, read_clock_offsets
from scipy.ndimage import maximum_filter1d, median_filter
from scipy.signal import butter, find_peaks, sosfilt, sosfiltfilt
from threadpoolctl import threadpool_limits


def beat_candidates(energy, rate):
    """Confirm a local maximum after a fixed lookahead, then enforce a dead time."""
    look = round(0.14 * rate)
    history = 2 * round(1.6 * rate) + 1
    floor = median_filter(energy, size=history, origin=history // 2, mode="nearest")
    strongest = maximum_filter1d(energy, size=2 * look + 1)
    peaks = 1 + np.flatnonzero(
        (energy[1:-1] > energy[:-2]) & (energy[1:-1] >= energy[2:])
    )
    ready = peaks[
        (peaks + look < len(energy))
        & (energy[peaks] == strongest[peaks])
        & (energy[peaks] > 1.4 * floor[peaks])
    ]
    accepted = []
    for index in ready:
        if not accepted or index - accepted[-1] >= 0.43 * rate:
            accepted.append(index)
    return np.asarray(accepted, dtype=int)


def beat_windows(stamps, raw, rate, markers=None, *, signed=False):
    packet = stamps[PACKET_SAMPLES - 1 :: PACKET_SAMPLES]
    boundaries = np.r_[
        0, (np.flatnonzero(np.diff(packet) > MAX_AGE) + 1) * PACKET_SAMPLES, len(raw)
    ]
    bp = butter(2, (7, 30), btype="bandpass", fs=rate, output="sos")
    edges = np.rint(np.array([-0.16, -0.06, 0.04, 0.14]) * rate).astype(int)
    window_start, window_stop = edges[0], edges[-1]
    feature_count = 3 * (window_stop - window_start) if signed else 9
    ready, descriptors, observations = [], [], []
    for start, stop in pairwise(boundaries):
        x = raw[start:stop]
        # Initialize at the first sample's steady baseline, including gravity.
        motion = sosfilt(bp, x - x[:1], axis=0)
        energy = np.sqrt(trailing_mean((motion**2).sum(axis=1), round(0.09 * rate)))
        if markers is None:
            peaks = beat_candidates(energy, rate)
        else:
            native = np.maximum.accumulate(stamps[start:stop])
            local = markers[(markers >= native[0]) & (markers <= native[-1])]
            peaks = np.unique(np.searchsorted(native, local))
        peaks = peaks[(peaks + window_start >= 0) & (peaks + window_stop < len(x))]
        observations.extend(stamps[start + peaks])
        available = (start + peaks + window_stop) // PACKET_SAMPLES
        ready.extend(packet[available])
        if signed:
            samples = motion[peaks[:, None] + np.arange(window_start, window_stop)]
            descriptors.extend(samples.reshape(len(peaks), feature_count))
        else:
            descriptors.extend(
                np.column_stack(
                    [
                        np.log1p(
                            np.mean(
                                motion[peaks[:, None] + np.arange(left, right)] ** 2, axis=1
                            )
                        )
                        for left, right in pairwise(edges)
                    ]
                )
            )
    return (
        np.asarray(observations),
        np.asarray(ready),
        np.asarray(descriptors).reshape(-1, feature_count),
    )


def grid_beats(packet, available, values, time):
    """Hold the last completed beat, then smooth over a finite trailing second."""
    _, fresh, _ = packet_grid(packet, np.zeros((len(packet), 1)), time)
    grid = np.zeros((len(time), values.shape[1]))
    for segment in spans(fresh):
        local_time = time[segment]
        first_packet = packet[np.searchsorted(packet, local_time[0], side="right") - 1]
        start = np.searchsorted(available, first_packet, side="left")
        previous = np.searchsorted(available, local_time, side="right") - 1
        seen = previous >= start
        if seen.any():
            observed = values[previous[seen]]
            grid[segment][seen] = trailing_mean(observed, HZ)
    return grid


def relative_beat_power(descriptors):
    """Keep the distribution within each axis and remove overall log power."""
    windows = descriptors.reshape(-1, 3, 3)
    return (windows - windows.mean(axis=1, keepdims=True)).reshape(-1, 9)


def acceleration_beat_grid(stamps, raw, rate, time, *, relative=False):
    _, available, descriptors = beat_windows(stamps, raw, rate)
    if relative:
        descriptors = relative_beat_power(descriptors)
    return grid_beats(
        stamps[PACKET_SAMPLES - 1 :: PACKET_SAMPLES], available, descriptors, time
    )


def ecg_beats(directory):
    metadata = json.loads((directory / "metadata.json").read_bytes())
    stream = next(s for s in metadata["streams"] if s["header"]["type"][0] == "ECG")
    header = stream["header"]
    t, ecg = np.loadtxt(directory / stream["csv"], delimiter=",", skiprows=1).T
    rate = float(header["nominal_srate"][0])
    t = correct_clock(t, read_clock_offsets(directory)[header["stream_id"]])
    filtered = sosfiltfilt(
        butter(2, (6, 25), btype="bandpass", fs=rate, output="sos"), ecg
    )
    threshold = np.quantile(filtered, 0.99)
    peaks = find_peaks(
        filtered,
        distance=round(rate * 0.35),
        prominence=threshold * 0.6,
        height=threshold * 0.6,
    )[0]
    return t[peaks]


def nearest_match(observed, reference, tolerance=0.16):
    if not len(reference):
        return 0
    right = np.clip(np.searchsorted(reference, observed), 1, len(reference) - 1)
    left = right - 1
    nearest = np.where(
        np.abs(reference[left] - observed) <= np.abs(reference[right] - observed),
        left,
        right,
    )
    close = np.abs(reference[nearest] - observed) <= tolerance
    return np.unique(nearest[close]).size


def report(data, replay):
    trials = load_trials(replay)
    tilt, detected, relative, labeled, matching = {}, {}, {}, {}, {}
    for inputs, scored in pilot_inputs(data, trials, with_raw=True):
        packet, _, _, windows, time, directory, acceleration = inputs
        wearer = scored[0][0].pilot
        observed_trials = [t for t, _ in scored]
        actual, available, values = beat_windows(*acceleration)
        ecg = np.sort(ecg_beats(directory))
        start = windows[0][-2]
        calibration = actual[(actual >= start) & (actual < start + 20)]
        offsets = np.arange(-12, 21) / 100
        shift = float(
            max(
                offsets,
                key=lambda offset: nearest_match(calibration, ecg + offset, 0.10),
            )
        )
        _, labeled_times, labeled_values = beat_windows(
            *acceleration, markers=ecg + shift
        )
        reference = ecg + shift
        instances = []
        for trial, indices in scored:
            if trial.repeat < 5:
                continue
            left, right = time[indices[[0, -1]]]
            picks = actual[(actual >= left) & (actual <= right)]
            labels = reference[(reference >= left) & (reference <= right)]
            instances.append((len(picks), len(labels), nearest_match(picks, labels)))
        guesses, beats, common = np.sum(instances, axis=0)
        matching[wearer] = {
            "setup_clock_shift_s": shift,
            "accelerometer_detections": int(guesses),
            "ecg_detections": int(beats),
            "matched": int(common),
            "precision": float(common / max(1, guesses)),
            "recall": float(common / max(1, beats)),
        }
        tilt[wearer] = (
            observed_trials,
            portable_features(inputs[:5], scored, fixed_center=True),
        )
        for bank, emissions, features in (
            (detected, available, values),
            (relative, available, relative_beat_power(values)),
            (labeled, labeled_times, labeled_values),
        ):
            grid = grid_beats(packet, emissions, features, time)
            bank[wearer] = (
                observed_trials,
                portable_features(
                    inputs[:5], scored, fixed_center=True, vibration=grid
                ),
            )
    return {
        "beat_match_on_reserved_trials": matching,
        "tilt_only": evaluate_receivers(tilt),
        "accelerometer_only_beat_windows": evaluate_receivers(
            detected, without_vibration=tilt, disturbance_grid=acceleration_beat_grid
        ),
        "accelerometer_only_relative_beat_power": evaluate_receivers(
            relative,
            without_vibration=tilt,
            disturbance_grid=partial(acceleration_beat_grid, relative=True),
        ),
        "ecg_timed_diagnostic": evaluate_receivers(
            labeled, without_vibration=tilt, include_hold_check=False
        ),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
