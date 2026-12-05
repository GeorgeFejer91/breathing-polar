# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Fit blind static Polar directions in the first minute of rest and score them against Vernier."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from benchmark_pilot_baselines import measure, prepare_baselines, score_reserved
from benchmark_polar_correlation import load_trials
from benchmark_polar_only import packet_grid, spans, unit
from benchmark_tilt_axis import calibration_axis, fixed_readout
from benchmark_volitional_feedback import NEGATIVE_X, ROOT
from polar_signal_processing import HZ, ema
from reconstruct_pilot_feedback import read_recording
from scipy.linalg import eigh, null_space
from scipy.signal import butter, periodogram, sosfiltfilt
from threadpoolctl import threadpool_limits

LAGS = (3, 6, 10, 15, 25, 40)  # 10 Hz ticks, fit once on the completed 60 s setup.
BAND_HZ = (0.06, 0.55)
SMOOTH_S = 0.2
SETUP_S = 60


def joint_rotation(covariances):
    """Orthogonal Jacobi joint diagonalization of real symmetric covariance matrices."""
    rotated = np.array(covariances, dtype=float, copy=True)
    n = rotated.shape[1]
    transform = np.eye(n)
    for _ in range(50):
        largest_step = 0.0
        for i, j in combinations(range(n), 2):
            # Off-diagonal after rotation = row @ [cos(2 angle), sin(2 angle)].
            rows = np.column_stack(
                (rotated[:, i, j], (rotated[:, j, j] - rotated[:, i, i]) / 2)
            )
            _, vectors = np.linalg.eigh(rows.T @ rows)
            direction = vectors[:, 0]
            if direction[0] < 0:
                direction = -direction
            angle = np.arctan2(direction[1], direction[0]) / 2
            largest_step = max(largest_step, abs(angle))
            c, s = np.cos(angle), np.sin(angle)
            step = np.eye(n)
            step[np.ix_([i, j], [i, j])] = [[c, -s], [s, c]]
            rotated = step.T @ rotated @ step
            transform = transform @ step
        if largest_step < 1e-10:
            break
    else:
        raise ValueError("Lagged covariances failed to converge to a stable rotation")
    return transform


def sobi_axis(samples):
    """Pick a source using only setup ACC and its share of total power in the breathing band.

    Whitening and lagged covariance separation adapt Belouchrani et al. (1997),
    https://doi.org/10.1109/78.554307. Band choice, lags, source selection and gain
    are fixed study settings. Filters in this fit never act on the live output.
    """
    samples = np.asarray(samples, dtype=float)
    if samples.ndim != 2 or len(samples) <= max(LAGS) or not np.isfinite(samples).all():
        raise ValueError("SOBI setup requires a continuous multichannel interval")
    centered = samples - samples.mean(axis=0)
    values, vectors = np.linalg.eigh(centered.T @ centered / len(samples))
    if values[-1] < 1e-12:
        raise ValueError("Too little setup movement for a blind breathing axis")
    rank = values > values[-1] * 1e-8
    whiten = vectors[:, rank] / np.sqrt(values[rank])
    white = centered @ whiten
    covariances = []
    for delay in LAGS:
        covariance = white[delay:].T @ white[:-delay] / (len(white) - delay)
        covariances.append((covariance + covariance.T) / 2)
    axes = whiten @ joint_rotation(covariances)
    freq, power = periodogram(centered @ axes, fs=HZ, window="hann", axis=0)
    in_band = (freq >= BAND_HZ[0]) & (freq <= BAND_HZ[1])
    share = power[in_band].sum(axis=0) / power.sum(axis=0)
    selected = int(np.argmax(share))
    return unit(axes[:, selected]), {
        "selected": selected,
        "band_power_shares": share.tolist(),
    }


def spectral_setup_axes(samples):
    """Compare band power with band power relative to sway and faster motion."""
    windows = np.hanning(len(samples))
    spectrum = np.fft.rfft(samples * windows[:, None], axis=0)
    hz = np.fft.rfftfreq(len(samples), 1 / HZ)
    in_band = (hz >= BAND_HZ[0]) & (hz < BAND_HZ[1])
    breathing = spectrum[in_band]
    other = spectrum[(hz > 0) & ~in_band]
    signal = (breathing.conj().T @ breathing).real
    nuisance = (other.conj().T @ other).real
    ridge = max(np.trace(signal + nuisance) * 0.05, 1e-12)
    pca = np.linalg.eigh(signal)[1][:, -1]
    contrast = eigh(signal, nuisance + ridge * np.eye(samples.shape[1]))[1][:, -1]
    return pca, contrast


def blind_readouts(packet, xyz, range_setup, clock, baseline_start):
    """Return post-setup estimates using only ACC and two earlier setup intervals."""
    grid, valid, _ = packet_grid(packet, xyz, clock)
    training = (clock >= baseline_start) & (clock < baseline_start + SETUP_S)
    if training.sum() != SETUP_S * HZ or not valid[training].all():
        raise ValueError("The first baseline minute needs continuous Polar setup data")
    smooth = np.full_like(grid, np.nan)
    for span in spans(valid):
        smooth[span] = ema(grid[span], SMOOTH_S)
    setup = ema(range_setup, SMOOTH_S)
    waves, diagnostics = {}, {}
    for mode in ("tilt", "xyz"):
        signal, anchors = (
            (unit(smooth), unit(setup)) if mode == "tilt" else (smooth, setup)
        )
        rest = signal[training]
        if mode == "tilt":
            # Gravity orientation has two local tilt degrees of freedom.
            basis = null_space(unit(rest.mean(axis=0))[None, :])
            pca = calibration_axis(rest, None)
        else:
            basis = np.eye(3)
            band = butter(2, BAND_HZ, btype="bandpass", fs=HZ, output="sos")
            filtered = sosfiltfilt(band, rest, axis=0)
            _, vectors = np.linalg.eigh(np.cov(filtered.T))
            pca = vectors[:, -1]
        axis, diagnostics[mode] = sobi_axis(rest @ basis)
        candidates = [("sobi", basis @ axis), ("band_pca", pca)]
        if mode == "tilt":
            _, contrast = spectral_setup_axes((rest - rest.mean(axis=0)) @ basis)
            candidates.append(("band_to_sway", basis @ unit(contrast)))
        for name, direction in candidates:
            if direction @ NEGATIVE_X < 0:
                direction = -direction
            base = fixed_readout(signal, anchors, direction)
            for gain in (1.0, 1.4):
                waves[f"{name}_{mode}_{gain:g}"] = np.where(
                    clock >= baseline_start + SETUP_S, 0.5 + gain * (base - 0.5), np.nan
                )
    return waves, diagnostics


def analyze_pilot(streams, trials):
    timeline, reference = prepare_baselines(streams)
    clock = timeline.clock
    initial_start, initial_end = timeline.periods["pre_baseline"]
    post_start, post_end = timeline.periods["post_baseline"]
    if initial_start + SETUP_S >= initial_end:
        raise ValueError(
            "Polar range and blind baseline setup must precede scored trials"
        )
    waves, selectors = blind_readouts(
        timeline.packet, timeline.xyz, timeline.range_setup, clock, initial_start
    )
    matrix = np.column_stack(list(waves.values()))
    baselines = {}
    for name, begin, stop in (
        ("initial_after_60s", initial_start + SETUP_S, initial_end),
        ("final", post_start, post_end),
    ):
        active = (clock >= begin) & (clock < stop)
        info, scores = measure(reference[active], matrix[active])
        baselines[name] = {**info, "methods": dict(zip(waves, scores, strict=True))}
    indices = timeline.trial_indices(trials)
    estimates = {(t.pilot, t.number): matrix[indices[t.number]] for t in trials}
    return tuple(waves), selectors, baselines, estimates


def report(data, replay):
    trials = [t for t in load_trials(replay) if t.repeat in (5, 6)]
    folders = sorted(data.glob("*/metadata.json"))
    if len(folders) != 2 or len(trials) != 24:
        raise ValueError(
            "Expected the two original pilot exports and 24 reserved trials"
        )
    selectors, baselines, estimates = {}, {}, {}
    for pilot, file in enumerate(folders, 1):
        names, selectors[pilot], baselines[pilot], waves = analyze_pilot(
            read_recording(file.parent), [t for t in trials if t.pilot == pilot]
        )
        estimates.update(waves)
    absolute, difference = score_reserved(trials, estimates, names)
    return {
        "setup": selectors,
        "baselines": baselines,
        "paced": absolute,
        "repeat_differences": difference,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
