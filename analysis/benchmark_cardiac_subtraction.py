# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Measure whether beat-linked acceleration contaminates the Polar level readout."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import (
    BASE,
    choose,
    read_pilots,
    summarize,
    uncued_pace,
)
from benchmark_packet_latency import phase_components
from benchmark_volitional_beats import beat_candidates, ecg_beats, nearest_match
from polar_repeat_setup import MAX_AGE
from polar_signal_processing import trailing_mean
from reconstruct_pilot_feedback import PACKET_SAMPLES, ROOT
from scipy.signal import butter, sosfilt
from threadpoolctl import threadpool_limits

RATE = 100
CONFIRM = 14
TAIL = 12
OFFSETS = np.arange(-16, 17)
ACC = "causal acceleration-timed subtraction"
LP = "native 1.2 Hz low-pass"
ADAPT = "causal packet-fitted subtraction"
LATE = "acceleration-timed subtraction with hindsight"
ECG = "ECG-timed subtraction with hindsight"
NAMES = (BASE, ACC, LP, ADAPT, LATE, ECG)


def detrend_windows(rows, starts):
    """Measure deviations from a line through the means of the first and last four samples."""
    data = rows[starts[:, None] + OFFSETS]
    left = data[:, :4].mean(axis=1)
    right = data[:, -4:].mean(axis=1)
    fraction = (np.arange(len(OFFSETS)) - 1.5) / (len(OFFSETS) - 4)
    return data - left[:, None] - fraction[None, :, None] * (right - left)[:, None]


def pulse_template(rows, peaks):
    """Use a frozen, tapered template with zero area across the complete window."""
    median = np.median(detrend_windows(rows, peaks), axis=0)
    taper = np.hanning(len(OFFSETS))
    center = (taper @ median) / taper.sum()
    return taper[:, None] * (median - center)


def subtract(rows, peaks, template, run_start, run_end, *, confirmation):
    """Correct a sample at its own packet release, with no revision of earlier packets."""
    target = peaks[:, None] + OFFSETS
    ready = (
        target // PACKET_SAMPLES >= (peaks[:, None] + confirmation) // PACKET_SAMPLES
    )
    allowed = (target >= run_start) & (target < run_end)
    if confirmation >= 0:
        allowed &= ready
    projected = np.broadcast_to(template, (*target.shape, 3))
    out = rows.copy()
    np.add.at(out, target[allowed], -projected[allowed])
    return out


def packets(rows):
    return rows.reshape(-1, PACKET_SAMPLES, 3)[:, -TAIL:].mean(axis=1) / 1000


def fit_packet_pulse(raw, fixed):
    """Fit the available beat's amplitude without attributing smooth local motion to it."""
    template = (raw - fixed).reshape(-1, PACKET_SAMPLES, 3)
    samples = raw.reshape(-1, PACKET_SAMPLES, 3)
    time = np.linspace(-1, 1, PACKET_SAMPLES)
    basis, _ = np.linalg.qr(np.column_stack((np.ones(PACKET_SAMPLES), time, time**2)))
    design = template - basis @ (basis.T @ template)
    # The design has zero response to a constant, linear, or quadratic
    # packet trajectory. The bound is on the pulse multiplier only.
    strength = np.sum(design * (samples - samples[:, :1]), axis=(1, 2))
    power = np.sum(design**2, axis=(1, 2))
    amplitude = np.clip(strength / np.maximum(power, 1.0), 0.0, 2.0)
    return raw - (amplitude[:, None, None] * template).reshape(raw.shape)


def candidate_xyz(stamps, raw, rate, rest, ecg):
    """Estimate templates from the first 90 seconds of marked rest and check later rest."""
    if rate != RATE or raw.shape != (len(stamps), 3) or len(raw) % PACKET_SAMPLES:
        raise ValueError("Expected complete native 100 Hz Polar packets")
    release = stamps[PACKET_SAMPLES - 1 :: PACKET_SAMPLES]
    edges = np.r_[
        0, (1 + np.flatnonzero(np.diff(release) > MAX_AGE)) * PACKET_SAMPLES, len(raw)
    ]
    bp = butter(2, (7, 30), btype="bandpass", fs=rate, output="sos")
    low = butter(1, 1.2, fs=rate, output="sos")
    fit_start = rest[0] + 10
    fit_end = fit_start + 90
    check_start = fit_end + 10
    if rest[1] < check_start + 30:
        raise ValueError("Expected the pilot's marked three-minute rest")
    p_start, p_end, accel = [], [], []
    smoothed = np.empty_like(raw)
    for start, end in pairwise(edges):
        x = raw[start:end]
        offset = x - x[:1]
        activity = sosfilt(bp, offset, axis=0)
        energy = np.sqrt(trailing_mean((activity**2).sum(axis=1), 9))
        observed = start + beat_candidates(energy, rate)
        accel.extend(observed)
        p_start.extend(np.repeat(start, len(observed)))
        p_end.extend(np.repeat(end, len(observed)))
        smoothed[start:end] = x[:1] + sosfilt(low, offset, axis=0)
    accel = np.asarray(accel, dtype=int)
    astart, aend = np.asarray(p_start), np.asarray(p_end)
    fit_accel = (stamps[accel] >= fit_start) & (stamps[accel] < fit_end)
    shift = max(
        np.arange(-16, 26) / rate,
        key=lambda lag: nearest_match(
            stamps[accel[fit_accel]], ecg + lag, tolerance=0.075
        ),
    )
    ecg_peaks, e_start, e_end = [], [], []
    for start, end in pairwise(edges):
        clock = np.maximum.accumulate(stamps[start:end])
        marks = ecg + shift
        inside = marks[(marks >= clock[0]) & (marks <= clock[-1])]
        local = np.unique(np.searchsorted(clock, inside))
        ecg_peaks.extend(start + local)
        e_start.extend(np.repeat(start, len(local)))
        e_end.extend(np.repeat(end, len(local)))
    cardiac = np.asarray(ecg_peaks, dtype=int)
    estart, eend = np.asarray(e_start), np.asarray(e_end)

    def selected(peak, starts, ends, first, last):
        keep = (stamps[peak] >= first) & (stamps[peak] < last)
        keep &= (peak - starts >= -OFFSETS[0]) & (ends - peak > OFFSETS[-1])
        return peak[keep]

    training = selected(accel, astart, aend, fit_start, fit_end)
    paired_training = selected(cardiac, estart, eend, fit_start, fit_end)
    verification = selected(cardiac, estart, eend, check_start, rest[1])
    if min(map(len, (training, paired_training, verification))) < 20:
        raise ValueError("Need at least 20 beats in each setup and verification group")
    accel_pattern, ecg_pattern = (
        pulse_template(raw, peak) for peak in (training, paired_training)
    )

    # Subtract only after both templates are fully known. There is no refitting
    # during tracking and no change to the original tracker setup geometry.
    ap, ep = stamps[accel] >= rest[1], stamps[cardiac] >= rest[1]
    candidates = {
        BASE: raw,
        ACC: subtract(
            raw,
            accel[ap],
            accel_pattern,
            astart[ap, None],
            aend[ap, None],
            confirmation=CONFIRM,
        ),
        LP: smoothed,
        LATE: subtract(
            raw,
            accel[ap],
            accel_pattern,
            astart[ap, None],
            aend[ap, None],
            confirmation=-1,
        ),
        ECG: subtract(
            raw,
            cardiac[ep],
            ecg_pattern,
            estart[ep, None],
            eend[ep, None],
            confirmation=-1,
        ),
    }
    candidates[ADAPT] = fit_packet_pulse(raw, candidates[ACC])

    # Repeat the frozen correction in the unused end of the setup rest,
    # where only the two independent sets of triggers are used for scoring.
    av, ev = stamps[accel] >= check_start, stamps[cardiac] >= check_start
    check = {
        BASE: raw,
        ACC: subtract(
            raw,
            accel[av],
            accel_pattern,
            astart[av, None],
            aend[av, None],
            confirmation=CONFIRM,
        ),
        LATE: subtract(
            raw,
            accel[av],
            accel_pattern,
            astart[av, None],
            aend[av, None],
            confirmation=-1,
        ),
        ECG: subtract(
            raw,
            cardiac[ev],
            ecg_pattern,
            estart[ev, None],
            eend[ev, None],
            confirmation=-1,
        ),
    }
    check[ADAPT] = fit_packet_pulse(raw, check[ACC])
    return {name: packets(candidates[name]) for name in NAMES}, {
        "ecg_shift_s": float(shift),
        "accel_training_beats": len(training),
        "ecg_training_beats": len(paired_training),
        "ecg_verification_beats": len(verification),
        "beat_locked_xyz_rms_mg_in_later_rest": {
            name: float(np.sqrt(np.mean(pulse_template(rows, verification) ** 2)))
            for name, rows in check.items()
        },
    }


def simulation():
    """Place exact beat templates on known levels, at both early and late packet phases."""
    n = 20 * PACKET_SAMPLES
    time = np.arange(n) / RATE
    level = np.interp(time, (0, 1, 1.5, 5.5, 6, 8), (0, 0, 40, 40, -15, -15))
    true = np.column_stack((level, np.zeros(n), np.ones(n) * 1000))
    template = np.column_stack(
        (
            18 * np.hanning(len(OFFSETS)) * np.sin(OFFSETS * 0.7),
            np.zeros((len(OFFSETS), 2)),
        )
    )
    peaks = np.array([59, 145, 215, 260, 343, 461, 503, 583, 695])
    noisy = subtract(true, peaks, -template, 0, n, confirmation=-1)
    live = subtract(noisy, peaks, template, 0, n, confirmation=CONFIRM)
    adapted = fit_packet_pulse(noisy, live)
    old = subtract(noisy, peaks, template, 0, n, confirmation=-1)
    return {
        name: {
            "tail_mean_rmse_mg": float(
                1000
                * np.sqrt(np.mean((packets(rows)[:, 0] - packets(true)[:, 0]) ** 2))
            ),
            "high_plateau_max_error_mg": float(
                1000 * np.max(abs(packets(rows)[5:15, 0] - 0.040))
            ),
        }
        for name, rows in ((BASE, noisy), (ACC, live), (ADAPT, adapted), (LATE, old))
    }


def report(data, replay):
    paths = sorted(data.glob("*/metadata.json"))
    diagnostics = []

    def build(streams, timeline, parent, tracker, settings):
        ecg = np.sort(ecg_beats(paths[len(diagnostics)].parent))
        bank, details = candidate_xyz(
            *streams["Accelerometer"], timeline.periods["pre_baseline"], ecg
        )
        diagnostics.append(details)
        np.testing.assert_allclose(bank[BASE], timeline.xyz, atol=1e-12, rtol=0)
        rows = []
        valid = np.isfinite(parent)
        for xyz in bank.values():
            height, history = phase_components(
                tracker, timeline.packet, xyz, timeline.clock
            )
            rows.append(
                np.where(
                    valid,
                    settings["gain"] * (height + history @ tracker.pause_taps),
                    np.nan,
                )
            )
        np.testing.assert_allclose(
            rows[0][valid], settings["gain"] * parent[valid], atol=1e-10, rtol=0
        )
        return np.column_stack(rows)

    pilots = read_pilots(data, replay, build, chronological=True)
    earlier, _ = summarize(pilots, development=True, names=NAMES)
    later, rests = summarize(pilots, development=False, names=NAMES)
    selected, eligible = choose(earlier, names=NAMES[:4])
    for i, name in enumerate(NAMES):
        later[name]["uncued_pace"] = uncued_pace(rests, i)
    return {
        "earlier": earlier,
        "selected_causal": selected,
        "eligible_causal": eligible,
        "later": later,
        "rest_checks": diagnostics,
        "simulation": simulation(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
