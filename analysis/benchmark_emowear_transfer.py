# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib==3.10.8", "numpy==2.4.2", "pandas==3.0.1", "scipy==1.17.1", "scikit-learn==1.8.0"]
# ///
"""Transfer frozen acceleration readouts to EmoWear BioHarness chest recordings."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_polar_history_forecast import (
    adjust,
    causal_history,
    polar_forecast_targets,
    select,
)
from benchmark_polar_only import packet_grid, spans
from benchmark_stillness_transfer import score_window
from benchmark_tilt_axis import calibration_axis
from polar_repeat_setup import HZ, unit
from polar_signal_processing import ema
from scipy.signal import butter, sosfiltfilt
from threadpoolctl import threadpool_limits

METHODS = (
    "fixed housing axis",
    "setup tilt PCA",
    "setup motion-penalized tilt",
    "simulated H10 packets",
    "Polar-only packet lead",
    "offline narrow band",
)
GROUPS = ("later baseline", "seated clips", "walk intervals")
OUTCOMES = (
    "r",
    "phase_locking",
    "rise_gain",
    "fall_gain",
    "peak_mae",
    "trough_mae",
    "breath_depth_rank_r",
    "level_rmse",
    "centered_level_rmse",
    "abs_center_error",
    "abs_reference_shift_from_setup",
    "abs_output_shift_from_setup",
)
SOURCE_HZ = 100
SETUP_S = 60
PACKET_LENGTH = 36
AVERAGE_SAMPLES = 12
QUIET_TICKS = 4 * HZ
QUIET_LIMIT = 0.10
MAX_TRAINING_ID = 12


def load_channel(folder, name, columns, rate):
    raw = pd.read_csv(folder / name, usecols=("timestamp", *columns))
    data = raw.loc[:, ["timestamp", *columns]].to_numpy(dtype=float)
    if not np.isfinite(data).all() or np.any(np.diff(data[:, 0]) <= 0):
        raise ValueError(f"Invalid native clock or samples in {folder.name}/{name}")
    if not np.isclose(np.median(np.diff(data[:, 0])), 1 / rate, atol=1e-5, rtol=0):
        raise ValueError(f"Unexpected native rate in {folder.name}/{name}")
    return data[:, 0], data[:, 1:]


def native_projection(samples, xyz, clock):
    """Use packet values only after their final sample is available."""
    grid, fresh, _ = packet_grid(samples, xyz, clock, max_age=0.50)
    return np.where(fresh[:, None], grid, np.nan)


def release_packets(stamps, xyz):
    """Emulate 36-sample H10 releases from contiguous 100 Hz windows."""
    count = len(stamps) // PACKET_LENGTH * PACKET_LENGTH
    time = stamps[:count].reshape(-1, PACKET_LENGTH)
    xyz = xyz[:count].reshape(-1, PACKET_LENGTH, 3)
    keep = np.isclose(np.diff(time, axis=1), 1 / SOURCE_HZ, atol=1e-4, rtol=0).all(
        axis=1
    )
    return time[keep, -1], xyz[keep, -AVERAGE_SAMPLES:].mean(axis=1)


def trailing_mean(stamps, xyz, clock):
    before = np.searchsorted(stamps, clock - AVERAGE_SAMPLES / SOURCE_HZ, side="right")
    now = np.searchsorted(stamps, clock, side="right")
    count = now - before
    good = (count >= AVERAGE_SAMPLES - 1) & (
        clock - stamps[np.maximum(now - 1, 0)] <= 0.025
    )
    integral = np.vstack((np.zeros((1, 3)), np.cumsum(xyz, axis=0)))
    return np.divide(
        integral[now] - integral[before],
        count[:, None],
        out=np.full((len(clock), 3), np.nan),
        where=good[:, None],
    )


def smooth_direction(xyz):
    result = np.full_like(xyz, np.nan)
    for segment in spans(np.isfinite(xyz).all(axis=1)):
        result[segment] = unit(ema(xyz[segment], 0.12))
    return result


def score_reference(stamps, reference, clock):
    take = np.searchsorted(stamps, clock, side="left")
    left = np.maximum(0, take - 1)
    right = np.minimum(take, len(stamps) - 1)
    result = np.interp(clock, stamps, reference, left=np.nan, right=np.nan)
    result[stamps[right] - stamps[left] > 0.12] = np.nan
    return result


def scale_levels(values, setup):
    low, middle, high = np.quantile(setup, [0.05, 0.50, 0.95], axis=0)
    width = high - low
    if np.any(~np.isfinite(width) | (width <= 0)):
        raise ValueError("Setup needs a finite nonzero span")
    return 0.5 + (values - middle) / width


def read_record(folder, missing):
    markers = pd.read_csv(folder / "markers-unique.csv").iloc[0]
    clips = pd.read_csv(folder / "markers-phase2.csv")
    code = int(folder.name[:2])
    skipped = missing.get(code, set())
    clips = clips.loc[~clips["seq"].isin(skipped)]
    start = float(markers.baselineB)
    end = max(float(markers.baselineE), float(clips.walkE.max()))
    if not (
        np.isfinite(start) and np.isfinite(end) and markers.baselineE >= start + 80
    ):
        return None
    clock = start + np.arange(round((end - start) * HZ) + 1) / HZ
    setup = slice(0, SETUP_S * HZ)
    samples, accel = load_channel(
        folder, "signals-bh3-acc.csv", ("x", "y", "z"), SOURCE_HZ
    )
    belt_time, belt = load_channel(folder, "signals-bh3-rsp.csv", ("value",), 25)
    fast = smooth_direction(trailing_mean(samples, accel, clock))
    packet_time, packets = release_packets(samples, accel)
    packet = smooth_direction(native_projection(packet_time, packets, clock))
    reference = score_reference(belt_time, belt[:, 0], clock)
    if not np.isfinite(
        np.column_stack((reference[setup], fast[setup], packet[setup]))
    ).all():
        return None
    if np.ptp(reference[setup]) == 0:
        return None
    groups = {
        GROUPS[0]: [(start + SETUP_S + 2, float(markers.baselineE) - 2)],
        GROUPS[1]: [
            (a + 2, b - 2) for a, b in zip(clips.vidB, clips.postB, strict=True)
        ],
        GROUPS[2]: [
            (a + 2, b - 2) for a, b in zip(clips.walkB, clips.walkE, strict=True)
        ],
    }
    return code, clock, setup, reference, fast, packet, groups


def choose_population_axis(records):
    votes = []
    for _, _, setup, belt, accel, _, _ in records:
        a = accel[setup] - np.mean(accel[setup], axis=0)
        b = belt[setup] - np.mean(belt[setup])
        votes.append(a.T @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    return unit(np.sum(votes, axis=0))


def estimates(fast, packet, setup, shared):
    fit = fast[setup]
    pca = calibration_axis(fit, None)
    motion = calibration_axis(fit, 0.10)
    pca, motion = [axis if axis @ shared >= 0 else -axis for axis in (pca, motion)]
    primary = fast @ pca
    offline = np.full_like(primary, np.nan)
    sos = butter(2, (0.15, 0.35), btype="bandpass", fs=HZ, output="sos")
    for segment in spans(np.isfinite(primary)):
        if segment.stop - segment.start > 30:
            offline[segment] = sosfiltfilt(sos, primary[segment])
    wave = np.column_stack(
        (fast @ shared, primary, fast @ motion, packet @ pca, offline)
    )
    wave = scale_levels(wave, wave[setup])
    lead = packet_forecast(packet, fit, wave[:, 3], setup, pca)
    return np.column_stack((wave[:, :4], lead, wave[:, 4]))


def packet_forecast(packet, setup_rows, direct, setup, primary_axis):
    """Use the preceding two seconds and train the lead on setup acceleration alone."""
    gravity = unit(np.mean(setup_rows, axis=0))
    sideways = packet @ unit(np.cross(gravity, primary_axis))
    auxiliaries = np.column_stack((sideways, packet @ gravity))
    signals = np.column_stack((direct, scale_levels(auxiliaries, auxiliaries[setup])))
    design = {
        gate: causal_history(signals, 2, gate) for gate in ("spread", "net change")
    }
    cut = setup.start + 40 * HZ
    options = (
        (
            lead,
            polar_forecast_targets(slice(setup.start, cut), direct, 2, lead),
            polar_forecast_targets(slice(cut, setup.stop), direct, 2, lead),
        )
        for lead in (3, 6)
    )
    learned, params = select(design, options)
    result = adjust(direct, design[params["motion_limit"]], learned)
    result[setup] = direct[setup]
    return result


def score_group(clock, belt, bank, periods, *, methods=METHODS):
    scores, eligible, quiet = [], 0, []
    for start, end in periods:
        use = (clock >= start) & (clock < end)
        if use.sum() < 12 * HZ:
            continue
        eligible += 1
        y, x = belt[use], bank[use]
        if not (np.isfinite(y).all() and np.isfinite(x).all()):
            continue
        if np.ptp(y) >= 0.05:
            row = score_window(y, x)
            error = x - y[:, None]
            reference_shift = abs(np.mean(y) - 0.5)
            for entry, readout, per_tick in zip(row, x.T, error.T, strict=True):
                entry["level_rmse"] = np.sqrt(np.mean(per_tick**2))
                entry["centered_level_rmse"] = per_tick.std()
                entry["abs_center_error"] = abs(per_tick.mean())
                entry["abs_reference_shift_from_setup"] = reference_shift
                entry["abs_output_shift_from_setup"] = abs(np.mean(readout) - 0.5)
            scores.append(
                np.asarray([[entry[k] for k in OUTCOMES] for entry in row], dtype=float)
            )
        count = len(y) // QUIET_TICKS
        target = y[: count * QUIET_TICKS].reshape(-1, QUIET_TICKS)
        wave = x[: count * QUIET_TICKS].reshape(-1, QUIET_TICKS, len(methods))
        stable = (
            np.ptp(np.quantile(target, [0.05, 0.95], axis=1), axis=0) <= QUIET_LIMIT
        )
        if np.any(stable):
            width = np.ptp(np.quantile(wave[stable], [0.05, 0.95], axis=1), axis=0)
            error = np.mean(abs(wave[stable] - target[stable, :, None]), axis=1)
            quiet.extend((error <= QUIET_LIMIT) & (width <= QUIET_LIMIT))
    result = np.array(scores).reshape(-1, len(methods), len(OUTCOMES))
    return result, eligible, np.array(quiet, dtype=bool).reshape(-1, len(methods))


def median_or_none(values):
    good = values[np.isfinite(values)]
    return float(np.median(good)) if len(good) else None


def summarize_rows(by_person, *, methods=METHODS):
    scores = [value for value, _, _ in by_person if len(value)]
    all_scores = np.concatenate(scores, axis=0)
    quiet = np.concatenate([a for _, _, a in by_person], axis=0)
    measures = {}
    for m, method in enumerate(methods):
        measures[method] = {
            k: median_or_none(
                np.array([median_or_none(v[:, m, i]) for v in scores], dtype=float)
            )
            for i, k in enumerate(OUTCOMES)
        }
        correlations = all_scores[:, m, OUTCOMES.index("r")]
        measures[method].update(
            median_abs_r=median_or_none(
                np.array([median_or_none(abs(v[:, m, 0])) for v in scores], dtype=float)
            ),
            intervals_reaching_0_90=int(np.sum(correlations >= 0.90)),
            intervals_reaching_0_90_with_sign_free=int(
                np.sum(abs(correlations) >= 0.90)
            ),
            quiet_passes=int(quiet[:, m].sum()),
        )
    return {
        "wearers_scored": len(scores),
        "eligible_intervals": sum(n for _, n, _ in by_person),
        "intervals_scored": len(all_scores),
        "quiet_windows": len(quiet),
        "methods": measures,
    }


def simulated_holds():
    angle = np.repeat([-0.16, -0.15, 0.16, 0.15], 4 * SOURCE_HZ)
    xyz = np.column_stack((np.sin(angle), np.zeros_like(angle), np.cos(angle)))
    timestamp = np.arange(len(angle)) / SOURCE_HZ
    clock = np.arange(len(angle) // (SOURCE_HZ // HZ)) / HZ
    stamps, values = release_packets(timestamp, xyz)
    measurements = (
        trailing_mean(timestamp, xyz, clock),
        native_projection(stamps, values, clock),
    )
    setup = np.sin(np.linspace(-0.08, 0.08, 101))
    levels = scale_levels(np.sin(angle[:: SOURCE_HZ // HZ]), setup).reshape(4, -1)[:, 0]
    report = {}
    for name, data in zip(("native", "packetized"), measurements, strict=True):
        output = scale_levels(smooth_direction(data)[:, 0], setup).reshape(4, -1)
        settled = output[:, HZ:]
        report[name] = {
            "max_error_after_1_s": float(np.max(abs(settled - levels[:, None]))),
            "settled_levels": output[:, -1].tolist(),
        }
    return report


def load_records(folder, *, codes=None):
    meta = pd.read_csv(folder / "meta.csv")
    bad = meta[meta["Zephyr BioHarness 3"] == "missing"]
    missing = {int(code): set(rows.Sequence) for code, rows in bad.groupby("Code")}
    participants = sorted(
        p
        for p in folder.iterdir()
        if p.is_dir()
        and (p / "signals-bh3-acc.csv").is_file()
        and (codes is None or (p.name[:2].isdigit() and int(p.name[:2]) in codes))
    )
    records, unavailable = [], []
    for person in participants:
        record = read_record(person, missing)
        if record is None:
            unavailable.append(person.name.split("-")[0])
        else:
            records.append(record)
    return records, unavailable


def report(folder):
    records, unavailable = load_records(folder)
    developed = [record for record in records if record[0] <= MAX_TRAINING_ID]
    withheld = [record for record in records if record[0] > MAX_TRAINING_ID]
    if not developed or not withheld:
        raise ValueError("Need separate development and reserved wearers")
    shared = choose_population_axis(developed)
    scored = {name: [] for name in GROUPS}
    for _, clock, setup, reference, fast, packet, periods in withheld:
        bank = estimates(fast, packet, setup, shared)
        belt = scale_levels(reference, reference[setup])
        for name in GROUPS:
            scored[name].append(score_group(clock, belt, bank, periods[name]))
    return {
        "recordings_found": len(records) + len(unavailable),
        "unavailable_setup": unavailable,
        "development_wearers": len(developed),
        "reserved_wearers": len(withheld),
        "shared_device_direction": shared.tolist(),
        "simulation": simulated_holds(),
        "groups": {key: summarize_rows(value) for key, value in scored.items()},
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "data", type=Path, help="EmoWear csv directory plus the released meta.csv"
    )
    with threadpool_limits(1):
        print(json.dumps(report(cli.parse_args().data), indent=2, allow_nan=False))
