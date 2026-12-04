# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Screen causal fixed-scale Polar tilt waveforms against measured Vernier effort."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_feedback_agreement import score_block
from benchmark_polar_correlation import ROOT, balanced, load_trials
from benchmark_polar_only import (
    HZ,
    align_packets,
    packet_grid,
    setup_window,
    spans,
    unit,
)
from polar_signal_processing import ema
from reconstruct_pilot_feedback import parse_markers, read_recording
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from threadpoolctl import threadpool_limits

NEGATIVE_X = np.array([-1.0, 0.0, 0.0])
SMOOTHING = (0.0, 0.2, 0.5)
OUTCOMES = (
    "r",
    "plv",
    "peak_bias",
    "trough_bias",
    "range_ratio",
    "level_rmse",
    "upper_mae_at_vernier_peak",
    "lower_mae_at_vernier_trough",
    "depth_ratio_at_vernier_turns",
    "return_ratio_at_vernier_turns",
    "rise_direction_agreement",
    "fall_direction_agreement",
)


def project(xyz, axis, angular, gravity):
    direction = unit(xyz)
    if angular:
        return np.arctan2(direction @ axis, direction @ gravity)
    return direction @ axis


def level(values, low, high):
    """Keep the original midpoint and gain. Values beyond the setup range pass through."""
    return 0.5 + (values - (low + high) / 2) / max(0.002, 1.4 * (high - low))


def anchors(exhaled, inhaled):
    """Freeze a signed rotation plane from two Polar-only posture samples."""
    exhaled, inhaled = unit(np.asarray([exhaled, inhaled], dtype=float))
    center = unit(inhaled + exhaled)
    axis = unit(inhaled - exhaled)
    low, high = project(np.array([exhaled, inhaled]), axis, True, center)
    if high - low < 0.002:
        raise ValueError("The two Polar setup levels show too little rotation")
    return axis, center, low, high


def frozen_bank(packet, xyz, setup, windows, time):
    """Causal post-setup projections. The optional paced axis uses setup time alone."""
    grid, fresh, _ = packet_grid(packet, xyz, time)
    relative = time - windows[0][-2]
    paced = (relative >= 0) & (relative < 20) & fresh
    phase = np.sin(2 * np.pi * 0.1 * relative[paced])
    output = {}
    for seconds in SMOOTHING:
        setup_smoothed = {n: ema(samples, seconds) if seconds else samples for n, samples in setup.items()}
        filtered = np.empty_like(grid)
        filtered[:] = np.nan
        for segment in spans(fresh):
            value = grid[segment]
            filtered[segment] = ema(value, seconds) if seconds else value
        curve = unit(filtered[paced])
        paced_axis = (curve - curve.mean(axis=0)).T @ phase
        for named_setup, samples in setup_smoothed.items():
            calibrated = unit(samples)
            gravity = unit(calibrated.mean(axis=0))
            _, _, basis = np.linalg.svd(calibrated - calibrated.mean(axis=0), full_matrices=False)
            for name, direction in (("X", NEGATIVE_X), ("PCA", basis[0]), ("paced sign and axis", paced_axis)):
                # The paced axis inherits sign from the setup instruction. The others use the strap mount.
                if name != "paced sign and axis" and direction @ NEGATIVE_X < 0:
                    direction = -direction
                for angular in (False, True):
                    axis = unit(direction - (direction @ gravity) * gravity) if angular else unit(direction)
                    lo, hi = np.quantile(project(samples, axis, angular, gravity), [0.05, 0.95])
                    base = level(project(filtered, axis, angular, gravity), lo, hi)
                    for lead in (0.0, 0.4):
                        wave = base.copy()
                        if lead:
                            for segment in spans(fresh):
                                signal = base[segment]
                                back = signal[np.maximum(0, np.arange(len(signal)) - 4)]
                                wave[segment] = signal + lead * (signal - back) / 0.4
                        key = (name, named_setup, seconds, "angle" if angular else "projection", lead)
                        output[*key, "fixed"] = wave
                        recentered = wave.copy()
                        # Re-zero once using pretrial ACC. No baseline decay during tracking.
                        for _, _, _, begin, end in windows:
                            warm = (time >= begin - 5) & (time < begin) & fresh
                            if warm.sum() >= HZ:
                                active = (time >= begin) & (time < end)
                                recentered[active] -= np.median(base[warm]) - 0.5
                        output[*key, "pretrial center"] = recentered
    return output


def vernier_scores(reference, attempts):
    # The legacy helper needs two reference columns. Both are measured Vernier here.
    metrics = score_block(np.column_stack((reference, reference, attempts)), 0.0)
    lo, hi = np.quantile(attempts, [0.05, 0.95], axis=0)
    belt_lo, belt_hi = np.quantile(reference, [0.05, 0.95])
    control = extrema_scores(reference, attempts, belt_hi - belt_lo)
    return np.column_stack(
        (
            metrics[3][1:],
            metrics[4][1:],
            hi - belt_hi,
            lo - belt_lo,
            (hi - lo) / (belt_hi - belt_lo),
            np.sqrt(np.mean((attempts - reference[:, None]) ** 2, axis=0)),
            *control,
        )
    )


def belt_extrema(reference, belt_range):
    filtered = gaussian_filter1d(reference, 1.5)
    peak, _ = find_peaks(filtered, prominence=0.10 * belt_range, distance=1.5 * HZ)
    trough, _ = find_peaks(-filtered, prominence=0.10 * belt_range, distance=1.5 * HZ)
    return peak, trough


def extrema_scores(reference, attempts, belt_range):
    """Measure level at belt turns on the original clock, without matching or shifting Polar peaks."""
    peak, trough = belt_extrema(reference, belt_range)
    rising_gain = turn_gains(reference, attempts, trough, peak, 0.10 * belt_range, 1)
    falling_gain = turn_gains(reference, attempts, peak, trough, 0.10 * belt_range, -1)
    return (
        np.mean(np.abs(attempts[peak] - reference[peak, None]), axis=0),
        np.mean(np.abs(attempts[trough] - reference[trough, None]), axis=0),
        np.median(rising_gain, axis=0),
        np.median(falling_gain, axis=0),
        np.mean(rising_gain > 0, axis=0),
        np.mean(falling_gain > 0, axis=0),
    )


def belt_turn_indices(reference, starts, ends, minimum, sign):
    earlier = np.searchsorted(starts, ends) - 1
    valid_ends = ends[earlier >= 0]
    valid_starts = starts[earlier[earlier >= 0]]
    delta = reference[valid_ends] - reference[valid_starts]
    usable = sign * delta >= minimum
    return valid_starts[usable], valid_ends[usable]


def turn_gains(reference, estimates, starts, ends, minimum, sign):
    """Signed change in Polar divided by the belt change over the same transition."""
    first, last = belt_turn_indices(reference, starts, ends, minimum, sign)
    if not len(last):
        raise ValueError("No complete Vernier excursion on the common pilot window")
    return (estimates[last] - estimates[first]) / (reference[last] - reference[first])[:, None]


def pilot_inputs(data, trials, *, with_raw=False):
    """Align the raw Polar grids to the common study windows."""
    folders = sorted((data / "xdf-csv").glob("*/metadata.json"))
    if len(folders) != 2:
        raise ValueError("Expected the two pilot XDF expansions in data/xdf-csv")
    for pilot, folder in enumerate(folders, 1):
        streams = read_recording(folder.parent)
        _, start, end, _, _, windows = parse_markers(*streams["markers"][:2])
        packet, xyz = align_packets(*streams["Accelerometer"])
        setup = {n: setup_window(packet, xyz, start, end, n) for n in (10, 15, 30)}
        # Place trial-relative exports on the original inferred 10 Hz Polar clock.
        by_number = {number: begin for number, _, _, begin, _ in windows}
        grid = packet[0] + np.arange(round((windows[-1][-1] - packet[0]) * HZ) + 2) / HZ
        aligned = []
        for t in (trial for trial in trials if trial.pilot == pilot):
            time = by_number[t.number] + t.elapsed_ms / 1000
            indices = np.rint((time - grid[0]) * HZ).astype(int)
            if not np.allclose(time, grid[indices], atol=0.00051, rtol=0):
                raise ValueError("Rounded replay clock differs from the native grid")
            aligned.append((t, indices[t.score_span]))
        inputs = (packet, xyz, setup, windows, grid)
        if with_raw:
            inputs += (folder.parent, streams["Accelerometer"])
        yield inputs, aligned


def pilot_screen(
    data, replay, candidate_bank=frozen_bank, comparisons=None, *, with_raw=False, families=None
):
    """Evaluate every candidate on both pilots and freeze selection before repeats 5–6."""
    trials = load_trials(replay)
    catalog = json.loads((replay / "pilot-winners.json").read_bytes())["entries"]
    harmonic = {
        (slot["condition"], slot["repeat"]): slot["tracks"]
        for slot in json.loads((replay / "pilot-winners-harmonic.json").read_bytes())["trials"]
    }
    results = []
    for inputs, scored in pilot_inputs(data, trials, with_raw=with_raw):
        bank = candidate_bank(*inputs)
        labels = [str(key) for key in bank] + [e["label"] for e in catalog] + ["Harmonic guard"]
        for t, indices in scored:
            displayed = np.asarray(harmonic[t.condition, t.repeat][t.pilot - 1], dtype=float)
            if not np.array_equal(displayed[:, 0], t.elapsed_ms):
                raise ValueError("Harmonic replay clock changed")
            attempts = np.column_stack(
                (
                    *(wave[indices] for wave in bank.values()),
                    *(t.replay[e["id"]][t.score_span] for e in catalog),
                    displayed[t.score_span, 1],
                )
            )
            if not np.isfinite(attempts).all():
                raise ValueError("Expected complete estimates on the study's common window")
            results.append(vernier_scores(t.references[t.score_span, 1], attempts))
    scores = np.asarray(results)
    development = [i for i, t in enumerate(trials) if t.repeat <= 4]
    reserved = [i for i, t in enumerate(trials) if t.repeat >= 5]
    dev = balanced(scores, trials, development)
    # Keep both primary outcomes visible instead of hiding one inside a combined rank.
    direct = range(len(bank))
    fixed_center = [i for i, recipe in enumerate(bank) if recipe[-1] == "fixed"]

    def joint(i):
        return (np.mean(dev[direct, 0] > dev[i, 0]) + np.mean(dev[direct, 5] < dev[i, 5])) / 2

    def equal_outcomes(i):
        # Shape, phase and level carry equal weight. Emphasize contemporaneous level error.
        upper = dev[direct, 6] < dev[i, 6]
        lower = dev[direct, 7] < dev[i, 7]
        rise = abs(dev[direct, 8] - 1) < abs(dev[i, 8] - 1)
        fall = abs(dev[direct, 9] - 1) < abs(dev[i, 9] - 1)
        amplitude_rank = (upper.mean() + lower.mean() + (rise.mean() + fall.mean()) / 2) / 3
        return (np.mean(dev[direct, 0] > dev[i, 0]) + np.mean(dev[direct, 1] > dev[i, 1]) + amplitude_rank) / 3

    named = {
        "best Vernier correlation among direct candidates": max(direct, key=lambda i: dev[i, 0]),
        "lowest Vernier level RMSE among direct candidates": min(direct, key=lambda i: dev[i, 5]),
        "lowest level RMSE with a fixed center": min(fixed_center, key=lambda i: dev[i, 5]),
        "balanced Vernier correlation and level error": min(direct, key=joint),
        "balanced shape phase and extrema": min(direct, key=equal_outcomes),
        "closest contemporaneous extrema": min(direct, key=lambda i: dev[i, 6] + dev[i, 7]),
        "previous 10-second paced tilt": labels.index("Paced tilt · 10 s"),
        "harmonic control": labels.index("Harmonic guard"),
    }
    for family, includes in (families or {}).items():
        candidates = [i for i, recipe in enumerate(bank) if includes(recipe)]
        named[f"{family}: best Vernier correlation"] = max(candidates, key=lambda i: dev[i, 0])
        named[f"{family}: balanced shape phase and extrema"] = min(candidates, key=equal_outcomes)
    if comparisons:
        named.update({name: labels.index(str(recipe)) for name, recipe in comparisons.items()})
    held = balanced(scores, trials, reserved)
    output = {}
    for title, i in named.items():
        output[title] = {
            "configuration": labels[i],
            "reserved": dict(zip(OUTCOMES, held[i].tolist(), strict=True)),
        }
        output[title]["by_pilot_reserved"] = {
            str(p): dict(
                zip(
                    OUTCOMES,
                    balanced(scores[:, i], trials, [k for k in reserved if trials[k].pilot == p]),
                    strict=True,
                )
            )
            for p in (1, 2)
        }
    return {
        "direct_settings": len(bank),
        "development_trials": len(development),
        "reserved_trials": len(reserved),
        "results": output,
    }


def synthetic_screen():
    """Known strap rotations through high and low levels and deliberately varied pace."""

    def angle(v):
        return np.column_stack((np.sin(v), np.zeros_like(v), np.cos(v)))

    setup = angle(np.array([-0.02, 0.02]))
    axis, gravity, low, high = anchors(*setup)
    times = np.arange(880) / HZ
    # Four 4-second phases, then two faster cycles and a much deeper, prolonged hold.
    events = [0, 4, 8, 12, 16, 20, 24, 28, 32, 34, 36, 38, 40, 42, 44, 46, 48, 53, 70, 75, 88]
    levels = [-1, 1, 1, -1, -1, 1, 1, -1, -1, 0.6, 0.6, -0.6, -0.6, 0.6, 0.6, -0.6, -0.6, 1.8, 1.8, -1.7, -1.7]
    motion = np.interp(times, events, levels)
    desired = 0.5 + motion / 2.8
    rows = []
    for seconds, noise_mg in product(SMOOTHING, (0.2, 2.0)):
        acc = angle(0.02 * motion) + np.random.default_rng(42).normal(0, noise_mg / 1000, (len(times), 3))
        smoothed = ema(acc, seconds) if seconds else acc
        output = level(project(smoothed, axis, True, gravity), low, high)
        rows.append(
            {
                "smoothing_s": seconds,
                "noise_mg": noise_mg,
                "signed_r": float(np.corrcoef(desired, output)[0, 1]),
                "peak_high_hold": float(np.median(output[(times >= 62) & (times < 70)])),
                "trough_low_hold": float(np.median(output[times >= 80])),
                "high_hold_bias": float(
                    np.mean(output[(times >= 62) & (times < 70)] - desired[(times >= 62) & (times < 70)])
                ),
                "high_hold_drift": float(
                    np.median(output[(times >= 68) & (times < 70)])
                    - np.median(output[(times >= 56) & (times < 58)])
                ),
            }
        )
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(
            json.dumps(
                {"pilot": pilot_screen(args.data, args.replay), "synthetic": synthetic_screen()},
                indent=2,
                allow_nan=False,
            )
        )
