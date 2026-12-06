# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pandas==3.0.1", "scipy==1.17.0"]
# ///
"""Check whether fixed chest and waist motion preserves sustained aeration changes."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
from benchmark_circumference_linkage import (
    median_or_none,
    robust_span,
    rotor_readout,
    score_breaths,
)
from benchmark_circumference_transfer import (
    SETUP_END,
    SETUP_START,
    previous_tape_samples,
    source_recordings,
    source_time_offset,
)
from benchmark_linkage_headroom import setup_drive, step_response
from benchmark_optical_linkage import transmitted_travel
from benchmark_polar_only import spans
from scipy.signal import find_peaks
from threadpoolctl import threadpool_limits

HZ = 20
FLOW_COMPARATOR = "25% chest"
WEIGHTS = {f"{pct}% chest": pct / 100 for pct in (0, 25, 50, 75, 100)}
AREA_NAME = "equal area contributions"
AREA_LINEAR = "area slopes at setup"
MODES = (*WEIGHTS, AREA_NAME, AREA_LINEAR)
MOUNT_MODES = (FLOW_COMPARATOR, "50% chest", "100% chest", AREA_NAME, AREA_LINEAR)
RATIO_MODES = ("50% chest · setup-selected ratio", "50% chest · 2:1")
PACKET_ROWS = 18
OUTCOMES = (
    "waveform_r",
    "peak_phase_locking",
    "rise_gain",
    "fall_gain",
    "peak_mae",
    "trough_mae",
    "settled_change_mae",
    "settled_change_gain",
    "direction_agreement",
    "reattained_low_mae",
)


def first_acquisition(raw):
    native = raw[:, 0]
    invalid = np.flatnonzero((native < 0) | np.r_[False, np.diff(native) < 0])
    return raw[: invalid[0]] if len(invalid) else raw


def aligned_channels(raw, processed):
    if processed.shape[1] != 10:
        return None
    native = raw[:, 0]
    if len(raw) < 100:
        return None
    offset = source_time_offset(
        native, raw[:, [1, 4, 5]], processed[:, 0], processed[:, [1, 4, 5]]
    )
    if offset is None:
        return None
    stamps, aeration = processed[:, 7:9].T
    valid = (stamps > 0) & np.isfinite(aeration)
    stamps, aeration = stamps[valid] + offset, aeration[valid]
    if len(stamps) < 100 or np.any(np.diff(stamps) <= 0):
        return None
    time = np.arange(int(min(native[-1], stamps[-1]) * HZ) + 1) / HZ
    samples = np.searchsorted(native, time, side="right") - 1
    current = np.maximum(0, samples)
    valid = (samples >= 0) & (time - native[current] <= 0.04)
    channels = np.where(valid[:, None], raw[current][:, [1, 4, 5]], np.nan)
    right = np.minimum(np.searchsorted(stamps, time), len(stamps) - 1)
    left = np.maximum(0, right - 1)
    covered = (time >= stamps[0]) & (stamps[right] - stamps[left] <= 0.07)
    reference = np.where(covered, np.interp(time, stamps, aeration), np.nan)
    return time, channels[:, 0], channels[:, 1:], reference


def pressure_windows(pressure):
    """Use recorded pressure only to locate sustained changes in conditions."""
    baseline = slice(24 * HZ, 54 * HZ)
    if not np.isfinite(pressure[baseline]).all() or len(pressure) < 120 * HZ:
        return None
    origin = np.median(pressure[baseline])
    raised, returned = [], []
    for start in range(90 * HZ, len(pressure) - 20 * HZ + 1, 25 * HZ):
        section = slice(start, start + 20 * HZ)
        block = pressure[section]
        if not np.isfinite(block).all():
            continue
        medians = np.median(block.reshape(4, -1), axis=1)
        if np.ptp(medians) > 0.65:
            continue
        change = np.median(medians) - origin
        if change >= 1.0:
            raised.append(section)
            returned.clear()
        elif raised and abs(change) <= 0.75:
            returned.append(section)
    return baseline, raised, returned[:2]


def positive_shape(tapes, early):
    widths = np.median(tapes[early], axis=0)
    if not np.isfinite(tapes[early]).all() or np.any(widths <= 0):
        return None
    motion = tapes - widths
    values = {name: motion @ [weight, 1 - weight] for name, weight in WEIGHTS.items()}
    # Equal fixed-shape segment lengths give a sum of changes in area proportional to C².
    values[AREA_NAME] = np.sum(motion * (tapes + widths), axis=1) / (2 * widths.sum())
    values[AREA_LINEAR] = motion @ (widths / widths.sum())
    return values


def normalized_level(path, early):
    support = early & np.isfinite(path)
    if support.sum() < 0.95 * early.sum() or support.sum() < 20:
        return None
    scale = robust_span(path[support])
    return (path - np.median(path[support])) / scale if scale > 1e-10 else None


def setup_levels(time, tape, reference):
    early = (time >= SETUP_START) & (time < SETUP_END)
    reference = normalized_level(reference, early)
    values = positive_shape(tape, early)
    if values is None or reference is None:
        return None
    normalized = {key: normalized_level(path, early) for key, path in values.items()}
    return (
        (normalized, reference)
        if all(v is not None for v in normalized.values())
        else None
    )


def virtual_polar(
    time, raw, *, ratios=(2, 3, 4), modes=MOUNT_MODES, packet_rows=PACKET_ROWS
):
    """Model completed packets, with no finite estimate beyond the drum's range."""
    stride = 100 // HZ
    native = np.arange((len(time) - 1) * stride + 1) / 100
    early = (native >= SETUP_START) & (native < SETUP_END)
    tape = previous_tape_samples(raw[:, 0], raw[:, 4:6], native)
    paths = positive_shape(tape, early)
    if paths is None:
        return None
    result = {}
    for mode in modes:
        path = paths[mode] - np.median(paths[mode][early])
        drive = setup_drive(path[early], ratios, 20, -2.5)
        if drive is None:
            return None
        position = drive.position(path)
        visible = np.isfinite(position) & (abs(position) <= drive.half_range_mm)
        output = np.full(len(native), np.nan)
        for section in spans(visible):
            start = (section.start + packet_rows - 1) // packet_rows * packet_rows
            if section.stop - start < packet_rows:
                continue
            take = slice(start, section.stop)
            travel = transmitted_travel(position[take], 0.10, relaxation=0)
            output[take] = drive.distance(rotor_readout(travel, 0, packet_rows, 0))
        result[mode] = normalized_level(output, early)
        if result[mode] is None:
            return None
    return {mode: path[::stride] for mode, path in result.items()}


def complete_cycles(reference, sections, present):
    """Score only identical breath intervals with all candidate and reference samples."""
    blocks = []
    for section in sections:
        signal = reference[section]
        if not present[section].all():
            continue
        lows = find_peaks(-signal, prominence=0.10, distance=HZ)[0] + section.start
        cycles = [(a, b, reference[a:b]) for a, b in pairwise(lows)]
        usable = [
            row for row in cycles if min(np.max(row[2]) - row[2][[0, -1]]) >= 0.10
        ]
        if len(usable) >= 3:
            blocks.append(usable)
    return blocks


def compare(time, normalized, reference, windows, *, matched=None):
    normal, raised, returned = windows
    present = np.isfinite(reference) & np.isfinite(
        np.stack(list(normalized.values()))
    ).all(axis=0)
    if matched is not None:
        present &= matched
    rest = complete_cycles(reference, [normal], present)
    elevated = complete_cycles(reference, raised, present)
    after = complete_cycles(reference, returned, present)
    if not rest or len(elevated) < 3:
        return None

    def floor(signal, blocks):
        return np.array(
            [np.median([signal[a] for a, _, _ in breaths]) for breaths in blocks]
        )

    reference_before = floor(reference, rest)[0]
    reference_change = floor(reference, elevated) - reference_before
    large = np.abs(reference_change) >= 0.25
    cycles = [cycle for block in elevated for cycle in block]
    bottom = [a for a, _, _ in cycles]
    top = [a + np.argmax(v) for a, _, v in cycles]
    scores = {}
    for name, signal in normalized.items():
        breaths = score_breaths(time, signal, cycles, 1, 1)
        before = floor(signal, rest)[0]
        delta = floor(signal, elevated) - before
        return_error = (
            floor(signal, after) - before - (floor(reference, after) - reference_before)
        )
        scores[name] = {
            "waveform_r": breaths["median_r"],
            "peak_phase_locking": breaths["peak_phase_locking"],
            "rise_gain": breaths["rise_gain"],
            "fall_gain": breaths["fall_gain"],
            "peak_mae": median_or_none(abs(signal[top] - reference[top])),
            "trough_mae": median_or_none(abs(signal[bottom] - reference[bottom])),
            "settled_change_mae": median_or_none(abs(delta - reference_change)),
            "settled_change_gain": median_or_none(
                delta[large] / reference_change[large]
            ),
            "direction_agreement": float(
                np.mean(delta[large] * reference_change[large] > 0)
            )
            if large.any()
            else None,
            "reattained_low_mae": median_or_none(abs(return_error)),
        }
    return {
        "scores": scores,
        "windows": len(elevated),
        "return_windows": len(after),
        "breaths": len(cycles),
        "large_shifts": int(large.sum()),
    }


def summarize(rows, modes=MODES):
    if not rows:
        raise ValueError(
            "No recordings with matched sustained pressure and aeration measurements"
        )
    return {
        "people": len(rows),
        "windows": sum(r["windows"] for r in rows),
        "return_people": sum(r["return_windows"] > 0 for r in rows),
        "breaths": sum(r["breaths"] for r in rows),
        "large_shifts": sum(r["large_shifts"] for r in rows),
        "methods": {
            method: {
                metric: median_or_none(
                    [
                        r["scores"][method][metric]
                        for r in rows
                        if r["scores"][method][metric] is not None
                    ]
                )
                for metric in OUTCOMES
            }
            for method in modes
        },
    }


def report(archive):
    cohorts = {"development": [], "reserved": []}
    mounted, raw_matched, lower_ratio = [], [], []
    excluded = dict.fromkeys(
        ("alignment or EIT", "setup", "matched pressure blocks"), 0
    )
    mount_setup = 0
    for person, raw, processed in source_recordings(archive, rows=None):
        raw = first_acquisition(raw)
        channels = aligned_channels(raw, processed)
        if channels is None:
            excluded["alignment or EIT"] += 1
            continue
        time, pressure, tape, aeration = channels
        windows = pressure_windows(pressure)
        setup = setup_levels(time, tape, aeration)
        if setup is None:
            excluded["setup"] += 1
            continue
        row = compare(time, *setup, windows) if windows is not None else None
        if row is None:
            excluded["matched pressure blocks"] += 1
            continue
        cohorts["development" if person % 3 == 0 else "reserved"].append(row)
        if person % 3 == 0:
            continue
        mount = virtual_polar(time, raw)
        if mount is None:
            continue
        mount_setup += 1
        bare, reference = setup
        match = np.isfinite(np.stack(list(mount.values()))).all(axis=0)
        bare = {k: bare[k] for k in MOUNT_MODES}
        raw_complete = np.isfinite(np.stack(list(bare.values()))).all(axis=0)
        modeled = compare(time, mount, reference, windows, matched=raw_complete)
        if modeled:
            mounted.append(modeled)
            raw_matched.append(compare(time, bare, reference, windows, matched=match))
            low = virtual_polar(time, raw, ratios=(2,), modes=("50% chest",))
            if low is not None:
                both = dict(
                    zip(
                        RATIO_MODES, (mount["50% chest"], low["50% chest"]), strict=True
                    )
                )
                ratio_scores = compare(
                    time, both, reference, windows, matched=raw_complete & match
                )
                if ratio_scores:
                    lower_ratio.append(ratio_scores)
    results = {name: summarize(rows) for name, rows in cohorts.items()}
    results["excluded_people"] = excluded
    results["modeled_setup_people"] = mount_setup
    earlier = results["development"]["methods"]
    benchmark_r = earlier[FLOW_COMPARATOR]["waveform_r"]
    eligible = [
        name for name in MODES if earlier[name]["waveform_r"] >= benchmark_r - 0.02
    ]
    results["chosen_on_development"] = min(
        eligible, key=lambda name: earlier[name]["settled_change_mae"]
    )
    results["matched_raw"] = (
        summarize(raw_matched, MOUNT_MODES) if raw_matched else None
    )
    results["modeled_polar"] = summarize(mounted, MOUNT_MODES) if mounted else None
    results["lower_ratio_comparison"] = (
        summarize(lower_ratio, RATIO_MODES) if lower_ratio else None
    )
    fixture_setup = np.linspace(-4, 4, 400)
    results["simulated_holds"] = {
        str(ratio): {
            str(play): step_response(
                setup_drive(fixture_setup, (ratio,), 20, -2.5), play, 0.48
            )
            for play in (0, 0.10)
        }
        for ratio in (2, 4)
    }
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        print(json.dumps(report(args.archive), indent=2, allow_nan=False))
