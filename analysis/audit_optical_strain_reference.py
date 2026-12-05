# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Audit strain voltage and concurrent optical movement without excluding trials."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_combined_linkage import FREE_BAD_BELTS, assemblies, packet_rotor
from benchmark_linkage_axis import optical_trials, virtual_gravity
from benchmark_optical_placement import HZ, SOURCE_HZ, shape_frame
from polar_signal_processing import ema
from score_wearer_control import waveform
from threadpoolctl import threadpool_limits

START_S = 30
WINDOW_S = 4
STRAIN_RANGE_V = 0.002
MOTION_RANGE_MM = 1.0
TWO_STRIP_PATH = "cross_3+along_2"


def moving_flat_windows(strain, marker, strips):
    """Count complete windows where voltage stays flat while both optical measures move."""
    window_samples = WINDOW_S * SOURCE_HZ
    rows = len(strain) // window_samples
    end = rows * window_samples
    blocks = [
        trace[:end].reshape(rows, window_samples) for trace in (strain, marker, strips)
    ]
    observed = np.logical_and.reduce(
        [np.isfinite(block).all(axis=1) for block in blocks]
    )
    flat = np.ptp(blocks[0], axis=1) <= STRAIN_RANGE_V
    motion = [
        np.diff(np.quantile(block, (0.05, 0.95), axis=1), axis=0)[0]
        for block in blocks[1:]
    ]
    disagree = np.logical_and.reduce(
        [observed, flat, *(span >= MOTION_RANGE_MM for span in motion)]
    )
    return int(disagree.sum()), int(observed.sum())


def shift_diagnostic(reference, signal):
    """Compare a zero shift and the best offline shift on the exact same reference ticks."""
    margin = HZ
    core = reference[margin:-margin]
    scores = [
        waveform(core, signal[margin - shift : len(signal) - margin - shift])[
            "signed_r"
        ]
        for shift in range(-margin, margin + 1)
    ]
    usable = [(r, shift) for shift, r in enumerate(scores, -margin) if r is not None]
    if not usable:
        return None
    best, shift = max(usable, key=lambda pair: (pair[0], -abs(pair[1])))
    return {
        "r_at_zero": scores[margin],
        "r_at_best": best,
        "estimate_shift_s": shift / HZ,
    }


def check_trial(xyz, biopac):
    grid = xyz.T[:, :48].reshape(-1, 4, 4, 3)
    path = assemblies(grid)[TWO_STRIP_PATH]
    native = np.arange(len(grid)) / SOURCE_HZ
    display = 0.35 + np.arange(int((len(grid) / SOURCE_HZ - 1) * HZ)) / HZ
    following_setup = display >= START_S
    marker = xyz[59]
    start = SOURCE_HZ * START_S
    strain = biopac[1]
    disagreements, complete = moving_flat_windows(
        strain[start:], marker[start:], path[start:]
    )
    analysis_end = np.searchsorted(native, display[-1], side="right")
    adjacent = np.diff(strain[start:analysis_end])
    usable = np.isfinite(adjacent)

    ref, optical, length, nasal = [
        ema(np.interp(display, native, trace), 0.25)[following_setup]
        for trace in (strain, marker, path, biopac[3])
    ]
    early = native < START_S
    gravity, _ = virtual_gravity(grid, early, 0)
    rotor, _ = packet_rotor(
        shape_frame(grid[:, 1:3, 1:3]),
        gravity,
        path - np.median(path[early]),
        len(display),
        ~following_setup,
        None,
        bundle=10,
        tail_samples=1,
    )
    stats = {
        "flat_strain_with_optical_motion": disagreements,
        "observed_four_second_windows": complete,
        "unchanged_adjacent_strain": float(np.mean(adjacent[usable] == 0))
        if usable.any()
        else None,
        "marker_strain_r": waveform(ref, optical)["signed_r"],
        "strip_strain_r": waveform(ref, length)["signed_r"],
        "nasal_strain_r": waveform(ref, nasal)["signed_r"],
    }
    if rotor is not None:
        estimate = rotor[following_setup]
        stats.update(
            rotor_strain_r=waveform(ref, estimate)["signed_r"],
            rotor_marker_r=waveform(optical, estimate)["signed_r"],
            rotor_strain_offline_shift=shift_diagnostic(ref, estimate),
        )
    return stats


def audit(archives):
    excluded = {"free": FREE_BAD_BELTS, "post": {4}, "irregular": set()}
    return {
        cohort: {
            number: {
                "excluded_by_source": number in excluded[cohort],
                **check_trial(xyz, biopac),
            }
            for number, xyz, biopac in optical_trials(archive)
        }
        for cohort, archive in archives.items()
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("post", type=Path)
    cli.add_argument("irregular", type=Path)
    cli.add_argument("free", type=Path)
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(audit(vars(args)), indent=2, allow_nan=False))
