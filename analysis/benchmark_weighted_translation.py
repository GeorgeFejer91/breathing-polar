# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Replay measured back translation as well as roll through a single-H10 pivot."""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
from benchmark_back_path_geometry import MARKERS
from benchmark_standing_chest_depth import (
    DATASET,
    DT,
    back_frame,
    clean,
    previous_sample,
    relative_seconds,
    sample,
)
from benchmark_straight_back_packets import reversals, standing_scores
from benchmark_straight_back_reversals import motion_blocks
from benchmark_straight_back_support import cohorts, read_tracks
from benchmark_weighted_support import (
    DAMPING,
    DISPLAY_HZ,
    RATE,
    fixed_holds,
    observe,
    pivot_angle,
)
from scipy.signal import savgol_filter
from threadpoolctl import threadpool_limits

AXLE_DEG = 0.0  # Selected by the earlier eight-wearer setup screen.
WINDOWS = (25, 41)
LIGHT_DAMPING = DAMPING["light pivot damping"]
SCENARIOS = {
    "rigid roll only": (None, 0),
    "rigid with translation": (None, 1),
    "light pivot roll only": (LIGHT_DAMPING, 0),
    "light pivot with translation": (LIGHT_DAMPING, 1),
    "light pivot with longer smoothing": (LIGHT_DAMPING, 2),
    "medium pivot with translation": (DAMPING["medium pivot damping"], 1),
    "strong pivot with translation": (DAMPING["strong pivot damping"], 1),
}
MOTION_COLUMNS = (0, 1, 2)


def lateral_acceleration(position_mm, left, window):
    """Estimate signed translation in g, omitting incomplete derivative windows."""
    result = np.full(len(position_mm), np.nan)
    valid = np.isfinite(position_mm).all(axis=1) & np.isfinite(left).all(axis=1)
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    half = window // 2
    for start, end in edges.reshape(-1, 2):
        if end - start < window:
            continue
        acceleration = savgol_filter(
            position_mm[start:end], window, 3, deriv=2, delta=DT, axis=0
        )[half:-half]
        # A leftward specific force raises the rigid H10 angle in this frame.
        # The pendulum model expresses it as a negative apparent-vertical angle.
        result[start + half : end - half] = (
            -np.sum(acceleration * left[start + half : end - half], axis=1) / 9810
        )
    return result


def read_motion(data, axes, *, axles, route):
    time, length, displacement, tilt, sync = read_tracks(
        data, axes, axles=axles, route=route
    )
    xyz = data["xyz"]
    midpoint = (xyz[MARKERS[0]] + xyz[MARKERS[2]]) / 2
    up, front = back_frame(xyz)
    stamps = relative_seconds(data["time_merged"])
    stamps = stamps - stamps[0]
    position, left = (
        np.column_stack([sample(stamps, channel, time) for channel in vectors.T])
        for vectors in (midpoint, np.cross(up, front))
    )
    position[~np.isfinite(tilt[:, 0])] = np.nan
    translation = [lateral_acceleration(position, left, n) for n in WINDOWS]
    return time, length, displacement, np.column_stack((tilt, *translation)), sync


def apparent_angles(motion):
    """Use identical optical support for the roll-only and translation conditions."""
    results = np.full((len(motion), len(SCENARIOS)), np.nan)
    edges = np.flatnonzero(
        np.diff(np.r_[False, np.isfinite(motion).all(axis=1), False])
    )
    for start, stop in edges.reshape(-1, 2):
        tilt, quick, slow = motion[start:stop].T
        translation = (np.zeros_like(tilt), quick, slow)
        for index, (damping, column) in enumerate(SCENARIOS.values()):
            lateral_g = translation[column]
            results[start:stop, index] = (
                tilt - np.arctan(lateral_g)
                if damping is None
                else pivot_angle(tilt, damping, lateral_g=lateral_g)
            )
    return results


observe_translation = partial(observe, support_model=apparent_angles)


def standing_waves(time, displacement, support, _anchors, phase):
    ticks, levels = observe_translation(displacement, support, RATE, phase, "jitter")
    return {
        "optical width": displacement,
        **{
            name: previous_sample(ticks, level, np.round(time, 9))
            for name, level in zip(SCENARIOS, levels.T, strict=True)
        },
    }


def report(optics):
    _, held_out = cohorts(optics, axles=(AXLE_DEG,), track_reader=read_motion)
    traces = [
        motion[:end, 1:]
        for track in held_out.values()
        for _, _, motion, _, end, _ in track["trials"]
    ]
    translation = np.concatenate(traces)
    blocks = [
        block
        for track in held_out.values()
        for block in motion_blocks(track, MOTION_COLUMNS)
    ]
    if not blocks:
        raise ValueError("No complete eight-second standing motion blocks")
    return clean(
        {
            "source": DATASET,
            "axle_degrees_from_front_to_back": AXLE_DEG,
            "motion_blocks": len(blocks),
            "derivative_window_samples": WINDOWS,
            "absolute_lateral_g_p95": np.nanquantile(
                abs(translation), 0.95, axis=0
            ).tolist(),
            "standing": standing_scores(
                held_out,
                0,
                build_waves=standing_waves,
                modes=("optical width", *SCENARIOS),
                setup_transfer=0,
                motion_columns=MOTION_COLUMNS,
            ),
            "fixed_holds": fixed_holds(
                held_out,
                MOTION_COLUMNS,
                support_model=apparent_angles,
                names=SCENARIOS,
            ),
            "reversals": reversals(
                blocks,
                RATE,
                "jitter",
                observe=observe_translation,
                names=SCENARIOS,
                update_hz=DISPLAY_HZ,
            ),
        }
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--optics", type=Path, required=True)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        print(json.dumps(report(args.optics), indent=2, allow_nan=False))
