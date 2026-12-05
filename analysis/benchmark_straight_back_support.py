# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Replay measured torso orientation as a disturbance of a 3:2 straight-back drive."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_back_path_geometry import MARKERS, read_routes
from benchmark_packet_trends import (
    RECIPE_BY_NAME,
    SHORT_MEDIAN,
    completed_packet_outputs,
)
from benchmark_standing_chest_depth import (
    DATASET,
    DT,
    back_frame,
    clean,
    paired_trial,
    read_camera,
    relative_seconds,
    sample,
    setup_axes,
    summarize,
    supported,
    sync_event,
    trial_files,
)
from benchmark_standing_strap import (
    SETUP_S,
    calibration,
    simulate_rotor,
    summarize_transport,
)
from benchmark_straight_back_drive import LINEAR, PLAY_MM
from threadpoolctl import threadpool_limits

DRIVE = LINEAR["1.5:1"]
AXLES = tuple(np.arange(0, 180, 22.5))
HOLD_TICKS = round(4 / DT)
TOLERANCE = 0.10
DEVELOPMENT_WEARERS = 8
ATTENUATIONS = (1.0, 0.5, 0.25, 0.125)


def gravity_angles(back_up, front, gravity, axles=AXLES):
    """Angle in the sensing plane perpendicular to each horizontal rotor axle."""
    left = np.cross(back_up, front)
    bearing = np.radians(axles)
    perpendicular = (left @ gravity)[:, None] * np.cos(bearing)
    perpendicular -= (front @ gravity)[:, None] * np.sin(bearing)
    return np.arctan2(perpendicular, (back_up @ gravity)[:, None])


def read_tracks(data, axes, *, axles=AXLES, route="straight"):
    time, waves, sync, raw = read_routes(data, axes)
    up, front = back_frame(data["xyz"])
    angles = gravity_angles(up, front, axes[0], axles=axles)
    stamps = relative_seconds(data["time_merged"])
    available = supported(time, relative_seconds(data["time_back"]) - stamps[0])
    angle = np.column_stack([sample(stamps - stamps[0], row, time) for row in angles.T])
    angle[~available] = np.nan
    return time, waves[route], raw[route], angle, sync


def load_wearer(folder, *, axles=AXLES, route="straight", track_reader=read_tracks):
    cameras = trial_files(folder / "Full Marker Set", ".npy")
    references = trial_files(folder / "Spirometer Files", ".txt")
    if "test1" not in cameras or "test1" not in references:
        return None

    def load(name):
        return read_camera(cameras[name], relative_to_back=True, extra_markers=MARKERS)

    first = load("test1")
    clock = relative_seconds(first["time_merged"])
    setup_frames = clock - clock[0] < SETUP_S
    axes = setup_axes(
        {name: points[setup_frames] for name, points in first["xyz"].items()}
    )
    time, length, raw, angle, _ = track_reader(first, axes, axles=axles, route=route)
    initial = time < SETUP_S
    anchor = calibration(length[initial])
    reference = np.loadtxt(references["test1"], skiprows=1)
    reference_scale = calibration(
        reference[reference[:, 0] - reference[0, 0] < SETUP_S * 1000, 1]
    )
    if anchor is None or reference_scale is None:
        return None
    center = float(np.nanmedian(raw[initial]))
    neutral = np.nanmedian(angle[initial], axis=0)
    neutral[len(axles) :] = 0
    setup_input = raw[initial] - center
    setup_angle = angle[initial] - neutral
    trials = []
    for name in sorted((cameras.keys() & references.keys()) - {"test1"}):
        time, _, raw, angle, sync = track_reader(
            load(name), axes, axles=axles, route=route
        )
        event = sync_event(sync)
        if event is not None:
            trials.append(
                (
                    time,
                    raw - center,
                    angle - neutral,
                    sync,
                    event[0],
                    np.loadtxt(references[name], skiprows=1),
                )
            )
    return {
        "setup_input": setup_input,
        "setup_angle": setup_angle,
        "span": anchor[1],
        "reference_scale": reference_scale,
        "trials": trials,
    }


def hold_blocks(track):
    for _, _, angle, _, end, _ in track["trials"]:
        for start in range(0, end - HOLD_TICKS + 1, HOLD_TICKS):
            block = angle[start : start + HOLD_TICKS]
            if np.isfinite(block).all():
                yield block


def select_axis(people, *, columns=slice(None)):
    # Rank by the within-wearer upper tail of the false absolute level, not agreement with the belt.
    by_person = []
    for track in people.values():
        blocks = list(hold_blocks(track))
        if blocks:
            height_mae = (
                np.mean(abs(np.array(blocks)[:, :, columns]), axis=1) / track["span"]
            )
            by_person.append(np.quantile(height_mae, 0.90, axis=0))
    if not by_person:
        raise ValueError("No complete four-second torso motion blocks for selection")
    return int(np.argmin(np.median(by_person, axis=0)))


def estimate(displacement, support, span, *, drive=DRIVE, play=PLAY_MM):
    drum = simulate_rotor(
        drive.position(displacement), support, 1, average_packet=True, play_mm=play
    )
    recipe = RECIPE_BY_NAME[SHORT_MEDIAN]
    values = drive.distance(drum)
    return completed_packet_outputs(values, (recipe,), span)[recipe.name]


def replay_holds(people, axis):
    result = {}
    for fraction in ATTENUATIONS:
        rows = []
        for track in people.values():
            span = track["span"]
            for block in hold_blocks(track):
                angle = block[:, axis] * fraction
                # Initialize with one second at the first pose to prime the completed packets.
                warmup = round(1 / DT)
                angle = np.r_[np.repeat(angle[0], warmup), angle]
                for position in (-4.0, 4):
                    trace = estimate(np.full(len(angle), position), angle, span)[
                        warmup:
                    ]
                    rows.append(
                        (
                            np.mean(abs(trace - position)) / span,
                            np.ptp(np.quantile(trace, [0.05, 0.95])) / span,
                        )
                    )
        error, movement = np.asarray(rows).T
        result[str(fraction)] = {
            "holds": len(rows),
            "passed": int(
                np.count_nonzero((error <= TOLERANCE) & (movement <= TOLERANCE))
            ),
            "median_error": float(np.median(error)),
            "median_movement": float(np.median(movement)),
        }
    return result


def replay_waveforms(people, chosen):
    modes = {
        "fixed_support": (chosen, 0.0),
        "front_to_back": (0, 1.0),
        "left_to_right": (4, 1.0),
        "selected_axle": (chosen, 1.0),
        "selected_axle_mirrored": (chosen, -1.0),
        "selected_axle_quarter_coupling": (chosen, 0.25),
    }
    records = {}
    for wearer, track in people.items():
        span = track["span"]
        scales = {
            key: calibration(
                estimate(
                    track["setup_input"], track["setup_angle"][:, axis] * scale, span
                )
            )
            for key, (axis, scale) in modes.items()
        }
        if any(value is None for value in scales.values()):
            continue
        scales["reference"] = track["reference_scale"]
        trials = {}
        for index, (time, displacement, angle, sync, _, reference) in enumerate(
            track["trials"]
        ):
            waves = {
                key: estimate(displacement, angle[:, axis] * scale, span)
                for key, (axis, scale) in modes.items()
            }
            if trial := paired_trial(
                (time, waves, sync),
                reference,
                match_waveforms=True,
                step_signals=modes,
                phase_calibration=scales,
            ):
                trials[index] = trial
        if trials:
            records[wearer] = {"trials": trials, "scales": scales, "setup_sign": {}}
    result = summarize(records, required=modes, outputs=modes, oriented_sites=())
    return {
        "people": len(records),
        "trials": sum(len(r["trials"]) for r in records.values()),
        "scores": {
            key: {
                "waveform_r": row["median_trial_waveform_r"]["median"],
                "depth_r": row["depth_r"]["median"],
                "expirations": row["covered_expirations"],
                **summarize_transport(records, key, outputs=modes),
            }
            for key, row in result.items()
        },
    }


def report(root):
    development, held_out = cohorts(root)
    chosen = select_axis(development)
    comparisons = dict.fromkeys((0, 4, chosen))
    return clean(
        {
            "source": DATASET,
            "development_people": len(development),
            "held_out_people": len(held_out),
            "selected_axle_degrees_from_front_to_back": AXLES[chosen],
            "counterfactual_holds": {
                str(AXLES[k]): replay_holds(held_out, k) for k in comparisons
            },
            "standing_waveforms": replay_waveforms(held_out, chosen),
        }
    )


def cohorts(root, *, axles=AXLES, route="straight", track_reader=read_tracks):
    folders = sorted(
        (p for p in root.glob("Spiro*") if p.is_dir() and p.name[5:].isdigit()),
        key=lambda p: int(p.name[5:]),
    )
    people = [
        (
            folder.name,
            load_wearer(folder, axles=axles, route=route, track_reader=track_reader),
        )
        for folder in folders
    ]
    ready = [(name, track) for name, track in people if track and track["trials"]]
    development, held_out = (
        dict(ready[:DEVELOPMENT_WEARERS]),
        dict(ready[DEVELOPMENT_WEARERS:]),
    )
    if not held_out:
        raise ValueError("Need development and held-out participants")
    return development, held_out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        print(json.dumps(report(args.data), indent=2, allow_nan=False))
