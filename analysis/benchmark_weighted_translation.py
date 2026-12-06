# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Replay measured back translation as well as roll through a single-H10 pivot."""

import argparse
import json
from functools import partial
from itertools import product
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
    CENTER_OF_MASS_M,
    DAMPING,
    DISPLAY_HZ,
    RATE,
    SPRING_SHARE,
    expose_angle,
    fixed_holds,
    observe,
    observe_loaded,
    pivot_angle,
    pivot_angle_with_starting_torque,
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
PIVOT_OFFSETS_MM = (25, 50)
LOADS_MNM = (0, 0.025, 0.05, 0.075, 0.10)
FORCE_MOTIONS = {"roll only": None, "25 samples": 1, "41 samples": 2}
DAMPING_CANDIDATES = (LIGHT_DAMPING, 0.10, 0.35, 0.50)
STARTING_TORQUES_MNM = (0.0, 0.05, 0.10, 0.20, 0.40, 0.80)
DESIGN_TORQUES_MNM = (0.10, 0.40)
REFERENCE_MOUNT = (50, 0.50, SPRING_SHARE)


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


def apparent_angles(
    motion,
    *,
    scenarios=SCENARIOS,
    center_of_mass_m=CENTER_OF_MASS_M,
    angle_model=pivot_angle,
):
    """Use identical optical support for the roll-only and translation conditions."""
    results = np.full((len(motion), len(scenarios)), np.nan)
    edges = np.flatnonzero(
        np.diff(np.r_[False, np.isfinite(motion).all(axis=1), False])
    )
    for start, stop in edges.reshape(-1, 2):
        tilt, quick, slow = motion[start:stop].T
        translation = (np.zeros_like(tilt), quick, slow)
        for index, (damping, column) in enumerate(scenarios.values()):
            lateral_g = translation[column]
            results[start:stop, index] = (
                tilt - np.arctan(lateral_g)
                if damping is None
                else angle_model(
                    tilt,
                    damping,
                    lateral_g=lateral_g,
                    center_of_mass_m=center_of_mass_m,
                )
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


def loaded_readout(
    displacement,
    support,
    rate,
    phase,
    schedule,
    transition,
    *,
    offset_mm,
    torque_mnm,
    acceleration_column,
    damping=LIGHT_DAMPING,
    angle_model=pivot_angle,
):
    return observe_loaded(
        displacement,
        support[:, 0],
        rate,
        phase,
        schedule,
        transition,
        torque_mnm=torque_mnm,
        lateral_g=0 if acceleration_column is None else support[:, acceleration_column],
        center_of_mass_m=offset_mm / 1000,
        damping=damping,
        angle_model=angle_model,
    )


def shift_center_standing(
    time, displacement, support, _anchors, phase, *, geometries, angle_model=pivot_angle
):
    waves = {"optical width": displacement}
    for name, (offset, damping) in geometries.items():
        angle = apparent_angles(
            support,
            scenarios={name: (damping, 1)},
            center_of_mass_m=offset / 1000,
            angle_model=angle_model,
        )[:, 0]
        ticks, level = expose_angle(displacement, angle, phase, "jitter")
        waves[name] = previous_sample(ticks, level, np.round(time, 9))
    return waves


def load_scores(blocks, offset, damping, motions, loads, *, angle_model=pivot_angle):
    return {
        motion: {
            str(torque): reversals(
                blocks,
                RATE,
                "jitter",
                observe=partial(
                    loaded_readout,
                    offset_mm=offset,
                    torque_mnm=torque,
                    acceleration_column=column,
                    damping=damping,
                    angle_model=angle_model,
                ),
                names=("pivot",),
                update_hz=DISPLAY_HZ,
                assess_full_hold=True,
            )["pivot"]
            for torque in loads
        }
        for motion, column in motions.items()
    }


def damping_screen(development, blocks):
    motion_choices = {
        name: col for name, col in FORCE_MOTIONS.items() if col is not None
    }
    loads = (0, 0.05)
    offset = max(PIVOT_OFFSETS_MM)
    if not development:
        raise ValueError("No complete development motion blocks")
    training = {
        damping: load_scores(development, offset, damping, motion_choices, loads)
        for damping in DAMPING_CANDIDATES
    }
    selected = max(
        training,
        key=lambda damping: min(
            row["pairs_passing"]
            for motion in training[damping].values()
            for row in motion.values()
        ),
    )
    return {
        "pivot_offset_mm": offset,
        "selected_damping_ratio": selected,
        "development": {str(key): value for key, value in training.items()},
        "reserved": {
            str(damping): load_scores(blocks, offset, damping, motion_choices, loads)
            for damping in dict.fromkeys((LIGHT_DAMPING, selected))
        },
    }


def cord_load_report(held_out, blocks, development):
    damping = damping_screen(development, blocks)
    selected = damping["selected_damping_ratio"]
    geometries = {
        f"pivot {offset} mm": (offset, LIGHT_DAMPING) for offset in PIVOT_OFFSETS_MM
    }
    if selected != LIGHT_DAMPING:
        offset = damping["pivot_offset_mm"]
        geometries[f"pivot {offset} mm selected damping"] = (offset, selected)
    return {
        "pivot_offset_mm": PIVOT_OFFSETS_MM,
        "applied_loads_mNm": LOADS_MNM,
        "reversal_and_hold": {
            str(offset): load_scores(
                blocks, offset, LIGHT_DAMPING, FORCE_MOTIONS, LOADS_MNM
            )
            for offset in PIVOT_OFFSETS_MM
        },
        "damping_selection": damping,
        "standing_without_added_load": standing_scores(
            held_out,
            0,
            build_waves=partial(shift_center_standing, geometries=geometries),
            modes=("optical width", *geometries),
            setup_transfer=0,
            motion_columns=MOTION_COLUMNS,
        ),
    }


def complete_blocks(people):
    return [
        block
        for track in people.values()
        for block in motion_blocks(track, MOTION_COLUMNS)
    ]


def friction_report(held_out, blocks):
    offset = 50
    damping = 0.50  # Chosen before this screen in the cord-load comparison.
    motions = {name: col for name, col in FORCE_MOTIONS.items() if col is not None}
    loads = (0.0, 0.05)

    def model(torque, substeps=4):
        return partial(
            pivot_angle_with_starting_torque,
            starting_torque_mnm=torque,
            substeps=substeps,
        )

    reversal_results = {
        str(value): load_scores(
            blocks, offset, damping, motions, loads, angle_model=model(value)
        )
        for value in STARTING_TORQUES_MNM
    }

    def waves(time, displacement, support, _anchors, phase):
        readings = {"optical width": displacement}
        for value in STARTING_TORQUES_MNM:
            angle = apparent_angles(
                support,
                scenarios={"carrier": (damping, 1)},
                center_of_mass_m=offset / 1000,
                angle_model=model(value),
            )[:, 0]
            ticks, level = expose_angle(displacement, angle, phase, "jitter")
            readings[str(value)] = previous_sample(ticks, level, np.round(time, 9))
        return readings

    return {
        "offset_mm": offset,
        "damping_ratio": damping,
        "starting_torque_mNm": STARTING_TORQUES_MNM,
        "reversal_and_hold": reversal_results,
        "step_size_sensitivity": {
            str(value): load_scores(
                blocks,
                offset,
                damping,
                {"25 samples": 1},
                (0.05,),
                angle_model=model(value, substeps=8),
            )
            for value in (0.0, 0.10, 0.40)
        },
        "standing_without_added_load": standing_scores(
            held_out,
            0,
            build_waves=waves,
            modes=("optical width", *(str(value) for value in STARTING_TORQUES_MNM)),
            setup_transfer=0,
            motion_columns=MOTION_COLUMNS,
        ),
    }


def minimum_pair_count(cases):
    return min(
        row["pairs_passing"]
        for motions in cases.values()
        for loads in motions.values()
        for row in loads.values()
    )


def select_mount(development):
    return max(development, key=lambda mount: minimum_pair_count(development[mount]))


def mount_screen(held_out, blocks, development):
    """Choose physical settings with the best worst-case development result."""
    if not development:
        raise ValueError("No complete development motion blocks")
    mounts = list(
        dict.fromkeys(
            (
                REFERENCE_MOUNT,
                *product(PIVOT_OFFSETS_MM, (0.20, 0.50, 0.80), (0.02, SPRING_SHARE)),
            )
        )
    )

    def run(cases, motion_columns, torques, geometry):
        offset, damping, spring_share = geometry
        return {
            str(torque): load_scores(
                cases,
                offset,
                damping,
                motion_columns,
                (0.0, 0.05),
                angle_model=partial(
                    pivot_angle_with_starting_torque,
                    starting_torque_mnm=torque,
                    spring_share=spring_share,
                ),
            )
            for torque in torques
        }

    training = {
        mount: run(development, {"25 samples": 1}, DESIGN_TORQUES_MNM, mount)
        for mount in mounts
    }
    selected = select_mount(training)
    heldout_motions = {"25 samples": 1, "41 samples": 2}
    comparisons = {"earlier setting": REFERENCE_MOUNT, "selected setting": selected}

    def waves(time, displacement, support, anchors, phase):
        readings = {}
        for name, (offset, damping, spring_share) in comparisons.items():
            readings.update(
                shift_center_standing(
                    time,
                    displacement,
                    support,
                    anchors,
                    phase,
                    geometries={name: (offset, damping)},
                    angle_model=partial(
                        pivot_angle_with_starting_torque,
                        starting_torque_mnm=max(DESIGN_TORQUES_MNM),
                        spring_share=spring_share,
                    ),
                )
            )
        return readings

    return {
        "development_blocks": len(development),
        "development_configuration_count": len(training),
        "selected_mount": selected,
        "reference_mount": REFERENCE_MOUNT,
        "development_passes_in_weakest_condition": [
            {"mount": choice, "pairs": minimum_pair_count(training[choice])}
            for choice in mounts
        ],
        "reserved": {
            name: run(blocks, heldout_motions, (0.0, *DESIGN_TORQUES_MNM), geometry)
            for name, geometry in comparisons.items()
        },
        "standing_without_added_load_at_high_starting_torque": standing_scores(
            held_out,
            0,
            build_waves=waves,
            modes=("optical width", *comparisons),
            setup_transfer=0,
            motion_columns=MOTION_COLUMNS,
        ),
    }


def report(optics, *, cord_load=False, bearing_friction=False, choose_mount=False):
    development, held_out = cohorts(optics, axles=(AXLE_DEG,), track_reader=read_motion)
    traces = [
        motion[:end, 1:]
        for track in held_out.values()
        for _, _, motion, _, end, _ in track["trials"]
    ]
    translation = np.concatenate(traces)
    blocks = complete_blocks(held_out)
    if not blocks:
        raise ValueError("No complete eight-second standing motion blocks")
    if choose_mount:
        return clean(
            {
                "source": DATASET,
                "reserved_motion_blocks": len(blocks),
                **mount_screen(held_out, blocks, complete_blocks(development)),
            }
        )
    if bearing_friction:
        return clean(
            {
                "source": DATASET,
                "motion_blocks": len(blocks),
                **friction_report(held_out, blocks),
            }
        )
    if cord_load:
        return clean(
            {
                "source": DATASET,
                "axle_degrees_from_front_to_back": AXLE_DEG,
                "motion_blocks": len(blocks),
                **cord_load_report(held_out, blocks, complete_blocks(development)),
            }
        )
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
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument(
        "--cord-load", action="store_true", help="compare loaded pivot offsets"
    )
    mode.add_argument(
        "--bearing-friction",
        action="store_true",
        help="compare carrier starting torques",
    )
    mode.add_argument(
        "--choose-mount",
        action="store_true",
        help="select mount parameters under friction",
    )
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        print(
            json.dumps(
                report(
                    args.optics,
                    cord_load=args.cord_load,
                    bearing_friction=args.bearing_friction,
                    choose_mount=args.choose_mount,
                ),
                indent=2,
                allow_nan=False,
            )
        )
