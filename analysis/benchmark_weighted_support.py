# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Model a gravity-weighted pivot carrying the single-Polar back-strap drum."""

import argparse
import json
from functools import lru_cache, partial
from math import copysign
from pathlib import Path

import numpy as np
from benchmark_circumference_linkage import ROTOR_RADIUS_MM
from benchmark_paired_support import (
    DISPLAY_HZ,
    RATE,
    latest_released,
    packets_for_angle,
)
from benchmark_standing_chest_depth import DATASET, DT, clean, previous_sample
from benchmark_straight_back_packets import (
    STANDING_ARRIVAL,
    TRANSITION,
    modeled_travel,
    reversals,
    standing_scores,
)
from benchmark_straight_back_reversals import (
    CHANGE_THRESHOLD_MM,
    RAMP_TICKS,
    motion_blocks,
    trial_profiles,
)
from benchmark_straight_back_support import (
    AXLES,
    DRIVE,
    cohorts,
    hold_blocks,
    select_axis,
)
from scipy.signal import cont2discrete, lfilter, ss2tf
from threadpoolctl import threadpool_limits

MASS_KG = 0.075
CENTER_OF_MASS_M = 0.025
GYRATION_RADIUS_M = 0.037
GRAVITY_STIFFNESS = MASS_KG * 9.81 * CENTER_OF_MASS_M
INERTIA = MASS_KG * GYRATION_RADIUS_M**2
SPRING_SHARE = 0.08
DAMPING = {
    "light pivot damping": 0.20,
    "medium pivot damping": 0.50,
    "strong pivot damping": 0.85,
}
MODES = ("rigid", "quarter transmission", *DAMPING)
STANDING_MODES = (
    "optical width",
    *(f"{delivery} {mode}" for delivery in STANDING_ARRIVAL for mode in MODES),
)


@lru_cache(maxsize=16)
def pendulum_filter(damping, spring_share, center_of_mass_m):
    """Discretize world-frame angle with inputs chassis angle and equilibrium load."""
    stiffness = GRAVITY_STIFFNESS / (1 - spring_share)
    gravity_stiffness = GRAVITY_STIFFNESS
    inertia = INERTIA
    if center_of_mass_m != CENTER_OF_MASS_M:
        gravity_stiffness *= center_of_mass_m / CENTER_OF_MASS_M
        stiffness += gravity_stiffness - GRAVITY_STIFFNESS
        spring_share = 1 - gravity_stiffness / stiffness
        inertia += MASS_KG * (center_of_mass_m**2 - CENTER_OF_MASS_M**2)
    omega = np.sqrt(stiffness / inertia)
    drag = 2 * damping * omega
    # State 2 is angular velocity minus drag times chassis angle.
    a = np.array([[0, 1], [-(omega**2), -drag]])
    b = np.array([[drag, 0], [spring_share * omega**2 - drag**2, omega**2]])
    a, b, c, d, _ = cont2discrete((a, b, np.array([[1, 0]]), np.zeros((1, 2))), DT)
    tilt, denominator = ss2tf(a, b, c, d, input=0)
    load, _ = ss2tf(a, b, c, d, input=1)
    return tilt[0], load[0], denominator, stiffness, gravity_stiffness, spring_share


def pivot_angle(
    chassis,
    damping,
    *,
    applied_torque=0.0,
    lateral_g=0.0,
    spring_share=SPRING_SHARE,
    center_of_mass_m=CENTER_OF_MASS_M,
):
    """Return apparent H10 support angle for an already settled pivot at the start."""
    tilt_filter, load_filter, denominator, stiffness, gravity, share = pendulum_filter(
        damping, spring_share, center_of_mass_m
    )
    apparent_vertical = np.arctan(np.broadcast_to(lateral_g, chassis.shape))
    equilibrium_load = (applied_torque + gravity * apparent_vertical) / stiffness
    equilibrium = share * chassis[0] + equilibrium_load[0]
    tilt = lfilter(tilt_filter, denominator, chassis - chassis[0])
    load = lfilter(load_filter, denominator, equilibrium_load - equilibrium_load[0])
    return equilibrium + tilt + load - apparent_vertical


def pivot_angle_with_starting_torque(
    chassis,
    damping,
    *,
    starting_torque_mnm,
    applied_torque=0.0,
    lateral_g=0.0,
    spring_share=SPRING_SHARE,
    center_of_mass_m=CENTER_OF_MASS_M,
    substeps=4,
):
    """Include dry friction between the carrier bearing and the moving chassis."""
    _, _, _, stiffness, gravity, _ = pendulum_filter(
        damping, spring_share, center_of_mass_m
    )
    inertia = INERTIA + MASS_KG * (center_of_mass_m**2 - CENTER_OF_MASS_M**2)
    drag = 2 * damping * np.sqrt(stiffness * inertia)
    apparent_vertical = np.arctan(np.broadcast_to(lateral_g, chassis.shape))
    torque = (
        np.broadcast_to(applied_torque, chassis.shape)
        + gravity * apparent_vertical
        + (stiffness - gravity) * chassis
    )
    dt = DT / substeps
    effective_inertia = inertia + dt * drag + dt**2 * stiffness
    max_friction_step = dt * starting_torque_mnm * 0.001 / effective_inertia
    velocity = 0.0
    angle = torque[0] / stiffness
    angles = np.empty_like(chassis, dtype=float)
    angles[0] = angle
    for i, chassis_step in enumerate(np.diff(chassis), start=1):
        chassis_speed = chassis_step / DT
        load_previous = torque[i - 1]
        load_step = (torque[i] - load_previous) / substeps
        for j in range(1, substeps + 1):
            driving_torque = load_previous + j * load_step
            free_velocity = (
                inertia * velocity
                + dt * (driving_torque - stiffness * angle + drag * chassis_speed)
            ) / effective_inertia
            # Use only as much friction impulse as is needed to stick, up to its limit.
            relative = free_velocity - chassis_speed
            velocity = chassis_speed + copysign(
                max(abs(relative) - max_friction_step, 0), relative
            )
            angle += dt * velocity
        angles[i] = angle
    return angles - apparent_vertical


def support_modes(support):
    """Replay each finite optical run, initializing it from a settled orientation."""
    angles = np.full((len(support), len(MODES)), np.nan)
    edges = np.flatnonzero(np.diff(np.r_[False, np.isfinite(support), False]))
    for start, stop in edges.reshape(-1, 2):
        chassis = support[start:stop]
        angles[start:stop] = np.column_stack(
            (
                chassis,
                0.25 * chassis,
                *(pivot_angle(chassis, k) for k in DAMPING.values()),
            )
        )
    return angles


def expose_angle(displacement, apparent_support, phase, schedule):
    """Send the drum angle through 36-sample H10 packets and a 50 Hz display."""
    ticks = np.arange(round(len(displacement) * DT * DISPLAY_HZ)) / DISPLAY_HZ
    apparent = (
        modeled_travel(displacement, apparent_support, tilt_transfer=1)
        / ROTOR_RADIUS_MM
    )
    track = packets_for_angle(apparent, phase, schedule)
    result = latest_released(*track, np.arange(len(track.angle)) / RATE, ticks)
    return ticks, DRIVE.distance(ROTOR_RADIUS_MM * result)


def observe(
    displacement,
    support,
    rate,
    phase,
    schedule,
    _transition=None,
    *,
    support_model=support_modes,
):
    if rate != RATE:
        raise ValueError(f"Expected a {RATE} Hz recording model")
    readings = [
        expose_angle(displacement, angle, phase, schedule)
        for angle in support_model(support).T
    ]
    return readings[0][0], np.column_stack([values for _, values in readings])


def standing_waves(time, displacement, support, _anchors, phase):
    waves = {"optical width": displacement}
    for delivery in STANDING_ARRIVAL:
        ticks, estimates = observe(displacement, support, RATE, phase, delivery)
        for mode, values in zip(MODES, estimates.T, strict=True):
            waves[f"{delivery} {mode}"] = previous_sample(
                ticks, values, np.round(time, 9)
            )
    return waves


def fixed_holds(people, axis, *, support_model=support_modes, names=MODES):
    rows = {name: [] for name in names}
    warmup = round(1 / DT)
    for track in people.values():
        for i, block in enumerate(hold_blocks(track)):
            support = block[:, axis]
            tilt = np.concatenate((np.repeat(support[:1], warmup, axis=0), support))
            motor = support_model(tilt)
            for position in (-4.0, 4.0):
                for name, angle in zip(names, motor.T, strict=True):
                    time, out = expose_angle(
                        np.full(len(tilt), position), angle, i % 3 * 12, "jitter"
                    )
                    hold = out[time >= 1]
                    width = float(
                        np.ptp(np.quantile(hold, [0.05, 0.95])) / track["span"]
                    )
                    error = float(np.mean(np.abs(hold - position)) / track["span"])
                    rows[name].append((width, error))
    return {
        name: {
            "holds": len(values),
            "steady_and_accurate": sum(
                max(width, error) <= 0.10 for width, error in values
            ),
            "median_width": float(np.median([width for width, _ in values])),
        }
        for name, values in rows.items()
    }


def loaded_reversals(damping, torque_mnm):
    moved_steps, false_steps = [], []
    for level, direction, moved, held in trial_profiles():
        ramp = (moved - held) / (moved[-1] - level)
        angle = pivot_angle(
            np.zeros(len(moved)),
            damping,
            applied_torque=-direction * torque_mnm * 0.001 * ramp,
        )
        ticks, movement = expose_angle(moved, angle, 0, "jitter")
        _, control = expose_angle(held, angle, 0, "jitter")
        before = (ticks >= TRANSITION - 1) & (ticks < TRANSITION)
        after = ticks >= ticks[-1] - 0.98
        moved_steps.append(
            float(
                direction * (np.median(movement[after]) - np.median(movement[before]))
            )
        )
        false_steps.append(
            float(abs(np.median(control[after]) - np.median(control[before])))
        )
    return {
        "reversals_above_threshold": sum(
            step >= CHANGE_THRESHOLD_MM for step in moved_steps
        ),
        "minimum_step_mm": min(moved_steps),
        "largest_false_change_mm": max(false_steps),
    }


def observe_loaded(
    displacement,
    support,
    _rate,
    phase,
    schedule,
    transition,
    *,
    torque_mnm,
    lateral_g=0.0,
    center_of_mass_m=CENTER_OF_MASS_M,
    damping=DAMPING["light pivot damping"],
    angle_model=pivot_angle,
):
    before = round(transition / DT) - 1
    direction = np.sign(displacement[0] - displacement[before])
    ramp = np.clip((np.arange(len(displacement)) - before) / RAMP_TICKS, 0, 1)
    angle = angle_model(
        support,
        damping,
        applied_torque=-direction * torque_mnm * 0.001 * ramp,
        lateral_g=lateral_g,
        center_of_mass_m=center_of_mass_m,
    )
    ticks, result = expose_angle(displacement, angle, phase, schedule)
    return ticks, result[:, None]


def combined_stress(blocks):
    return {
        str(torque): reversals(
            blocks,
            RATE,
            "jitter",
            observe=partial(observe_loaded, torque_mnm=torque),
            names=("weighted pivot",),
            update_hz=DISPLAY_HZ,
        )["weighted pivot"]
        for torque in (0.025, 0.05, 0.10)
    }


def bench_disturbances():
    """One fixed strap level with a cord-load change or a brief lateral acceleration."""
    time = np.arange(0, 9, DT)
    quiet = np.zeros(len(time))
    step = (time >= 2).astype(float)
    sway = np.where(
        (time >= 2) & (time < 6), 0.015 * np.sin(2 * np.pi * 0.8 * (time - 2)), 0
    )
    rotor_equivalent = DRIVE.distance(ROTOR_RADIUS_MM * 1.0)
    limit_rad = CHANGE_THRESHOLD_MM / rotor_equivalent
    static_torque_mnm = 1000 * limit_rad * GRAVITY_STIFFNESS / (1 - SPRING_SHARE)
    results = {}
    for name, damping in DAMPING.items():
        scenarios = {
            f"{level:g} mNm step": pivot_angle(
                quiet, damping, applied_torque=level * 0.001 * step
            )
            for level in (0.05, 0.10, 0.20)
        }
        scenarios["lateral acceleration"] = pivot_angle(quiet, damping, lateral_g=sway)
        errors = {}
        for label, angle in scenarios.items():
            ticks, out = expose_angle(np.full(len(time), 12.0), angle, 0, "jitter")
            movement = out - np.median(out[(ticks >= 1) & (ticks < 2)])
            errors[label] = {
                "maximum_error_mm": float(np.max(np.abs(movement[ticks >= 2]))),
                "settled_error_mm": float(abs(np.median(movement[ticks >= 7]))),
            }
        results[name] = {
            "held_levels": errors,
            "loaded_reversals": {
                str(torque): loaded_reversals(damping, torque)
                for torque in (0, 0.05, 0.10, 0.20)
            },
        }
    return {
        "static_threshold_rad": limit_rad,
        "static_threshold_mNm": static_torque_mnm,
        "equivalent_cord_force_imbalance_N": static_torque_mnm / ROTOR_RADIUS_MM,
        "scenarios": results,
    }


def report(optics):
    development, held_out = cohorts(optics)
    axis = select_axis(development)
    blocks = [
        block for track in held_out.values() for block in motion_blocks(track, axis)
    ]
    return clean(
        {
            "source": DATASET,
            "axle_degrees_from_front_to_back": AXLES[axis],
            "standing": standing_scores(
                held_out,
                axis,
                build_waves=standing_waves,
                modes=STANDING_MODES,
                setup_transfer=0,
            ),
            "fixed_holds": fixed_holds(held_out, axis),
            "reversals": reversals(
                blocks,
                RATE,
                "jitter",
                observe=observe,
                names=MODES,
                update_hz=DISPLAY_HZ,
            ),
            "reversals_with_tilt_and_cord_load": combined_stress(blocks),
            "bench_disturbances": bench_disturbances(),
        }
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--optics", type=Path, required=True)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        print(json.dumps(report(args.optics), indent=2, allow_nan=False))
