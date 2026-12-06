# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8", "pandas==3.0.1", "pyxdf==1.17.5"]
# ///
"""Replay a known tension change against recorded movement of the Polar mount."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_circumference_linkage import ROTOR_RADIUS_MM
from benchmark_standing_chest_depth import DATASET, DT
from benchmark_straight_back_support import cohorts, hold_blocks
from benchmark_tension_rotor import (
    BENCH_HIGH_N,
    BENCH_LOW_N,
    DISPLAY_HZ,
    RINGDOWN_S,
    SMALL_STEP_N,
    SOURCE_HZ,
    virtual_polar,
)
from benchmark_weighted_support import SPRING_SHARE, pendulum_filter, pivot_angle
from benchmark_weighted_translation import AXLE_DEG, LIGHT_DAMPING, read_motion
from numpy.lib.stride_tricks import sliding_window_view
from threadpoolctl import threadpool_limits

SPRING = 0.6
PLAY_MM = 0.03
WARMUP_S = 1.5
RAMP_S = 0.5
HOLD_S = 4.0
HEIGHT_TOLERANCE_N = 0.10
MIN_GAIN = 0.8
MAX_GAIN = 1.2
EARLY_S = 1.0
CONFIRM_S = 0.2
DAMPING_CHOICES = (0.05, 0.10, LIGHT_DAMPING, 0.35)
CASES = {
    "fixed stand": (None, 0.0),
    "rigid body support": (0, 0.0),
    "25 mm pivot, balanced": (25, 0.0),
    "25 mm pivot, 2.5 um residual": (25, 2.5),
    "50 mm pivot, balanced": (50, 0.0),
    "50 mm pivot, 2.5 um residual": (50, 2.5),
    "50 mm pivot, 5 um residual": (50, 5.0),
    "50 mm pivot, 10 um residual": (50, 10.0),
}


def lever_budget(center_mm):
    """Allocate the remaining 20% force-error budget to a static cord torque."""
    _, _, _, stiffness, _, _ = pendulum_filter(
        LIGHT_DAMPING, SPRING_SHARE, center_mm / 1000
    )
    remaining = SMALL_STEP_N * (1 - MIN_GAIN) - SPRING * PLAY_MM
    angle = remaining / (SPRING * ROTOR_RADIUS_MM)
    torque = stiffness * angle
    return {
        "angle_deg": float(np.rad2deg(angle)),
        "torque_mnm": torque * 1000,
        "effective_arm_at_19n_um": torque / BENCH_HIGH_N * 1e6,
        "effective_arm_at_1n_um": torque / BENCH_LOW_N * 1e6,
    }


def apparent_support(
    motion, force, ramp, center_mm, residual_um, sign, damping=LIGHT_DAMPING
):
    """A newly developed bend can put an opposing torque on an otherwise balanced pivot."""
    tilt, lateral_g = motion[:, :2].T
    if center_mm is None:
        return np.zeros(len(motion))
    if center_mm == 0:
        return tilt - np.arctan(lateral_g)
    torque = sign * force * ramp * residual_um * 1e-6
    return pivot_angle(
        tilt,
        damping,
        applied_torque=torque,
        lateral_g=lateral_g,
        center_of_mass_m=center_mm / 1000,
    )


def score_pair(time, control, moved, force, sign):
    before = (time >= -0.5) & (time < 0)
    during = (time >= 0) & (time < HOLD_S)
    first_second = (time >= 0) & (time < EARLY_S)
    final_second = (time >= HOLD_S - 1) & during
    if (
        not np.isfinite(control[before | during]).all()
        or not np.isfinite(moved[before | during]).all()
    ):
        raise ValueError("A simulated short hold lacked a qualified Polar readout")
    control_origin = np.median(control[before])
    moved_origin = np.median(moved[before])
    control_width = np.ptp(np.quantile(control[during], (0.05, 0.95)))
    control_error = np.mean(abs(control[during] - force))
    final_error = np.mean(abs(moved[final_second] - (force + sign * SMALL_STEP_N)))
    depth = sign * (np.median(moved[final_second]) - moved_origin)
    gain = depth / SMALL_STEP_N
    step_threshold = SMALL_STEP_N * MIN_GAIN
    sustained = sliding_window_view(
        sign * (moved[first_second] - moved_origin) >= step_threshold,
        round(CONFIRM_S * DISPLAY_HZ),
    )
    early = sustained.all(axis=1).any()
    quiet = control_error <= HEIGHT_TOLERANCE_N and control_width <= HEIGHT_TOLERANCE_N
    steady_at_wrong_level = (
        control_width <= HEIGHT_TOLERANCE_N and control_error > HEIGHT_TOLERANCE_N
    )
    false_control = np.any(abs(control[during] - control_origin) >= step_threshold)
    return {
        "control_mae_n": float(control_error),
        "control_width_n": float(control_width),
        "final_mae_n": float(final_error),
        "reversal_gain": float(gain),
        "control_pass": bool(quiet and not false_control),
        "quiet_control_at_wrong_level": bool(steady_at_wrong_level),
        "false_control_step": bool(false_control),
        "wrong_direction": bool(gain <= 0),
        "timely": bool(early),
        "paired_pass": bool(
            quiet
            and not false_control
            and early
            and MIN_GAIN <= gain <= MAX_GAIN
            and final_error <= HEIGHT_TOLERANCE_N
        ),
    }


def run_case(block, level, phase, center_mm, residual_um, damping=LIGHT_DAMPING):
    warm = round(WARMUP_S / DT)
    motion = np.concatenate((np.repeat(block[:1], warm, axis=0), block))
    recorded_t = np.arange(len(motion)) * DT - WARMUP_S
    model_t = np.arange(round(len(motion) * DT * SOURCE_HZ)) / SOURCE_HZ - WARMUP_S
    ramp = np.clip(recorded_t / RAMP_S, 0, 1)
    sign = 1 if level == BENCH_LOW_N else -1
    responses = []
    for step in (0, sign * SMALL_STEP_N):
        force = level + step * ramp
        support = apparent_support(
            motion, force, ramp, center_mm, residual_um, -sign, damping
        )
        t, wave = virtual_polar(
            np.interp(model_t, recorded_t, force),
            SPRING,
            rate=200,
            phase=phase,
            play=PLAY_MM,
            ringdown=RINGDOWN_S,
            support_degrees=np.rad2deg(np.interp(model_t, recorded_t, support)),
        )
        responses.append(wave)
    return score_pair(t - WARMUP_S, *responses, level, sign)


def summarize(rows):
    return {
        "pairs": len(rows),
        **{
            key: sum(row[key] for row in rows)
            for key in (
                "control_pass",
                "quiet_control_at_wrong_level",
                "false_control_step",
                "wrong_direction",
                "timely",
                "paired_pass",
            )
        },
        **{
            f"median_{key}": float(np.median([row[key] for row in rows]))
            for key in (
                "control_mae_n",
                "control_width_n",
                "final_mae_n",
                "reversal_gain",
            )
        },
        "p95_control_mae_n": float(
            np.quantile([row["control_mae_n"] for row in rows], 0.95)
        ),
    }


def report(optics):
    development, reserved = cohorts(optics, axles=(AXLE_DEG,), track_reader=read_motion)
    selection_blocks = [
        block for wearer in development.values() for block in hold_blocks(wearer)
    ]
    blocks = [block for wearer in reserved.values() for block in hold_blocks(wearer)]
    if not blocks or not selection_blocks:
        raise ValueError("No complete four-second optical motion intervals")
    damping_scores = {
        damping: summarize(
            [
                run_case(block, BENCH_HIGH_N, index % 3 * 12, 50, 2.5, damping)
                for index, block in enumerate(selection_blocks)
            ]
        )
        for damping in DAMPING_CHOICES
    }
    damping = max(
        DAMPING_CHOICES, key=lambda value: damping_scores[value]["paired_pass"]
    )
    cases = {}
    cases_to_run = {
        **CASES,
        "50 mm pivot, selection damping and 2.5 um residual": (50, 2.5, damping),
    }
    for name, geometry in cases_to_run.items():
        cases[name] = {
            f"{level:g} N": summarize(
                [
                    run_case(block, level, (index % 3) * 12, *geometry)
                    for index, block in enumerate(blocks)
                ]
            )
            for level in (BENCH_LOW_N, BENCH_HIGH_N)
        }
    return {
        "motion_source": DATASET,
        "imposed_loads_n": [BENCH_LOW_N, BENCH_HIGH_N],
        "wearers_with_motion": len(reserved),
        "motion_blocks": len(blocks),
        "development_people": len(development),
        "development_motion_blocks": len(selection_blocks),
        "selected_damping": damping,
        "development_damping_scores": damping_scores,
        "static_torque_budget": {str(n): lever_budget(n) for n in (25, 50)},
        "results": cases,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--optics", type=Path, required=True)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        print(json.dumps(report(args.optics), indent=2, allow_nan=False))
