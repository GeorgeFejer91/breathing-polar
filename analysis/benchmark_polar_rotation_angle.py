# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8", "pandas==3.0.1"]
# ///
"""Compare a setup-fitted signed rotation angle with the Polar tilt projection."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import BASE, choose, read_pilots, summarize
from benchmark_off_path_control import hindsight_r
from benchmark_packet_coupling import pace_in_pilot_rests
from benchmark_polar_only import packet_grid, spans
from benchmark_polar_pose_steps import (
    HALF_STEP_METHOD,
    pose_replay_episodes,
    pose_replay_inputs,
)
from benchmark_quiet_levels import PRIMARY
from polar_gravity_correction import remove_direction
from polar_pose_step import HALF_STEP_THRESHOLD, pose_steps
from polar_repeat_setup import HZ, MAX_AGE, smooth_rows, unit
from reconstruct_pilot_feedback import ROOT
from threadpoolctl import threadpool_limits

AXES = (("normal", 0), *product(("normal", "range"), (20, 45, 60)))
PARENTS = (BASE, HALF_STEP_METHOD)
METHODS = tuple(product(PARENTS, AXES))
NAMES = (
    *PARENTS,
    *(f"{name} · rotation · {source} ±{limit}°" for name, (source, limit) in METHODS),
)


def smooth_tilt(rows, tracker):
    return unit(smooth_rows(remove_direction(rows, tracker.axis, tracker.radius, 1)))


def causal_tilt(timeline, tracker):
    grid, fresh, _ = packet_grid(timeline.packet, timeline.xyz, timeline.clock, MAX_AGE)
    tilt = np.full_like(grid, np.nan)
    for run in spans(fresh):
        tilt[run] = smooth_tilt(grid[run], tracker)
    return tilt


def fit_axis(tilt, origin, side, limit):
    """Find the plane with least axial variation, subject to the shaft inclination range."""
    degrees = np.arange(-limit, limit + 1)
    radians = np.radians(degrees)
    axes = np.cos(radians)[:, None] * side + np.sin(radians)[:, None] * origin
    projected = tilt @ axes.T
    error = projected.var(axis=0)
    best = np.lexsort((abs(degrees), error))[0]
    return axes[best], int(degrees[best])


def angle_coordinate(tilt, axis, origin, tangent):
    radial = unit(origin - (origin @ axis) * axis)
    x, y = tilt @ radial, tilt @ tangent
    angle = np.full(len(tilt), np.nan)
    for run in spans(np.isfinite(x) & np.isfinite(y) & (np.hypot(x, y) > 1e-8)):
        angle[run] = np.unwrap(np.arctan2(y[run], x[run]))
    return angle


def setup_span(values):
    return np.ptp(np.quantile(values, (0.05, 0.95)))


def angle_differences(tilt, tangent, origin, chord_scale, setup, range_tilt):
    side = np.cross(origin, tangent)
    chord = (tilt @ tangent) * chord_scale
    calibration = tilt[setup]
    support = {"normal": calibration, "range": range_tilt}
    chord_width = setup_span(chord[setup])
    corrections, diagnostics = [], []
    for source, limit in AXES:
        axis, degrees = fit_axis(support[source], origin, side, limit)
        angle = angle_coordinate(tilt, axis, origin, tangent)
        width = setup_span(angle[setup])
        if not np.isfinite(width) or min(width, chord_width) <= 1e-8:
            raise ValueError("Both setup breaths must give a resolved angular span")
        difference = angle * (chord_width / width) - chord
        corrections.append(difference - np.median(difference[setup]))
        diagnostics.append(
            {
                "axis_source": source,
                "limit_deg": limit,
                "axis_inclination_deg": degrees,
                "separate_half_inclinations_deg": [
                    fit_axis(part, origin, side, limit)[1]
                    for part in np.split(support[source], 2)
                ],
                "normal_angular_span_deg": float(np.degrees(width)),
            }
        )
    projected = calibration @ origin
    before, after = np.split(projected, 2)
    normal_span_rad = np.radians(diagnostics[0]["normal_angular_span_deg"])
    return np.column_stack(corrections), {
        "fits": diagnostics,
        "repeat_axial_disagreement_rms_mg": float(
            1000 * np.sqrt(np.mean((before - after) ** 2))
        ),
        "ideal_arc_curvature_mg": float(2000 * np.sin(normal_span_rad / 4) ** 2),
    }


def compose(output, correction, rest):
    if not np.isfinite(rest).all():
        return np.full_like(correction, np.nan)
    return output[:, None] + correction - np.median(rest, axis=0)


def report(data, replay):
    diagnostics, bounds, sizes = [], [], []
    corrections_at_tick = None

    def build(streams, timeline, parent, tracker, settings):
        nonlocal corrections_at_tick
        tilt = causal_tilt(timeline, tracker)
        tangent = unit(tracker.tangent @ tracker.direction)
        origin = np.cross(tracker.tangent[:, 0], tracker.tangent[:, 1])
        start = timeline.windows[settings["gain_setup_trial"] - 1][-2]
        clock = timeline.clock
        setup = (clock >= start) & (clock < start + 20)
        if setup.sum() != 20 * HZ or not np.isfinite(tilt[setup]).all():
            raise ValueError("Expected two complete Polar setup breaths")
        scale = (
            np.linalg.norm(tracker.direction) * tracker.pause_gain * settings["gain"]
        )
        corrections, fitting = angle_differences(
            tilt,
            tangent,
            origin,
            scale / tracker.scale,
            setup,
            smooth_tilt(timeline.range_setup, tracker),
        )
        diagnostics.append(fitting)
        fixed, side, coupling = pose_replay_inputs(
            streams, timeline, parent, tracker, settings
        )
        bank = np.repeat(fixed[:, None], len(NAMES), axis=1)
        corrections_at_tick = np.zeros_like(corrections)
        for _, _, take, rest in pose_replay_episodes(streams, timeline, fixed, side):
            anchor = float(np.median(side[rest]))
            step, _ = pose_steps(
                side[take],
                anchor,
                HALF_STEP_THRESHOLD,
                height=fixed[take],
                coupling=coupling,
            )
            half = fixed[take] - 0.5 * (step - anchor) * coupling
            bank[take, 1] = half
            if clock[rest.start] >= start + 20:
                for i, level in enumerate((fixed[take], half)):
                    first = len(PARENTS) + i * len(AXES)
                    bank[take, first : first + len(AXES)] = compose(
                        level, corrections[take], corrections[rest]
                    )
                corrections_at_tick[take] = corrections[take] - np.median(
                    corrections[rest], axis=0
                )
            else:
                bank[take, len(PARENTS) + len(AXES) :] = half[:, None]
        return bank

    def observe(trial, ticks, reference, wave):
        if trial.repeat >= 5:
            columns = corrections_at_tick[ticks]
            bounds.append((trial.pilot, hindsight_r(wave[:, 1], columns, reference)))
            sizes.append(abs(columns))

    pilots = read_pilots(
        data,
        replay,
        build,
        chronological=True,
        observe_trial=observe,
        fixed_columns=range(len(NAMES)),
    )
    development, _ = summarize(pilots, True, names=NAMES)
    reserved, rests = summarize(pilots, False, names=NAMES)
    selected, eligible = choose(development, names=NAMES)
    quiet_mae = np.concatenate([rest["errors"] for rest in rests])
    quiet_motion = np.concatenate([rest["motion"] for rest in rests])
    for i, name in enumerate(NAMES):
        reserved[name]["quiet_pass"] = int(
            np.sum((quiet_mae[:, i] <= PRIMARY) & (quiet_motion[:, i] <= PRIMARY))
        )
        reserved[name]["pace"] = pace_in_pilot_rests(rests, i)
    return {
        "development_trials": sum(
            repeat < 5 for paced, _ in pilots for repeat, _ in paced
        ),
        "reserved_trials": len(sizes),
        "selected": selected,
        "eligible": eligible,
        "best_added_on_reserved": max(
            NAMES[2:], key=lambda n: reserved[n]["paced"]["r"]
        ),
        "reserved": reserved,
        "setup": diagnostics,
        "absolute_added_height_median_and_p95": np.quantile(
            np.concatenate(sizes), (0.50, 0.95), axis=0
        ).tolist(),
        "hindsight_r": float(
            np.mean([np.mean([r for p, r in bounds if p == pilot]) for pilot in (1, 2)])
        ),
        "simulation": simulation(),
    }


def simulation():
    # A pure rotation with an independent change in gravity along its shaft.
    origin, tangent, side = np.eye(3)
    true = np.repeat(np.radians([-36, -34, 36, 34, 36, -36]), 4 * HZ)
    axial = np.sin(np.radians(np.repeat([0, 0, 0, 0, 24, 24], 4 * HZ)))
    radial = np.sqrt(1 - axial**2)
    orient = np.column_stack((radial * np.cos(true), radial * np.sin(true), axial))
    angle = angle_coordinate(orient, side, origin, tangent)
    chord = orient @ tangent
    return {
        "angle_max_error_deg": float(np.degrees(np.max(abs(angle - true)))),
        "angle_same_high_disagreement_deg": float(
            np.degrees(abs(angle[80] - angle[160]))
        ),
        "angle_same_low_disagreement_deg": float(
            np.degrees(abs(angle[0] - angle[200]))
        ),
        "chord_same_high_disagreement_deg": float(
            np.degrees(abs(np.diff(np.arcsin(chord[[80, 160]]))[0]))
        ),
        "angle_hold_width_deg": float(
            np.degrees(np.ptp(angle.reshape(-1, 4 * HZ), axis=1).max())
        ),
        "voluntary_low_and_high_change_deg": np.degrees(
            angle[[40, 120]] - angle[[0, 80]]
        ).tolist(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
