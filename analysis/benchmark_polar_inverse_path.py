# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "matplotlib==3.10.8", "numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5",
#     "scikit-learn==1.8.0", "scipy==1.17.1", "threadpoolctl==3.6.0",
# ]
# ///
"""Solve for breathing tilt and oblique motion at the same causal tick."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import read_pilots, summarize
from benchmark_packet_coupling import pace_in_pilot_rests
from benchmark_polar_directional_path import (
    HALF_STEP_METHOD,
    WIDTHS,
    LateralPath,
    branch_fraction,
    fit_path,
    pilot_path_observations,
    rest_coupling,
)
from benchmark_quiet_levels import PRIMARY
from benchmark_rotor_axis_setup import (
    ADJUSTED_HOLDS_S,
    FULL_HOLDS_S,
    PROFILE_S,
    positions,
)
from polar_repeat_setup import HZ
from reconstruct_pilot_feedback import ROOT
from score_wearer_control import waveform
from threadpoolctl import threadpool_limits

PATHS = (("shared", WIDTHS[1]), *product(("offset",), WIDTHS))
VARIANTS = {
    f"{model} · {width:g} span direction width · {mode} ×{fraction:g}": (
        (model, width),
        mode,
        fraction,
    )
    for (model, width), mode, fraction in product(
        PATHS, ("one pass", "joint", "joint with rest anchor"), (0.5, 1.0)
    )
}
METHODS = (HALF_STEP_METHOD, *VARIANTS)


def recover_height(measured, sideways, path, coupling):
    """Invert a linear path with a constant rising/falling offset each tick."""
    if (
        path.branch_slope != 0
        or path.width <= 0
        or not abs(coupling) * path.max_slope() < 1
    ):
        raise ValueError("The joint path requires a positive slope on every branch")
    # Solve slope*x - amplitude*clip((x-memory)/width, -1, 1) = rhs.
    slope = 1 - coupling * path.slope
    amplitude = coupling * path.branch_offset
    rhs = measured - coupling * (sideways - path.offset + path.slope * path.midpoint)
    output = np.full_like(rhs, np.nan, dtype=float)
    memory = None
    for i, current in enumerate(rhs):
        if not np.isfinite(current):
            memory = None
            continue
        if memory is None:
            value = current / slope
        else:
            value = (current - amplitude * memory / path.width) / (
                slope - amplitude / path.width
            )
            if value < memory - path.width:
                value = (current - amplitude) / slope
            elif value > memory + path.width:
                value = (current + amplitude) / slope
        memory = (
            value
            if memory is None
            else min(value + path.width, max(value - path.width, memory))
        )
        output[i] = value
    return output


def build_levels(streams, timeline, parent, tracker, settings, diagnostics):
    base, height, side, setup, rest = pilot_path_observations(
        streams, timeline, parent, tracker, settings
    )
    paths, rest_fits = {}, {}
    for model, width in PATHS:
        branch = branch_fraction(height, width)
        path = fit_path(height[setup], branch[setup], side[setup], model, width)
        residual = side - path.expected(height, branch)
        weight = rest_coupling(height[rest], residual[rest], path)
        paths[model, width] = path, residual, weight
        halves = np.array_split(np.arange(rest.start, rest.stop), 2)
        rest_fits[f"{model} · {width:g}"] = {
            "full_pre_setup_rest": weight,
            "pre_setup_rest_halves": [
                rest_coupling(height[half], residual[half], path) for half in halves
            ],
        }
    selected, joint_deltas = [base], {}
    for recipe, mode, fraction in VARIANTS.values():
        path, residual, weight = paths[recipe]
        effective = fraction * weight
        if mode == "one pass":
            delta = -effective * residual
        else:
            key = recipe, fraction
            if key not in joint_deltas:
                joint_deltas[key] = (
                    recover_height(height, side, path, effective) - height
                )
            delta = joint_deltas[key]
        if mode == "joint with rest anchor":
            delta = delta - np.nanmedian(delta[rest])
        active = (np.arange(len(height)) >= setup.stop) & np.isfinite(delta)
        selected.append(base + np.where(active, delta, 0.0))
    diagnostics.append(rest_fits)
    return np.column_stack(selected)


def simulation(extra_cases=()):
    """Compare exact model recovery with wrong coupling, path reversal and noise."""
    periods = [9.5, 7.3, 5, 3.1, 4, 2.4, 1.8, 2.1]
    ends = PROFILE_S[-1] + np.r_[0, np.cumsum(periods)]
    time = np.arange(0, ends[-1], 1 / HZ)
    phase = np.interp(time, ends, np.arange(len(ends)))
    reference = 0.5 + positions(time) / 8 + 0.24 * (1 - np.cos(2 * np.pi * phase))
    path = LateralPath(0.5, 0.4, 0.12, -0.02, 0.25, 0.096, 0)
    coupling = 0.5
    motion = 0.25 * np.sin(1.7 * time) + 0.12 * np.cos(2.4 * time)
    windows = (*FULL_HOLDS_S, *ADJUSTED_HOLDS_S)
    last = [(time >= end - 1) & (time < end) for _, end in windows]
    expected = np.array([np.median(reference[w]) for w in last])
    moving = time >= ends[0]
    directions = branch_fraction(reference, path.width)
    jitter = np.random.default_rng(42).normal(0, 0.01, (2, len(time)))
    cases = (
        ("matched path", 1, coupling, 0),
        ("coupling too low", 1, 0.35, 0),
        ("coupling too high", 1, 0.65, 0),
        ("reversed path", -1, coupling, 0),
        ("matched path with noise", 1, coupling, 1),
    )
    results = {}
    for name, direction, fitted_coupling, noise in (*cases, *extra_cases):
        height = reference + coupling * motion + noise * jitter[0]
        side = (
            path.expected(reference, direction * directions)
            + motion
            + noise * jitter[1]
        )
        single = height - fitted_coupling * (
            side - path.expected(height, branch_fraction(height, path.width))
        )
        joint = recover_height(height, side, path, fitted_coupling)
        results[name] = {}
        for label, estimate in (
            ("uncorrected", height),
            ("one pass", single),
            ("joint", joint),
        ):
            held = np.array([np.median(estimate[w]) for w in last])
            results[name][label] = {
                "worst_fourth_second_mae": max(
                    float(np.mean(abs(estimate[w] - reference[w]))) for w in last
                ),
                "worst_fourth_second_motion": max(
                    float(np.ptp(estimate[w])) for w in last
                ),
                "adjustment_gain": (
                    (held[2:] - held[:2]) / (expected[2:] - expected[:2])
                ).tolist(),
                "varying_pace_r": waveform(reference[moving], estimate[moving])[
                    "signed_r"
                ],
            }
    return results


def report(data, replay):
    diagnostics = []

    def build(streams, timeline, parent, tracker, settings):
        return build_levels(streams, timeline, parent, tracker, settings, diagnostics)

    pilots = read_pilots(
        data, replay, build, chronological=True, fixed_columns=range(len(METHODS))
    )
    earlier, _ = summarize(pilots, True, names=METHODS)
    later, rests = summarize(pilots, False, names=METHODS)
    selected = {
        mode: max(
            (name for name, (_, kind, _) in VARIANTS.items() if kind == mode),
            key=lambda n: earlier[n]["paced"]["r"],
        )
        for mode in ("one pass", "joint")
    }
    recipe, _, fraction = VARIANTS[selected["joint"]]
    selected["joint with rest anchor"] = next(
        name
        for name, spec in VARIANTS.items()
        if spec == (recipe, "joint with rest anchor", fraction)
    )
    for index, name in enumerate(METHODS):
        error = np.concatenate([rest["errors"][:, index] for rest in rests])
        movement = np.concatenate([rest["motion"][:, index] for rest in rests])
        later[name]["quiet_height_and_motion_pass"] = int(
            ((error <= PRIMARY) & (movement <= PRIMARY)).sum()
        )
        later[name]["uncued_pace"] = pace_in_pilot_rests(rests, index)
    return {
        "development_trials": sum(
            repeat < 5 for paced, _ in pilots for repeat, _ in paced
        ),
        "reserved_trials": sum(
            repeat >= 5 for paced, _ in pilots for repeat, _ in paced
        ),
        "selected_by_earlier_vernier_r": selected,
        "coupling_audit_by_pilot": diagnostics,
        "earlier": earlier,
        "reserved": later,
        "simulation": simulation(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
