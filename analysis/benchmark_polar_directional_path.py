# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "matplotlib==3.10.8", "numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5",
#     "scikit-learn==1.8.0", "scipy==1.17.1", "threadpoolctl==3.6.0",
# ]
# ///
"""Check whether separate rising and falling tilt paths improve Polar feedback."""

import argparse
import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import read_pilots, summarize
from benchmark_marked_rest_offset import interval
from benchmark_packet_coupling import pace_in_pilot_rests
from benchmark_polar_pose_steps import HALF_STEP_METHOD, NAMES, pilot_readout
from benchmark_quiet_levels import PRIMARY
from benchmark_rotor_axis_setup import (
    ADJUSTED_HOLDS_S,
    FULL_HOLDS_S,
    PROFILE_S,
    positions,
)
from polar_play import play_readout
from polar_repeat_setup import HZ
from polar_stage_centers import components
from reconstruct_pilot_feedback import ROOT
from score_wearer_control import waveform
from threadpoolctl import threadpool_limits

WIDTHS = (0.06, 0.12, 0.24)
PATHS = (("shared", WIDTHS[1]), *product(("offset", "slope"), WIDTHS))
STRENGTHS = (0.5, 1.0)
VARIANTS = {
    f"{model} · {width:g} span direction width · {part} ×{strength:g}": (
        (model, width),
        part,
        strength,
    )
    for (model, width), part, strength in product(
        PATHS, ("whole path", "direction only", "repeat-confirmed path"), STRENGTHS
    )
    if model != "shared" or part == "whole path"
}
METHODS = (HALF_STEP_METHOD, *VARIANTS)


def branch_fraction(height, width):
    """Use a bounded memory of travel. A hold cannot move it toward either branch."""
    mixed = play_readout(height, width, 0.5)
    return np.clip(2 * (height - mixed) / width, -1, 1)


@dataclass(frozen=True)
class LateralPath:
    midpoint: float
    radius: float
    width: float
    offset: float
    slope: float
    branch_offset: float
    branch_slope: float

    def expected(self, height, branch):
        delta = height - self.midpoint
        return self.offset + self.slope * delta + self.directional(height, branch)

    def directional(self, height, branch):
        relative = np.clip((height - self.midpoint) / self.radius, -1, 1)
        return branch * (self.branch_offset + self.branch_slope * relative)

    def max_slope(self):
        return (
            abs(self.slope)
            + abs(self.branch_slope) / self.radius
            + (abs(self.branch_offset) + abs(self.branch_slope)) / self.width
        )


def fit_path(height, branch, sideways, mode, width):
    low, high = np.quantile(height, (0.05, 0.95))
    middle = (low + high) / 2
    radius = max(0.01, (high - low) / 2)
    delta = height - middle
    design = np.column_stack(
        (np.ones_like(delta), delta, branch, branch * np.clip(delta / radius, -1, 1))
    )
    columns = {"shared": 2, "offset": 3, "slope": 4}[mode]
    # Penalize only the extra direction-dependent terms learned from two breaths.
    penalty = np.diag([0, 0, 0.02, 0.02])[:columns, :columns]
    covariates = design[:, :columns]
    fit = np.linalg.lstsq(
        np.vstack((covariates, np.sqrt(len(height) * penalty))),
        np.r_[sideways, np.zeros(columns)],
        rcond=None,
    )[0]
    return LateralPath(middle, radius, width, *np.pad(fit, (0, 4 - columns)))


def coupling_weight(height, residual, path):
    h = height - height.mean()
    s = residual - residual.mean()
    denominator = s @ s + 0.03 * (h @ h + s @ s)
    max_slope = path.max_slope()
    limit = min(3.0, 0.75 / max_slope) if max_slope > 0 else 3.0
    return float(np.clip((h @ s) / max(denominator, 1e-10), -limit, limit))


def calibration_transfer(height, branch, sideways, mode, limit):
    """Fit each ten-second setup breath in turn, scoring the other breath only."""
    halves = np.split(np.arange(len(height)), 2)
    residuals = []
    for train, check in (halves, halves[::-1]):
        path = fit_path(height[train], branch[train], sideways[train], mode, limit)
        residuals.extend(sideways[check] - path.expected(height[check], branch[check]))
    return float(np.sqrt(np.mean(np.square(residuals))))


def pilot_path_observations(streams, timeline, parent, tracker, settings):
    base = pilot_readout(streams, timeline, parent, tracker, settings, [])[
        :, NAMES.index(HALF_STEP_METHOD)
    ]
    points, _ = components(tracker, timeline.packet, timeline.xyz, timeline.clock)
    scale = settings["gain"] * tracker.pause_gain
    height, side = scale * np.column_stack((points @ tracker.direction, points[:, 1])).T
    start = timeline.windows[settings["gain_setup_trial"] - 1][-2]
    setup = interval(timeline.clock, start, start + 20)
    rest = interval(timeline.clock, *timeline.periods["pre_baseline"])
    if setup.stop - setup.start != 20 * HZ or not np.isfinite(height[setup]).all():
        raise ValueError("Two complete Polar setup breaths are required")
    return base, height, side, setup, rest


def rest_coupling(height, residual, path):
    initial = np.column_stack((height, residual))
    size = 10 * HZ
    blocks = initial[: len(initial) // size * size].reshape(-1, size, 2)
    good = blocks[np.isfinite(blocks).all(axis=(1, 2))]
    if len(good) < 3:
        raise ValueError("Expected at least three complete early rest intervals")
    return coupling_weight(*np.median(good, axis=1).T, path)


def build_levels(streams, timeline, parent, tracker, settings, diagnostics):
    base, height, side, setup, rest = pilot_path_observations(
        streams, timeline, parent, tracker, settings
    )
    branches = {width: branch_fraction(height, width) for width in WIDTHS}
    candidates, details = {}, {}
    for mode, width in PATHS:
        branch = branches[width]
        path = fit_path(height[setup], branch[setup], side[setup], mode, width)
        residual = side - path.expected(height, branch)
        weight = rest_coupling(height[rest], residual[rest], path)
        steady_limit = path.max_slope()
        active = (np.arange(len(height)) >= setup.stop) & np.isfinite(residual)
        transfer = calibration_transfer(
            height[setup], branch[setup], side[setup], mode, width
        )
        candidates[(mode, width), "whole path"] = np.where(
            active, -weight * residual, 0.0
        )
        candidates[(mode, width), "direction only"] = np.where(
            active, weight * path.directional(height, branch), 0.0
        )
        confirmed = (
            mode != "shared"
            and transfer
            < details[f"shared · {WIDTHS[1]:g}"]["setup_transfer_rmse_spans"]
        )
        candidates[(mode, width), "repeat-confirmed path"] = np.where(
            active & confirmed, -weight * residual, 0.0
        )
        details[f"{mode} · {width:g}"] = {
            "setup_transfer_rmse_spans": transfer,
            "repeat_confirmed": confirmed,
            "sideways_coupling": weight,
            "expected_side_difference_at_midpoint": 2 * path.branch_offset,
            "maximum_level_slope_change": abs(weight) * steady_limit,
        }
    diagnostics.append(details)
    return np.column_stack(
        (
            base,
            *(
                base + strength * candidates[recipe, part]
                for recipe, part, strength in VARIANTS.values()
            ),
        )
    )


def simulation(selected):
    """Generated box plateaus, 0.06-span adjustments and changing cycle durations."""
    periods = [9.5, 7.3, 5, 3.1, 4, 2.4, 1.8, 2.1]
    ends = PROFILE_S[-1] + np.r_[0, np.cumsum(periods)]
    time = np.arange(0, ends[-1], 1 / HZ)
    phase = np.interp(time, ends, np.arange(len(ends)))
    reference = 0.5 + positions(time) / 8 + 0.24 * (1 - np.cos(2 * np.pi * phase))
    setup = 0.5 - 0.45 * np.cos(2 * np.pi * np.arange(200) / 100)
    quiet = np.linspace(-0.15, 0.15, 20)
    disturbance = np.interp(
        time,
        [0, 5, 6, 11, 12, 18, 19, 26, 28, 29],
        [0, 0, 0.18, 0.18, -0.12, -0.12, 0, 0, 0.12, 0],
    )
    disturbance += 0.12 * np.sin(2.4 * np.maximum(time - ends[0], 0))
    width = WIDTHS[1]

    def lateral(height, sign):
        return 0.2 * (height - 0.5) + sign * (
            0.10 + 0.08 * (height - 0.5)
        ) * branch_fraction(height, width)

    training = lateral(setup, 1)
    windows = (*FULL_HOLDS_S, *ADJUSTED_HOLDS_S)
    last = [(time >= end - 1) & (time < end) for _, end in windows]
    expected = np.array([np.median(reference[w]) for w in last])
    moving = time >= ends[0]
    results = {}
    for scenario, sign, motion in (
        ("clean", 1, 0),
        ("same loop", 1, disturbance),
        ("loop reversed", -1, disturbance),
    ):
        height = reference + motion
        side = lateral(reference, sign) + 2.0 * motion
        by_method = {HALF_STEP_METHOD: height}
        for name in selected:
            (mode, size), part, strength = VARIANTS[name]
            path = fit_path(setup, branch_fraction(setup, size), training, mode, size)
            rest_level = 0.5 + quiet
            residual = 2.0 * quiet - path.expected(rest_level, np.zeros_like(quiet))
            weight = coupling_weight(rest_level, residual, path)
            branch = branch_fraction(height, size)
            if part == "direction only":
                by_method[name] = height + strength * weight * path.directional(
                    height, branch
                )
            else:
                setup_branch = branch_fraction(setup, size)
                supported = part == "whole path" or calibration_transfer(
                    setup, setup_branch, training, mode, size
                ) < calibration_transfer(setup, setup_branch, training, "shared", size)
                change = side - path.expected(height, branch) if supported else 0
                by_method[name] = height - strength * weight * change
        results[scenario] = {}
        for name, estimate in by_method.items():
            held = np.array([np.median(estimate[w]) for w in last])
            results[scenario][name] = {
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
        label: max(
            (
                name
                for name, ((mode, _), part, _) in VARIANTS.items()
                if filter_methods(mode, part)
            ),
            key=lambda n: earlier[n]["paced"]["r"],
        )
        for label, filter_methods in (
            ("shared", lambda mode, part: mode == "shared"),
            (
                "directional",
                lambda mode, part: mode != "shared" and part == "whole path",
            ),
            ("direction_only", lambda mode, part: part == "direction only"),
            ("repeat_confirmed", lambda mode, part: part == "repeat-confirmed path"),
        )
    }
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
        "earlier": earlier,
        "reserved": later,
        "setup_by_pilot": diagnostics,
        "simulation": simulation(selected.values()),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
