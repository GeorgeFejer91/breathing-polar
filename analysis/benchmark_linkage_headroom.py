# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0"]
# ///
"""Measure centered travel, depth transfer and reversal loss in virtual drives."""

import argparse
import json
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_circumference_linkage import (
    MIN_SETUP_ANGLE_DEG,
    ROTOR_RADIUS_MM,
    SETUP_S,
    STYLES,
    load_trials,
    median_or_none,
    robust_span,
    rotor_readout,
    score_breaths,
)
from benchmark_optical_linkage import transmitted_travel

CHEST_WEIGHT = 0.25
MIN_SETUP_TRAVEL_MM = ROTOR_RADIUS_MM * np.deg2rad(MIN_SETUP_ANGLE_DEG)
CENTER_ERROR_MM = 0.5


@dataclass(frozen=True)
class Drive:
    near_reduction: float
    far_reduction: float
    knee_mm: float
    neutral_mm: float
    half_range_mm: float

    def position(self, tape):
        distance = np.abs(tape)
        return self.neutral_mm + np.sign(tape) * (
            np.minimum(distance, self.knee_mm) / self.near_reduction
            + np.maximum(0, distance - self.knee_mm) / self.far_reduction
        )

    def distance(self, position):
        shifted = position - self.neutral_mm
        distance = np.abs(shifted)
        knee_travel = self.knee_mm / self.near_reduction
        return np.sign(shifted) * (
            np.minimum(distance, knee_travel) * self.near_reduction
            + np.maximum(0, distance - knee_travel) * self.far_reduction
        )


def motion_limits(setup, recordings):
    percentile_ranges = np.asarray(
        [np.quantile(row, [0.05, 0.95]) for row in recordings]
    )
    return (
        np.quantile(setup, [0.05, 0.95]),
        np.asarray([percentile_ranges[:, 0].min(), percentile_ranges[:, 1].max()]),
        np.asarray([min(map(np.min, recordings)), max(map(np.max, recordings))]),
    )


def range_result(drive, limits):
    setup, central, full = drive.position(np.asarray(limits))
    reserve = drive.half_range_mm + full * np.asarray([1, -1])
    return {
        "visible_setup": bool(np.ptp(setup) >= MIN_SETUP_TRAVEL_MM),
        "central_range": bool(np.max(np.abs(central)) <= drive.half_range_mm),
        "full_range": bool(np.min(reserve) >= 0),
        "lower_reserve_mm": float(reserve[0]),
        "upper_reserve_mm": float(reserve[1]),
    }


def coverage(drive, trials):
    return summarize_ranges([range_result(drive, limits) for _, _, limits in trials])


def summarize_ranges(rows):
    return {
        "full_range": sum(row["full_range"] for row in rows),
        "full_range_and_setup": sum(
            row["full_range"] and row["visible_setup"] for row in rows
        ),
        "central_range_and_setup": sum(
            row["central_range"] and row["visible_setup"] for row in rows
        ),
        "full_range_and_setup_with_center_error": sum(
            row["visible_setup"]
            and min(row["lower_reserve_mm"], row["upper_reserve_mm"]) >= CENTER_ERROR_MM
            for row in rows
        ),
        "median_lower_reserve_mm": median_or_none(
            [r["lower_reserve_mm"] for r in rows]
        ),
        "median_upper_reserve_mm": median_or_none(
            [r["upper_reserve_mm"] for r in rows]
        ),
    }


def choose_drive(options, development):
    def rank(drive):
        scores = coverage(drive, development)
        return (
            -scores["full_range_and_setup"],
            -scores["central_range_and_setup"],
            drive.far_reduction,
            abs(drive.neutral_mm),
            drive.near_reduction,
            drive.knee_mm,
        )

    return min(options, key=rank)


def designs(development):
    offsets = (0, -2.5, 2.5)
    linear = tuple(product((2, 3, 4, 5, 6), offsets))
    return {
        "centered_4_to_1": Drive(4, 4, 0, 0, 7.5),
        "linear_15_mm": choose_drive(
            (Drive(r, r, 0, o, 7.5) for r, o in linear), development
        ),
        "linear_30_mm": choose_drive(
            (Drive(r, r, 0, o, 15.0) for r, o in linear), development
        ),
        "progressive_15_mm": choose_drive(
            (
                Drive(near, far, knee, offset, 7.5)
                for near, far, knee, offset in product(
                    (1, 1.5, 2, 3), (4, 6, 8, 10, 12, 16), (2, 3, 4, 6, 8), offsets
                )
            ),
            development,
        ),
    }


def prepare(directory):
    cohorts = {"development": [], "held_out": []}
    for participant, trials in load_trials(directory):
        time = trials["norm"][0]
        traces = {
            name: CHEST_WEIGHT * c + (1 - CHEST_WEIGHT) * w
            for name, (_, c, w, _) in trials.items()
        }
        center = np.median(traces["norm"][time < SETUP_S])
        centered = {name: trace - center for name, trace in traces.items()}
        limits = motion_limits(centered["norm"][time < SETUP_S], centered.values())
        cohorts["development" if participant % 3 == 0 else "held_out"].append(
            (trials, centered, limits)
        )
    return cohorts


def setup_drive(setup, ratios, half_range_mm, neutral_mm):
    first = setup / 2
    if np.max(np.abs(first)) > half_range_mm:
        return None
    estimate = rotor_readout(first, 0, 10, 0)
    seen_span = 2 * robust_span(estimate[np.isfinite(estimate)])
    feasible = [ratio for ratio in ratios if seen_span / ratio >= MIN_SETUP_TRAVEL_MM]
    if not feasible:
        return None
    ratio = max(feasible)
    return Drive(ratio, ratio, 0, neutral_mm, half_range_mm)


def step_response(drive, play_mm, reversal_mm):
    levels = np.asarray(
        [0, reversal_mm, 0, 12, 12 - reversal_mm, 12, -12, -12 + reversal_mm, -12]
    )
    position = drive.position(levels)
    if np.max(np.abs(position)) > drive.half_range_mm:
        return None
    travel = transmitted_travel(np.repeat(position, 400), play_mm, relaxation=0)
    trace = drive.distance(rotor_readout(travel, 0, 10, 0)).reshape(-1, 400)
    steady = np.median(trace[:, 300:], axis=1)
    reversals = (steady[[1, 3, 7]] - steady[[2, 4, 6]]) / reversal_mm
    return {
        "middle_reversal_gain": float(reversals[0]),
        "outer_reversal_gain": float(np.min(reversals[1:])),
        "max_hold_drift_mm": float(np.max(np.ptp(trace[[3, 6], 100:], axis=1))),
        "max_outer_hold_error_mm": float(
            np.max(np.abs(levels[[3, 6]] - steady[[3, 6]]))
        ),
    }


def feedback_scores(drive, trials, tape, play_mm, *, packet_samples=10):
    output = {
        style: drive.distance(
            rotor_readout(
                transmitted_travel(drive.position(trace), play_mm, relaxation=0),
                0,
                packet_samples,
                0,
            )
        )
        for style, trace in tape.items()
    }
    time, _, _, volume = trials["norm"]
    initial = (time < SETUP_S) & np.isfinite(output["norm"])
    scale = robust_span(output["norm"][initial])
    reference_setup = [v for _, b, v in volume if time[b] <= SETUP_S]
    reference_scale = (
        robust_span(np.concatenate(reference_setup)) if reference_setup else 0
    )
    if min(scale, reference_scale) <= 1e-10:
        return None
    return {
        style: score_breaths(
            time,
            output[style],
            [
                row
                for row in breaths
                if time[row[0]] >= (SETUP_S if style == "norm" else 0.36)
            ],
            scale,
            reference_scale,
        )
        for style, (time, _, _, breaths) in trials.items()
    }


def waveform_summary(trials, play_mm):
    rows = [
        feedback_scores(drive, data, tape, play_mm) for drive, (data, tape, _) in trials
    ]
    by_style = {
        style: [row[style] for row in rows if row is not None] for style in STYLES
    }
    return {
        style: {
            "recordings_scored": sum(row["median_r"] is not None for row in scores),
            **{
                key: median_or_none(
                    [row[key] for row in scores if row[key] is not None]
                )
                for key in ("median_r", "rise_gain", "fall_gain", "peak_phase_locking")
            },
        }
        for style, scores in by_style.items()
    }


def preset_summary(trials, ratios, half_range, offset):
    fitted = []
    for row in trials:
        data, tape, _ = row
        setup = tape["norm"][data["norm"][0] < SETUP_S]
        drive = setup_drive(setup, ratios, half_range, offset)
        if drive is not None:
            fitted.append((drive, row, range_result(drive, row[2])))
    in_range = [
        (drive, row)
        for drive, row, fit in fitted
        if fit["visible_setup"] and fit["full_range"]
    ]
    return {
        "setup_drives_selected": len(fitted),
        "ratios_selected": {
            str(r): sum(d.far_reduction == r for d, _, _ in fitted) for r in ratios
        },
        "coverage": summarize_ranges([fit for _, _, fit in fitted]),
        "covered_waveforms": {
            str(play): waveform_summary(in_range, play) for play in (0.0, 0.10, 0.25)
        },
    }


def run(directory):
    cohorts = prepare(directory)
    development, held_out = cohorts["development"], cohorts["held_out"]
    options = designs(development)
    matched = [
        row
        for row in held_out
        if all(
            fits["full_range"] and fits["visible_setup"]
            for fits in (range_result(drive, row[2]) for drive in options.values())
        )
    ]
    return {
        "held_out_count": len(held_out),
        "matched_waveform_wearers": len(matched),
        "setup_presets": {
            str(width): {
                name: preset_summary(rows, ratios, width / 2, offset)
                for name, rows in cohorts.items()
            }
            for width, ratios, offset in ((30, (2, 3), 0), (40, (2, 3, 4), -2.5))
        },
        "drives": {
            name: {
                "drive": asdict(drive),
                "development": coverage(drive, development),
                "held_out": coverage(drive, held_out),
                "reversal_0_5_mm": {
                    str(play): step_response(drive, play, 0.5)
                    for play in (0.0, 0.05, 0.10, 0.25)
                },
                "matched_waveforms": {
                    str(play): waveform_summary([(drive, row) for row in matched], play)
                    for play in (0.0, 0.10, 0.25)
                },
            }
            for name, drive in options.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset", type=Path, help="PhysioNet 1.0.0 root with checksum manifest"
    )
    args = parser.parse_args()
    print(json.dumps(run(args.dataset), indent=2, allow_nan=False))
