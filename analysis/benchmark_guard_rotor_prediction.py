# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "matplotlib==3.10.8",
#     "numpy==2.4.2",
#     "pandas==3.0.1",
#     "pyxdf==1.17.4",
#     "scikit-learn==1.8.0",
#     "scipy==1.17.0",
#     "threadpoolctl==3.6.0",
# ]
# ///
"""Limit rotor timing predictions when its offset makes the motion uncertain."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_circumference_linkage import score_breaths
from benchmark_linkage_packets import depth_trials
from benchmark_rotor_sensor_offset import (
    OFFSETS,
    PHASES,
    SOURCE_HZ,
    UPDATE_HZ,
    bench_motion,
    measured_kinematics,
    replay_motion,
)
from benchmark_straight_back_packets import sustained_starts
from threadpoolctl import threadpool_limits

LIMITS = (0.01, 0.025, 0.05)
STEP_MM = 0.48
ANCHORS = np.array([-4, 0, 4])
OFFSET_ERRORS_MM = ((0.0, 0.0), (3.0, 0.0), (0.0, -3.0))


def agreed_increment(*predictions):
    values = np.stack(predictions)
    direction = np.sign(values[0])
    agreement = (np.sign(values) == direction).all(axis=0)
    return np.where(agreement, direction * np.min(abs(values), axis=0), 0.0)


def guarded_readouts(raw, fitted, corrected, span):
    """Use the raw measured level as the starting point for every output."""
    direct, short = raw.T
    lead = np.where(np.isfinite(short), short - direct, 0.0)
    model_lead = fitted[:, 1] - fitted[:, 0]
    corrected_lead = corrected[:, 1] - corrected[:, 0]
    mismatch = np.maximum(abs(fitted[:, 0] - direct), abs(corrected[:, 0] - direct))
    mismatch = np.where(np.isfinite(mismatch), mismatch, np.inf)
    return {
        "last 30 ms": direct,
        "short lead": short,
        "half short lead": direct + 0.5 * lead,
        "agree with motion fit": direct + agreed_increment(lead, model_lead),
        "agree with both corrections": direct
        + agreed_increment(lead, model_lead, corrected_lead),
        **{
            f"height disagreement {fraction:.1%}": direct
            + lead * np.clip(1 - mismatch / (fraction * span), 0, 1)
            for fraction in LIMITS
        },
    }


def readouts(feedback, span):
    for location in OFFSETS:
        raw = feedback[location]
        yield (
            location,
            guarded_readouts(
                raw,
                feedback.get(f"{location}, motion fit", raw),
                feedback.get(f"{location}, corrected", raw),
                span,
            ),
        )


def score_steps(time, moved, control, on_axle):
    rows = []
    for start, direction in ((6.0, -1), (16.0, 1)):
        before = (time >= start - 1) & (time < start)
        after = (time >= start) & (time < start + 4)
        fast = after & (time < start + 1)
        tail = after & (time >= start + 3)
        if not all(
            np.isfinite(trace[before | after]).all()
            for trace in (moved, control, on_axle)
        ):
            raise ValueError("Missing simulated feedback around a matched reversal")
        expected = direction * (moved - np.median(moved[before]))
        quiet = abs(control - np.median(control[before]))
        consecutive = sustained_starts(expected[fast] >= STEP_MM / 2, 3)
        rows.append(
            {
                "within_second": bool(len(consecutive)),
                "confirmation_s": float(time[fast][consecutive[0] + 2] - start)
                if len(consecutive)
                else None,
                "settled_step_mm": float(np.median(expected[tail])),
                "overshoot_mm": float(max(0, np.max(expected[fast]) - STEP_MM)),
                "opposite_movement_mm": float(max(0, -np.min(expected[fast]))),
                "false_control_step": bool(
                    len(sustained_starts(quiet[after] >= STEP_MM / 2, 3))
                ),
                "last_second_range_mm": float(np.ptp(moved[tail])),
                "discrepancy_from_axle_mm": float(
                    np.max(abs(moved[fast] - on_axle[fast]))
                ),
            }
        )
    return rows


def bench():
    results = {}
    for speed, error in product((0.15, 0.5), OFFSET_ERRORS_MM):
        time, moved = bench_motion(speed, reversal_mm=STEP_MM)
        _, control = bench_motion(speed, reversal_mm=0)
        summary = {}
        for phase in PHASES:
            clock, moved_levels = replay_motion(
                time, moved, ANCHORS, phase, offset_error=error
            )
            _, controls = replay_motion(
                time, control, ANCHORS, phase, offset_error=error
            )
            moved_modes = dict(readouts(moved_levels, np.ptp(ANCHORS)))
            still_modes = dict(readouts(controls, np.ptp(ANCHORS)))
            for location, modes in moved_modes.items():
                for name, result in modes.items():
                    rows = score_steps(
                        clock,
                        1.5 * result,
                        1.5 * still_modes[location][name],
                        1.5 * moved_modes["on axle"][name],
                    )
                    summary.setdefault(location, {}).setdefault(name, []).extend(rows)
        results[f"{speed:g} s · offset error {error[0]:g},{error[1]:g} mm"] = {
            location: {
                name: {
                    "steps": len(rows),
                    "seen_by_one_second": sum(row["within_second"] for row in rows),
                    "false_controls": sum(row["false_control_step"] for row in rows),
                    "minimum_settled_step_mm": min(
                        row["settled_step_mm"] for row in rows
                    ),
                    **{
                        label: max(row[label] for row in rows)
                        for label in (
                            "overshoot_mm",
                            "opposite_movement_mm",
                            "last_second_range_mm",
                            "discrepancy_from_axle_mm",
                        )
                    },
                }
                for name, rows in modes.items()
            }
            for location, modes in summary.items()
        }
    return results


def compare_tapes(time, travel, drive, anchors, references):
    motion = measured_kinematics(travel)
    span = float(np.ptp(drive.distance(anchors)))
    scores = {}
    for phase in PHASES:
        _, feedback = replay_motion(time - time[0], motion, anchors, phase)
        for location, modes in readouts(feedback, np.ptp(anchors)):
            for name, emitted in modes.items():
                trace = drive.distance(
                    np.repeat(emitted, SOURCE_HZ // UPDATE_HZ)[: len(time)]
                )
                for reference, (breaths, reference_span) in references.items():
                    scores.setdefault((location, name), {}).setdefault(
                        reference, []
                    ).append(score_breaths(time, trace, breaths, span, reference_span))
    return scores


def report(directory):
    return {
        "bench": bench(),
        "tapes_against_airflow": depth_trials(directory, compare_method=compare_tapes),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        print(json.dumps(report(args.data), indent=2, allow_nan=False))
