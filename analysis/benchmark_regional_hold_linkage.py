# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Test fixed mixtures of recorded upper and lower torso expansion during holds."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_combined_linkage import all_scored, collect, matched_rotors, summarize
from benchmark_optical_linkage import path_lengths
from benchmark_optical_packet_lead import hold_scores
from benchmark_optical_placement import shape_frame, window
from score_wearer_control import hold
from threadpoolctl import threadpool_limits

UPPER_WEIGHTS = {
    "lower only": 0,
    "25% upper": 0.25,
    "50% upper": 0.5,
    "75% upper": 0.75,
    "upper only": 1,
}
LEVEL_TOLERANCE = 0.10


def layouts(grid, selection):
    paths = path_lengths(grid)
    frame = shape_frame(grid[:, 1:3, 1:3])
    upper = (paths["cross_1"] + paths["cross_2"]) / 2
    lower = (paths["cross_3"] + paths["cross_4"]) / 2
    for name in ("along_2", *UPPER_WEIGHTS):
        if selection is None or name in selection:
            if name == "along_2":
                length = paths[name]
            else:
                weight = UPPER_WEIGHTS[name]
                length = weight * upper + (1 - weight) * lower
            yield name, length, frame


def level_window(time, reference, estimate, start, stop):
    within = window(time, start, stop)
    ref, pred = reference[within], estimate[within]
    measured = hold(time[within], ref, pred)
    if measured["coverage"] != 1 or len(ref) < 39:
        return None
    center = float(np.median(ref))
    if measured["reference_motion_range"] > LEVEL_TOLERANCE or 0.35 < center < 0.65:
        return None
    return {
        "target": "high" if center >= 0.65 else "low",
        "mae": measured["level_mae"],
        "excess_range": measured["output_motion_range"]
        - measured["reference_motion_range"],
        "opposite_level": bool((np.median(pred) - 0.5) * (center - 0.5) < 0),
        "passes": bool(
            measured["level_mae"] <= LEVEL_TOLERANCE
            and measured["output_motion_range"] <= LEVEL_TOLERANCE
        ),
    }


def score_held_levels(time, reference, estimate, start, stop):
    result = hold_scores(time, reference, estimate, start, stop)
    result["early"] = level_window(time, reference, estimate, start + 1.5, start + 5.5)
    result["late"] = (
        level_window(time, reference, estimate, stop - 5.5, stop - 1.5)
        if stop - start >= 11
        else None
    )
    return result


def window_summary(scored):
    report = {}
    for portion in ("early", "late"):
        rows = [row[portion] for *_, row in scored if row[portion] is not None]
        report[portion] = {
            "qualified_high": sum(row["target"] == "high" for row in rows),
            "qualified_low": sum(row["target"] == "low" for row in rows),
            "passes": sum(row["passes"] for row in rows),
            "passed_high": sum(
                row["passes"] and row["target"] == "high" for row in rows
            ),
            "passed_low": sum(row["passes"] and row["target"] == "low" for row in rows),
            "opposite_level": sum(row["opposite_level"] for row in rows),
            "median_mae": float(np.median([row["mae"] for row in rows]))
            if rows
            else None,
        }
    return report


def summarize_regional(rows, *, irregular):
    rows = list(rows)
    details = summarize(rows, irregular=irregular)
    if not irregular:
        for name in details:
            details[name]["held_levels"] = window_summary(
                [r for r in rows if r[0] == name]
            )
    return details


def report(holds, irregular):
    traces = {
        kind: collect(
            archive,
            kind,
            bundle=18,
            tail_samples=3,
            layouts=layouts,
            hold_scorer=score_held_levels,
        )
        for kind, archive in (("holds", holds), ("irregular", irregular))
    }
    raw = {}
    paired = {}
    for kind, trials in traces.items():
        is_irregular = kind == "irregular"
        raw[kind] = summarize_regional(
            all_scored(trials, lambda _: True), irregular=is_irregular
        )
        paired[kind] = {
            name: matched_rotors(
                trials,
                lambda _: True,
                name,
                irregular=is_irregular,
                summarize_result=summarize_regional,
            )
            for name in UPPER_WEIGHTS
        }
    return {
        "packet_ms": 180,
        "trailing_ms": 30,
        "unmatched": raw,
        "matched_to_single_longitudinal": paired,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("holds", type=Path)
    cli.add_argument("irregular", type=Path)
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.holds, args.irregular), indent=2, allow_nan=False))
