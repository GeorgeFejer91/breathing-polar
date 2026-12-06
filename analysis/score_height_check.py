# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0", "pyxdf==1.17.5"]
# ///
"""Replay a marked Polar height check and score its subsequent reviewed holds."""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from polar_packet_readout import LOWER_SITE_LEVELS
from polar_rest_adjustment import cycle_height_adjustment
from pyxdf import load_xdf
from score_matched_posture import (
    QUIET_PEAK_MAX,
    VERNIER_MATCH_TOLERANCE,
    calibration_revision,
    load_posture,
    steady_output,
)
from score_wearer_control import (
    FLOAT_TOLERANCE,
    SIGNED_HOLD_S,
    continuous_output,
    interval,
    load_samples,
    plateau_reading,
    reference_complete,
)
from wearer_control_identity import (
    recording_fingerprint,
    sha256_file,
    verify_scoring_recording,
)
from wearer_control_markers import HEIGHT_CHECK_CONDITION, STREAM_TYPE, recorded_blocks

ANCHOR_LABELS = tuple(
    f"{level}-{stage}"
    for stage in ("setup", "check")
    for level in ("low-first", "high", "low-last")
)
TEST_LABELS = ("high-test", "low-test")
CAPTURE_S = 1.0
SOURCE = LOWER_SITE_LEVELS[-1]


@dataclass(frozen=True)
class HeightLimits:
    max_output_age_s: float
    max_posture_gap_s: float
    stable_posture_deg: float
    min_depth_change: float

    def __post_init__(self):
        if not (
            np.isfinite(list(asdict(self).values())).all()
            and self.max_output_age_s > 0
            and self.max_posture_gap_s > 0
            and self.stable_posture_deg >= 0
            and self.min_depth_change > 0
        ):
            raise ValueError("Supply finite coverage, posture and breath-depth limits")


def slices(rows, start, end):
    left, right = np.searchsorted(rows[:, 0], (start, end))
    return rows[left:right]


def reference_level(rows, start, end):
    time, levels = slices(rows, start, end)[:, :2].T
    result = plateau_reading(levels, reference_complete(time, levels, start, end))
    if (
        not result["complete"]
        or result["motion_range"] > QUIET_PEAK_MAX + FLOAT_TOLERANCE
    ):
        return None
    return result["level"]


def reviewed_window(event, start, end):
    return (
        event.get("airflow_verified") is True
        and bool(event.get("airflow_coverage"))
        and event["start_s"] <= start + FLOAT_TOLERANCE
        and event["end_s"] >= end - FLOAT_TOLERANCE
    )


def score_height_check(samples, block, posture, limits):
    report = {"block": block["name"], "marks": {}, "proposals": {}, "evaluation": {}}
    labels = (*ANCHOR_LABELS, *TEST_LABELS)
    reviewed = {label: [] for label in labels}
    for event in block.get("events", []):
        if event["kind"] == "hold" and event["label"] in reviewed:
            reviewed[event["label"]].append(event)
    missing = [label for label, events in reviewed.items() if len(events) != 1]
    if missing:
        return {
            **report,
            "reference_status": "missing_or_ambiguous_holds",
            "affected_labels": missing,
        }
    if SOURCE not in samples:
        return {**report, "reference_status": "missing_lower_site_output"}

    block_bounds = (block["start_s"], block["end_s"])
    events = {label: matches[0] for label, matches in reviewed.items()}
    for event in events.values():
        interval(event, samples["vernier"][:, 0], block_bounds)
    test_starts = {label: events[label]["start_s"] for label in TEST_LABELS}
    windows = {}
    previous_end = block_bounds[0]
    for label in ANCHOR_LABELS:
        event = events[label]
        start, end = event["start_mark_s"], event["end_mark_s"]
        if not (previous_end <= start <= end - CAPTURE_S <= end <= block_bounds[1]):
            return {**report, "reference_status": "invalid_operator_marks"}
        windows[label] = (end - CAPTURE_S, end)
        previous_end = end
    report["offset_ready_at_s"] = previous_end
    first_test, last_test = sorted(test_starts.values())
    if (
        first_test < previous_end
        or last_test < first_test + SIGNED_HOLD_S - FLOAT_TOLERANCE
    ):
        return {
            **report,
            "reference_status": "test_holds_overlap_or_start_before_offset",
        }
    for label, start in test_starts.items():
        windows[label] = (start, start + SIGNED_HOLD_S)

    if calibration_revision(samples, block_bounds[0], last_test + SIGNED_HOLD_S) == 0:
        return {**report, "reference_status": "calibration_changed"}

    native = samples[SOURCE]
    for label in ANCHOR_LABELS:
        start, end = windows[label]
        captured = slices(native, start, end)
        usable = len(captured) >= 2 and continuous_output(
            native, start, end, limits.max_output_age_s, include_end=False
        )
        report["marks"][label] = {
            "capture_s": [start, end],
            "polar_level": float(np.median(captured[:, 1])) if usable else None,
        }
    recorded = [row["polar_level"] for row in report["marks"].values()]
    if all(value is not None for value in recorded):
        midpoint, agrees = cycle_height_adjustment(
            recorded[:3], recorded[3:], QUIET_PEAK_MAX
        )
        report["proposals"] = {
            "single_low": {"offset": recorded[2] - recorded[5], "applied": True},
            "whole_cycle": {"offset": midpoint, "applied": True},
            "agreeing_cycle": {
                "offset": midpoint if agrees else 0.0,
                "applied": agrees,
            },
        }

    invalid = [
        label
        for label, (a, b) in windows.items()
        if not reviewed_window(events[label], a, b)
    ]
    if invalid:
        return {
            **report,
            "reference_status": "hold_review_incomplete",
            "affected_labels": invalid,
        }
    refs = {
        label: reference_level(samples["vernier"], a, b)
        for label, (a, b) in windows.items()
    }
    report["vernier_levels"] = refs
    if any(v is None for v in refs.values()):
        return {**report, "reference_status": "vernier_not_steady_or_missing"}

    angles = [slices(posture, a, b) for a, b in windows.values()]
    if any(
        len(rows) < 2
        or not np.isfinite(rows).all()
        or max(np.diff(np.r_[a, rows[:, 0], b]))
        > limits.max_posture_gap_s + FLOAT_TOLERANCE
        for rows, (a, b) in zip(angles, windows.values(), strict=True)
    ):
        return {**report, "reference_status": "posture_coverage_missing"}
    origin = np.median(angles[0][:, 1:], axis=0)
    distance = float(
        max(np.linalg.norm(np.concatenate(angles)[:, 1:] - origin, axis=1))
    )
    report["peak_posture_from_setup_deg"] = distance
    if distance > limits.stable_posture_deg + FLOAT_TOLERANCE:
        return {**report, "reference_status": "posture_changed"}

    setup, check = (
        [refs[label] for label in labels]
        for labels in (ANCHOR_LABELS[:3], ANCHOR_LABELS[3:])
    )
    vernier_depth = refs[TEST_LABELS[0]] - refs[TEST_LABELS[1]]
    if (
        min(
            vernier_depth,
            setup[1] - max(setup[0], setup[2]),
            check[1] - max(check[0], check[2]),
        )
        < limits.min_depth_change
    ):
        return {**report, "reference_status": "depth_not_confirmed"}

    readouts = {"emitted": native, "display": samples["display"]}
    for name, proposal in report["proposals"].items():
        readouts[name] = native + [0.0, proposal["offset"], 0.0]
    for label in TEST_LABELS:
        start, end = windows[label]
        clock, levels = slices(samples["vernier"], start, end)[:, :2].T
        report["evaluation"][label] = {
            name: steady_output(
                rows, (start, end), clock, levels, limits.max_output_age_s
            )
            for name, rows in readouts.items()
        }
    high, low = (report["evaluation"][label] for label in TEST_LABELS)
    report["depth_gain"] = {
        name: (high[name]["level"] - low[name]["level"]) / vernier_depth
        if high[name]["complete"] and low[name]["complete"]
        else None
        for name in readouts
    }
    matched = max(abs(np.subtract(check, setup))) <= VERNIER_MATCH_TOLERANCE
    return {
        **report,
        "reference_status": "matched_calibration_levels"
        if matched
        else "changed_calibration_levels",
    }


def verify_marks(xdf, marker_id, tolerance, xdf_sha, blocks):
    with recording_fingerprint(xdf) as sha:
        if sha != xdf_sha:
            raise ValueError("The operator XDF differs from the scored recording")
        streams, _ = load_xdf(
            str(xdf),
            synchronize_clocks=False,
            dejitter_timestamps=False,
            select_streams=[{"type": STREAM_TYPE, "source_id": marker_id}],
        )
    scheduled = [
        b
        for b in recorded_blocks(streams, marker_id, tolerance)
        if b["condition"] == HEIGHT_CHECK_CONDITION
    ]
    if len(blocks) != len(scheduled):
        raise ValueError("The review must retain each recorded height check block")
    for block, original in zip(blocks, scheduled, strict=True):
        if any(block[key] != original[key] for key in ("name", "start_s", "end_s")):
            raise ValueError("Height check block times differ from the operator XDF")
        marks = {
            (row["kind"], row["label"], row["start_mark_s"], row["end_mark_s"])
            for row in original["opportunities"]
        }
        reviewed = (*block["events"], *block.get("rejected_opportunities", []))
        reviewed_marks = {
            (
                event["kind"],
                event["label"],
                event["start_mark_s"],
                event["end_mark_s"],
            )
            for event in reviewed
        }
        if reviewed_marks != marks or len(reviewed) != len(original["opportunities"]):
            raise ValueError("Height check mark times differ from the operator XDF")


def score_files(
    xdf, samples, annotations, audit, reference, limits, *, marker_id, tolerance
):
    recording = verify_scoring_recording(samples, annotations, audit)
    if sha256_file(reference) != recording["reference_sha256"]:
        raise ValueError("The review reference CSV differs from the blinded export")
    if not annotations["recording"].get("posture_source_id"):
        raise ValueError("Height checks need the independently reviewed posture stream")
    blocks = [
        b for b in annotations["blocks"] if b["condition"] == HEIGHT_CHECK_CONDITION
    ]
    if not blocks:
        raise ValueError("The review contains no marked height checks")
    if not marker_id or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Supply the marker stream ID and clock tolerance")
    verify_marks(xdf, marker_id, tolerance, recording["xdf_sha256"], blocks)
    angles = load_posture(reference)
    observations = load_samples(samples)
    return {
        "recording": recording,
        "limits": asdict(limits),
        "height_checks": [
            score_height_check(observations, b, angles, limits) for b in blocks
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("xdf", "samples", "annotations", "export_audit", "reference"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--marker-source-id", required=True)
    for name in (
        "clock-tolerance-s",
        "max-output-age-s",
        "max-posture-gap-s",
        "stable-posture-deg",
        "min-depth-change",
    ):
        parser.add_argument("--" + name, type=float, required=True)
    args = parser.parse_args()
    try:
        limits = HeightLimits(
            args.max_output_age_s,
            args.max_posture_gap_s,
            args.stable_posture_deg,
            args.min_depth_change,
        )
        result = score_files(
            args.xdf,
            args.samples,
            json.loads(args.annotations.read_bytes()),
            json.loads(args.export_audit.read_bytes()),
            args.reference,
            limits,
            marker_id=args.marker_source_id,
            tolerance=args.clock_tolerance_s,
        )
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
