# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0", "pyxdf==1.17.5"]
# ///
"""Score matched depth, posture and combined attempts from one wearer recording."""

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import asdict, dataclass, fields
from itertools import combinations
from pathlib import Path

import numpy as np
from polar_rest_adjustment import REST_GAIN_EPOCH
from score_wearer_control import (
    FLOAT_TOLERANCE,
    SOURCES,
    continuous_output,
    interval,
    load_samples,
    reference_complete,
)
from wearer_control_identity import sha256_file, verify_scoring_recording
from wearer_control_markers import ISOLATED_MATCH_ROLES, MATCH_ROLES, POSTURE_LABELS

ENDPOINT_S = 0.5
QUIET_STEP_MAX = 0.05
QUIET_PEAK_MAX = 0.10
VERNIER_MATCH_TOLERANCE = 0.05


@dataclass(frozen=True)
class MatchLimits:
    max_output_age_s: float
    max_posture_gap_s: float
    stable_posture_deg: float
    min_posture_change_deg: float
    min_depth_change: float

    def __post_init__(self):
        if not (
            np.isfinite(list(asdict(self).values())).all()
            and self.max_output_age_s > 0
            and self.max_posture_gap_s > 0
            and 0 <= self.stable_posture_deg < self.min_posture_change_deg
            and self.min_depth_change > QUIET_STEP_MAX
        ):
            raise ValueError(
                "Supply valid, distinct posture thresholds and positive coverage limits"
            )


def load_posture(path):
    axes = {name: [] for name in POSTURE_LABELS}
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = csv.DictReader(file)
        if rows.fieldnames != ["time_s", "source", "value"]:
            raise ValueError("Expected the blinded reference CSV")
        for row in rows:
            if row["source"] in axes:
                value = float(row["value"]) if row["value"] else np.nan
                axes[row["source"]].append((float(row["time_s"]), value))
    forward, lateral = (
        np.asarray(axis, dtype=float).reshape(-1, 2) for axis in axes.values()
    )
    if not (
        len(forward)
        and np.array_equal(forward[:, 0], lateral[:, 0])
        and np.isfinite(forward[:, 0]).all()
        and np.all(np.diff(forward[:, 0]) > 0)
    ):
        raise ValueError(
            "Both independent posture channels need the same increasing native timestamps"
        )
    return np.column_stack((forward, lateral[:, 1]))


def select(rows, start, end):
    t = rows[:, 0]
    return rows[(t >= start - FLOAT_TOLERANCE) & (t <= end + FLOAT_TOLERANCE)]


def endpoints(rows, start, end):
    time, values = rows[:, 0], rows[:, 1:]
    first = time < start + ENDPOINT_S - FLOAT_TOLERANCE
    last = time > end - ENDPOINT_S + FLOAT_TOLERANCE
    if first.sum() < 2 or last.sum() < 2:
        return None
    return values[first].mean(axis=0), values[last].mean(axis=0)


def output_measures(raw, bounds, belt, belt_anchor, belt_step, role, max_age):
    start, end = bounds
    rows = select(raw, start, end)
    result = {
        "logged_frames": len(rows),
        "clipped_frames": int(rows[:, 2].sum()),
        "continuous": False,
        "settled_step": None,
        "settled_height_error": None,
        "control_gain": None,
        "direction_correct": None,
        "settled_false_step": None,
        "peak_false_movement": None,
    }
    if not continuous_output(
        raw, start + FLOAT_TOLERANCE, end - FLOAT_TOLERANCE, max_age
    ):
        return result
    anchors = endpoints(rows, start, end)
    if anchors is None or not np.isfinite(rows[:, 1]).all():
        return result
    initial, settled = (float(level[0]) for level in anchors)
    step = settled - initial
    result.update(
        continuous=True,
        settled_step=step,
        settled_height_error=settled - (belt_anchor + belt_step),
    )
    if role != "posture":
        result.update(
            control_gain=step / belt_step, direction_correct=step * belt_step > 0
        )
    else:
        belt_change = np.interp(rows[:, 0], belt[:, 0], belt[:, 1]) - belt_anchor
        result.update(
            settled_false_step=step - belt_step,
            peak_false_movement=float(np.max(abs(rows[:, 1] - initial - belt_change))),
        )
    return result


def calibration_revision(samples, start, end):
    if REST_GAIN_EPOCH not in samples:
        return None
    epochs = samples[REST_GAIN_EPOCH]
    first, last = np.searchsorted(epochs[:, 0], [start, end], side="right") - 1
    if first < 0 or first != last or epochs[first, 1] <= 0:
        return 0
    return int(epochs[first, 1])


def score_attempt(samples, block, posture, limits):
    result = {"block": block["name"], "outputs": {}}
    events = [
        event for event in block.get("events", []) if event["kind"] == "posture_match"
    ]
    if len(events) != 1:
        status = (
            "review_rejected"
            if not events and block.get("rejected_opportunities")
            else "review_missing_or_ambiguous"
        )
        return {**result, "reference_status": status}
    event = events[0]
    time, ref, _ = samples["vernier"].T
    bounds, _ = interval(event, time, (block["start_s"], block["end_s"]))
    start, end = bounds
    result.update(
        start_s=start,
        end_s=end,
        rest_gain_revision=calibration_revision(samples, start, end),
    )
    if event.get("airflow_verified") is not True:
        return {**result, "reference_status": "airflow_unverified"}
    if end - start <= 2 * ENDPOINT_S:
        return {**result, "reference_status": "episode_too_short"}
    angle = select(posture, start, end)
    angle_anchors = endpoints(angle, start, end)
    if (
        angle_anchors is None
        or not np.isfinite(angle).all()
        or np.max(np.diff(np.r_[start, angle[:, 0], end]))
        > limits.max_posture_gap_s + FLOAT_TOLERANCE
    ):
        return {**result, "reference_status": "posture_coverage_missing"}
    belt = select(np.column_stack((time, ref)), start, end)
    belt_anchors = endpoints(belt, start, end)
    if belt_anchors is None or not reference_complete(
        belt[:, 0], belt[:, 1], start, end
    ):
        return {**result, "reference_status": "vernier_coverage_missing"}

    orientation_before, orientation_after = angle_anchors
    angle_step = orientation_after - orientation_before
    posture_step = float(np.linalg.norm(angle_step))
    posture_peak = float(
        np.max(np.linalg.norm(angle[:, 1:] - orientation_before, axis=1))
    )
    belt_before, belt_after = (float(value[0]) for value in belt_anchors)
    belt_step = belt_after - belt_before
    belt_peak = float(np.max(abs(belt[:, 1] - belt_before)))
    result.update(
        initial_posture_deg=orientation_before.tolist(),
        posture_step_vector_deg=angle_step.tolist(),
        posture_step_deg=posture_step,
        posture_peak_deg=posture_peak,
        initial_vernier=belt_before,
        vernier_step=belt_step,
        vernier_peak_from_entry=belt_peak,
    )
    role = block["matched_posture"]["role"]
    if role == "posture":
        confirmed = (
            posture_step >= limits.min_posture_change_deg
            and abs(belt_step) <= QUIET_STEP_MAX
            and belt_peak <= QUIET_PEAK_MAX
        )
    else:
        posture_as_planned = (
            posture_peak <= limits.stable_posture_deg
            if role == "depth"
            else posture_step >= limits.min_posture_change_deg
        )
        confirmed = posture_as_planned and abs(belt_step) >= limits.min_depth_change
    result["reference_status"] = "confirmed" if confirmed else "mixed_or_unachieved"
    if confirmed:
        result["outputs"] = {
            name: output_measures(
                samples[name],
                bounds,
                belt,
                belt_before,
                belt_step,
                role,
                limits.max_output_age_s,
            )
            for name in SOURCES[1:]
        }
    return result


def reference_status(attempts, roles):
    if any(role not in attempts for role in roles):
        return "missing_comparison"
    selected = [attempts[role] for role in roles]
    if any(attempt["reference_status"] != "confirmed" for attempt in selected):
        return "reference_incomplete"
    revisions = {attempt["rest_gain_revision"] for attempt in selected}
    return (
        "reference_confirmed"
        if len(revisions) == 1 and 0 not in revisions
        else "calibration_changed"
    )


def mixed_comparison(attempts, limits):
    status = reference_status(attempts, MATCH_ROLES)
    report = {"status": status, "reference_mismatches": [], "outputs": {}}
    if status != "reference_confirmed":
        return report

    depth, lean, mixed = (attempts[role] for role in MATCH_ROLES)
    posture_tolerance = limits.stable_posture_deg + FLOAT_TOLERANCE
    height_tolerance = VERNIER_MATCH_TOLERANCE + FLOAT_TOLERANCE
    initial_postures = [a["initial_posture_deg"] for a in (depth, lean, mixed)]
    initial_heights = [a["initial_vernier"] for a in (depth, lean, mixed)]
    posture_delta = (
        np.asarray(mixed["posture_step_vector_deg"]) - lean["posture_step_vector_deg"]
    )
    comparisons = {
        "initial_posture": max(
            np.linalg.norm(np.subtract(a, b))
            for a, b in combinations(initial_postures, 2)
        )
        <= posture_tolerance,
        "initial_vernier": max(initial_heights) - min(initial_heights)
        <= height_tolerance,
        "posture_step": np.linalg.norm(posture_delta) <= posture_tolerance,
        "vernier_step": abs(mixed["vernier_step"] - depth["vernier_step"])
        <= height_tolerance,
    }
    report["reference_mismatches"] = [
        name for name, match in comparisons.items() if not match
    ]
    if report["reference_mismatches"]:
        report["status"] = "reference_mismatch"
        return report

    vernier_net_step = mixed["vernier_step"] - lean["vernier_step"]
    for name in SOURCES[1:]:
        outputs = [a["outputs"][name] for a in (depth, lean, mixed)]
        if all(output["continuous"] for output in outputs):
            depth_step, lean_step, mixed_step = (out["settled_step"] for out in outputs)
            net_step = mixed_step - lean_step
            report["outputs"][name] = {
                "posture_adjusted_control_gain": net_step / vernier_net_step,
                "interaction_error": (net_step - vernier_net_step)
                - (depth_step - depth["vernier_step"]),
            }
    return report


def matched_reports(samples, blocks, posture, limits):
    grouped = defaultdict(list)
    for block in blocks:
        match = block.get("matched_posture")
        if match is None:
            continue
        pair, role = match["pair_id"], match["role"]
        if not isinstance(pair, str) or not pair.strip() or role not in MATCH_ROLES:
            raise ValueError(
                "Each posture comparison needs a pair ID and a depth, posture or mixed role"
            )
        grouped[pair].append((role, score_attempt(samples, block, posture, limits)))
    results = []
    for pair, entries in grouped.items():
        attempts = dict(entries)
        if len(entries) != len(attempts):
            results.append(
                {
                    "pair_id": pair,
                    "status": "duplicate_roles",
                    "all_attempts": [
                        {"role": role, **attempt} for role, attempt in entries
                    ],
                }
            )
            continue
        status = reference_status(attempts, ISOLATED_MATCH_ROLES)
        continuous = {
            name: status == "reference_confirmed"
            and all(
                attempts[role]["outputs"][name]["continuous"]
                for role in ISOLATED_MATCH_ROLES
            )
            for name in SOURCES[1:]
        }
        report = {
            "pair_id": pair,
            "status": status,
            "attempts": attempts,
            "continuous_in_both": continuous,
        }
        if "mixed" in attempts:
            report["mixed_comparison"] = mixed_comparison(attempts, limits)
        results.append(report)
    return results


def score_files(samples, annotations, audit, reference, limits):
    recording = verify_scoring_recording(samples, annotations, audit)
    if sha256_file(reference) != recording["reference_sha256"]:
        raise ValueError("The review reference CSV differs from the blinded export")
    posture_id = annotations["recording"].get("posture_source_id")
    posture = load_posture(reference) if posture_id else np.empty((0, 3))
    for block in annotations["blocks"]:
        if "matched_posture" not in block:
            continue
        for event in block.get("events", []):
            if (
                event["kind"] == "posture_match"
                and event.get("airflow_verified") is True
                and not event.get("airflow_coverage")
            ):
                raise ValueError(
                    "An airflow-verified matched event needs finalized native airflow coverage"
                )
    pairs = matched_reports(
        load_samples(samples), annotations["blocks"], posture, limits
    )
    if not pairs:
        raise ValueError(
            "The review contains no matched posture and depth opportunities"
        )
    return {
        "recording": {**recording, "posture_source_id": posture_id},
        "limits": {
            **asdict(limits),
            "quiet_vernier_step_max": QUIET_STEP_MAX,
            "quiet_vernier_peak_max": QUIET_PEAK_MAX,
            "mixed_vernier_match_tolerance": VERNIER_MATCH_TOLERANCE,
        },
        "matched_posture_depth_pairs": pairs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("samples", "annotations", "export_audit", "reference"):
        parser.add_argument(name, type=Path)
    for field in fields(MatchLimits):
        parser.add_argument(
            "--" + field.name.replace("_", "-"), type=float, required=True
        )
    args = parser.parse_args()
    try:
        result = score_files(
            args.samples,
            json.loads(args.annotations.read_bytes()),
            json.loads(args.export_audit.read_bytes()),
            args.reference,
            MatchLimits(
                args.max_output_age_s,
                args.max_posture_gap_s,
                args.stable_posture_deg,
                args.min_posture_change_deg,
                args.min_depth_change,
            ),
        )
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
