"""Compare verified original and corrected height-check blocks."""

import argparse
import json
from pathlib import Path

from polar_height_check import HEIGHT_CHECK_METHODS, parse_height_plan

EPSILON = 1e-9


def summary(block):
    free = block.get("free_tracking", {})
    display = free.get("waveforms", {}).get("display", {})
    phase = display.get("cycle_scoring", {})
    depth = display.get("cycle_depth", {})
    pace = phase.get("pace_changes", {})
    holds = {
        label: values["display"]
        for label, values in block.get("evaluation", {}).items()
    }
    for label, windows in block.get("four_second_windows", {}).items():
        holds[label] = {
            **holds[label],
            "four_second_windows": {
                second: {
                    **{
                        key: value for key, value in reading.items() if key != "outputs"
                    },
                    "display": reading["outputs"]["display"],
                }
                for second, reading in windows.items()
            },
        }
    return {
        "free_status": free.get("status"),
        "hold_reference_status": block.get("reference_status"),
        "recorded_offset": free.get("recorded_offset"),
        "signed_r": display.get("signed_r"),
        "level_rmse": display.get("level_rmse"),
        "level_bias": display.get("level_bias"),
        "ccc": display.get("ccc"),
        "coverage": display.get("coverage"),
        "continuous_interval_coverage": display.get("continuous_interval_coverage"),
        "meets_waveform_target": display.get("meets_waveform_target"),
        "phase_locking": phase.get("phase_locking"),
        "phase_coverage": phase.get("phase_coverage"),
        "mean_phase_offset_degrees": phase.get("mean_phase_offset_degrees"),
        "peak_mae": phase.get("peak_mae"),
        "trough_mae": phase.get("trough_mae"),
        "rise_gain": depth.get("median_rise_gain"),
        "fall_gain": depth.get("median_fall_gain"),
        "depth_r": depth.get("signed_depth_r"),
        "complete_depth_cycles": depth.get("complete_cycles"),
        "pace_recovered": pace.get("recovered"),
        "pace_eligible": pace.get("eligible"),
        "false_pace_changes": pace.get("false_changes"),
        "free_clipped_frames": display.get("logged_clipped_frames"),
        "holds": holds,
        "displayed_hold_depth_gain": block.get("depth_gain", {}).get("display"),
        "displayed_hold_depth_gain_by_second": {
            second: gains["display"]
            for second, gains in block.get("depth_gain_by_second", {}).items()
        },
    }


def comparison_status(before, after):
    if after["recorded_offset"] is not None and abs(after["recorded_offset"]) < EPSILON:
        return "correction_not_observed"
    if before["free_status"] != "scored" or after["free_status"] != "scored":
        return "free_tracking_incomplete"
    if before["recorded_offset"] is None or after["recorded_offset"] is None:
        return "feedback_unavailable"
    if abs(before["recorded_offset"]) >= EPSILON:
        return "original_feedback_not_confirmed"
    return "paired"


def compare_takes(original, corrected):
    xdf_ids = [take["recording"]["xdf_sha256"] for take in (original, corrected)]
    if not all(xdf_ids) or xdf_ids[0] == xdf_ids[1]:
        raise ValueError("A feedback comparison needs two distinct XDF recordings")
    if (
        original["display_assignment"] != "original"
        or corrected["display_assignment"] not in HEIGHT_CHECK_METHODS
    ):
        raise ValueError(
            "Supply original feedback first and a live height-correction take second"
        )
    if original["limits"] != corrected["limits"] or original.get(
        "free_waveform_targets"
    ) != corrected.get("free_waveform_targets"):
        raise ValueError(
            "Use the same scoring limits and waveform targets for both takes"
        )

    indexes = []
    for take in (original, corrected):
        blocks = take["height_checks"]
        indexes.append({row["block"]: row for row in blocks})
        if len(indexes[-1]) != len(blocks):
            raise ValueError("Height-check block names must be unique within each take")
    pairs = []
    settings_match = original.get("display_settings") == corrected.get(
        "display_settings"
    )
    for name in sorted(set(indexes[0]) | set(indexes[1])):
        before, after = (
            summary(rows[name]) if name in rows else None for rows in indexes
        )
        if before is None or after is None:
            status = "take_missing"
        elif not settings_match:
            status = "display_settings_differ"
        else:
            status = comparison_status(before, after)
        pairs.append(
            {
                "block": name,
                "status": status,
                "original_display": before,
                "corrected_display": after,
            }
        )
    return {
        "original_xdf_sha256": xdf_ids[0],
        "corrected_xdf_sha256": xdf_ids[1],
        "correction_method": corrected["display_assignment"],
        "display_settings_match": settings_match,
        "pairs": pairs,
    }


def compare_recording(report):
    xdf_id = report["recording"]["xdf_sha256"]
    method = report.get("correction_method")
    if (
        not xdf_id
        or report["display_assignment"] != "within_recording"
        or method not in HEIGHT_CHECK_METHODS
    ):
        raise ValueError("Supply one verified within-recording height-check report")
    plan = parse_height_plan(report["height_check_plan"])
    blocks = report["height_checks"]
    if [block["block"] for block in blocks] != [p.name for p in plan[: len(blocks)]]:
        raise ValueError("Scored blocks must follow the recorded height-check plan")
    scored = {block["block"]: summary(block) for block in blocks}
    pairs = {}
    for entry in plan:
        pairs.setdefault(entry.pair_id, {})[entry.feedback] = entry.name
    results = []
    for pair_id, names in pairs.items():
        before, after = scored.get(names["original"]), scored.get(names["corrected"])
        status = (
            "block_missing"
            if before is None or after is None
            else comparison_status(before, after)
        )
        results.append(
            {
                "pair_id": pair_id,
                "planned_order": list(names),
                "original_block": names["original"],
                "corrected_block": names["corrected"],
                "status": status,
                "original_display": before,
                "corrected_display": after,
            }
        )
    return {"xdf_sha256": xdf_id, "correction_method": method, "pairs": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="within-recording or original report")
    parser.add_argument(
        "corrected", type=Path, nargs="?", help="separate corrected report"
    )
    args = parser.parse_args()
    try:
        first = json.loads(args.report.read_bytes())
        if args.corrected is None:
            result = compare_recording(first)
        else:
            result = compare_takes(first, json.loads(args.corrected.read_bytes()))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
