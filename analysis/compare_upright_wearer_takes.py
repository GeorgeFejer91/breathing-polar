# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "pyxdf==1.17.5", "scikit-learn==1.8.0", "matplotlib==3.10.8", "pandas==3.0.1"]
# ///
"""Compare two recorded display assignments against one frozen Vernier scale."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from export_wearer_control import ANCHORS, vernier_force_scale, vernier_level
from polar_upright_calibration import (
    ENDPOINT_FITS,
    EQUAL_CAPTURE_WEIGHTING,
    SAMPLE_WEIGHTING,
)
from polar_voluntary_tracker import (
    COMPARISON_MODES,
    ORDER_BALANCED_MODE,
    UPRIGHT_COMPARISON_MODE,
)
from score_wearer_control import load_samples, score
from wearer_control_identity import verify_scoring_recording

PAIRED_DIFFERENCES = {
    UPRIGHT_COMPARISON_MODE: "repeated_minus_first",
    ORDER_BALANCED_MODE: "endpoint_minus_middle",
}
SOURCES = ("polar", "display")
DISPLAY_SCALE_FIELDS = (
    "display_mapping",
    "display_range",
    "linear_range",
    "raw_ruler_spans",
    "outer_margin_spans",
    "max_polar_age_s",
)


@dataclass(frozen=True)
class WearerTake:
    mode: str
    mapping: str
    samples: dict
    blocks: list
    audit: dict
    recording: dict
    repeated_mark_weighting: str | None = None


def read_take(paths):
    samples_path, annotations_path, audit_path = paths
    annotations = json.loads(annotations_path.read_bytes())
    audit = json.loads(audit_path.read_bytes())
    recording = verify_scoring_recording(samples_path, annotations, audit)
    if not audit.get("vernier_reference_marker_id"):
        raise ValueError("Expected independent Vernier reference marks in both takes")
    modes = [mode for mode in PAIRED_DIFFERENCES if f"{mode}_comparison" in audit]
    if len(modes) != 1 or not isinstance(
        report := audit[f"{modes[0]}_comparison"], dict
    ):
        raise ValueError("Each take needs one audited upright comparison mode")
    mode = modes[0]
    baseline, candidate = COMPARISON_MODES[mode][-2:]
    mapping = report.get("feedback_mapping")
    if mapping not in (baseline, candidate):
        raise ValueError(
            "Each take must display one of the two audited upright mappings"
        )
    weighting = None
    if mode == ORDER_BALANCED_MODE:
        selection = report.get("endpoint_selection")
        weighting = report.get("repeated_mark_weighting", SAMPLE_WEIGHTING)
        if mapping == candidate and selection not in ENDPOINT_FITS:
            raise ValueError(
                "An endpoint-checked display take needs a qualified endpoint fit"
            )
        if selection not in (*ENDPOINT_FITS, "unqualified"):
            raise ValueError(
                "The reverse-order comparison needs its audited endpoint decision"
            )
        if weighting not in (EQUAL_CAPTURE_WEIGHTING, SAMPLE_WEIGHTING):
            raise ValueError(
                "Unknown repeated-mark weighting in the upright calibration"
            )
    samples = load_samples(samples_path)
    if (
        mapping not in samples
        or not np.array_equal(samples[mapping], samples["polar"], equal_nan=True)
        or not audit.get("linked_display_frames")
    ):
        raise ValueError(
            "The audited upright mapping must match the Polar trace shown to the wearer"
        )
    return WearerTake(
        mode, mapping, samples, annotations["blocks"], audit, recording, weighting
    )


def block_key(block):
    return block["condition"], block["name"]


def rescale_reference(samples, anchors, shared_anchors):
    previous_middle, previous_lower, previous_upper = vernier_force_scale(anchors)
    if anchors == shared_anchors:
        return samples
    _, shared_lower, _ = vernier_force_scale(shared_anchors)
    if np.sign(previous_lower) != np.sign(shared_lower):
        raise ValueError("The Vernier belt polarity changed between takes")
    reference = samples["vernier"].copy()
    displacement = reference[:, 1] - 0.5
    force = previous_middle + 2 * displacement * np.where(
        displacement < 0, previous_lower, previous_upper
    )
    reference[:, 1] = vernier_level(force, shared_anchors)
    return {**samples, "vernier": reference}


def block_metrics(block, source):
    wave = block["waveforms"][source]
    cycles = wave.get("cycle_scoring", {})
    depth = wave.get("cycle_depth", {})
    pace = cycles.get("pace_changes", {})
    contrast = block["signed_plateau_contrast"]
    result = {
        "signed_r": wave["signed_r"],
        "phase_locking": cycles.get("phase_locking"),
        "phase_coverage": cycles.get("phase_coverage"),
        "coverage": wave["coverage"],
        "level_rmse": wave["level_rmse"],
        "peak_mae": cycles.get("peak_mae"),
        "trough_mae": cycles.get("trough_mae"),
        "depth_rmse": depth.get("depth_rmse"),
        "median_rise_gain": depth.get("median_rise_gain"),
        "median_fall_gain": depth.get("median_fall_gain"),
        "hold_signed_gain": contrast["sources"][source]["signed_gain"],
        "pace_recovery": pace["recovered"] / pace["eligible"]
        if pace.get("eligible")
        else None,
    }
    valid_holds = (
        ()
        if contrast["sources"]["vernier"]["unavailable_reason"]
        == "overlapping_hold_windows"
        else contrast["holds"]
    )
    for state in ("high", "low"):
        errors = [
            abs(row[source]["level"] - row["vernier"]["level"])
            for row in valid_holds
            if row["state"] == state
            and row["status"] == "eligible"
            and row[source]["complete"]
            and row["vernier"]["complete"]
        ]
        result[f"{state}_hold_mae"] = float(np.mean(errors)) if errors else None
        result[f"{state}_holds_scored"] = len(errors)
    return result


def paired_results(reports, mode):
    by_mapping = {
        mapping: {block_key(block): block for block in report["blocks"]}
        for mapping, report in reports.items()
    }
    baseline, candidate = COMPARISON_MODES[mode][-2:]
    common = by_mapping[baseline].keys() & by_mapping[candidate].keys()
    pairs = []
    for key in by_mapping[baseline]:
        if key not in common:
            continue
        metrics = {
            mapping: {source: block_metrics(blocks[key], source) for source in SOURCES}
            for mapping, blocks in by_mapping.items()
        }
        differences = {
            source: {
                name: metrics[candidate][source][name] - value
                if value is not None and metrics[candidate][source][name] is not None
                else None
                for name, value in metrics[baseline][source].items()
            }
            for source in SOURCES
        }
        pairs.append(
            {
                "condition": key[0],
                "name": key[1],
                "metrics": metrics,
                PAIRED_DIFFERENCES[mode]: differences,
                "vernier_hold_levels": {
                    mapping: blocks[key]["signed_plateau_contrast"]["sources"][
                        "vernier"
                    ]
                    for mapping, blocks in by_mapping.items()
                },
            }
        )
    unmatched = {
        mapping: [
            {"condition": key[0], "name": key[1]} for key in blocks if key not in common
        ]
        for mapping, blocks in by_mapping.items()
    }
    return pairs, unmatched


def compare_takes(earlier, later, *, settle, max_age, min_excursion):
    takes = (read_take(earlier), read_take(later))
    mappings = [take.mapping for take in takes]
    reference_xdf = takes[0].recording["xdf_sha256"]
    if reference_xdf == takes[1].recording["xdf_sha256"]:
        raise ValueError("The two display assignments need distinct recordings")
    mode = takes[0].mode
    if mode != takes[1].mode:
        raise ValueError("Both takes must use the same upright comparison mode")
    if takes[0].repeated_mark_weighting != takes[1].repeated_mark_weighting:
        raise ValueError("Both takes must use the same repeated-mark weighting")
    baseline, candidate = COMPARISON_MODES[mode][-2:]
    if set(mappings) != {baseline, candidate}:
        raise ValueError(
            f"Expected one display take with {baseline} and one with {candidate}"
        )
    display_scales = [
        {key: take.audit.get(key) for key in DISPLAY_SCALE_FIELDS} for take in takes
    ]
    if display_scales[0] != display_scales[1]:
        raise ValueError("Both takes must use the same display scale")
    reference = takes[0].audit["vernier_force_anchors"]
    shared_anchors = [reference[name] for name in ANCHORS]
    reports = {}
    for take in takes:
        keys = [block_key(block) for block in take.blocks]
        if len(set(keys)) != len(keys):
            raise ValueError("Use unique block names within each condition and take")
        previous = [take.audit["vernier_force_anchors"][name] for name in ANCHORS]
        scored = score(
            rescale_reference(take.samples, previous, shared_anchors),
            take.blocks,
            settle=settle,
            max_age=max_age,
            min_excursion=min_excursion,
        )
        reports[take.mapping] = {"recording": take.recording, **scored}
        if mode == ORDER_BALANCED_MODE:
            reports[take.mapping]["endpoint_selection"] = take.audit[
                f"{mode}_comparison"
            ]["endpoint_selection"]
            reports[take.mapping]["repeated_mark_weighting"] = (
                take.repeated_mark_weighting
            )
    pairs, unmatched = paired_results(reports, mode)
    return {
        "display_order": mappings,
        "display_scale": display_scales[0],
        "reference": {"xdf_sha256": reference_xdf, "force_anchors": reference},
        "takes": reports,
        "paired_blocks": pairs,
        "unmatched_blocks": unmatched,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for order in ("earlier", "later"):
        cli.add_argument(
            f"--{order}",
            type=Path,
            nargs=3,
            required=True,
            metavar=("SAMPLES", "EVENTS", "AUDIT"),
        )
    cli.add_argument("--settle-s", type=float, required=True)
    cli.add_argument("--max-age-s", type=float, required=True)
    cli.add_argument("--min-excursion", type=float, required=True)
    args = cli.parse_args()
    try:
        report = compare_takes(
            args.earlier,
            args.later,
            settle=args.settle_s,
            max_age=args.max_age_s,
            min_excursion=args.min_excursion,
        )
    except (OSError, ValueError, KeyError) as error:
        cli.exit(1, f"{error}\n")
    print(json.dumps(report, indent=2, allow_nan=False))
