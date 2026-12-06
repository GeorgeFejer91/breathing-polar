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
from polar_voluntary_tracker import UPRIGHT_COMPARISON_LEVELS, UPRIGHT_COMPARISON_MODE
from score_wearer_control import load_samples, score
from wearer_control_identity import verify_scoring_recording

FIRST, REPEATED = UPRIGHT_COMPARISON_LEVELS[-2:]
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
    mapping: str
    samples: dict
    blocks: list
    audit: dict
    recording: dict


def read_take(paths):
    samples_path, annotations_path, audit_path = paths
    annotations = json.loads(annotations_path.read_bytes())
    audit = json.loads(audit_path.read_bytes())
    recording = verify_scoring_recording(samples_path, annotations, audit)
    if not audit.get("vernier_reference_marker_id"):
        raise ValueError("Expected independent Vernier reference marks in both takes")
    mapping = audit.get(f"{UPRIGHT_COMPARISON_MODE}_comparison", {}).get(
        "feedback_mapping"
    )
    if mapping not in (FIRST, REPEATED):
        raise ValueError(
            "Each take must display one of the two audited upright mappings"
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
    return WearerTake(mapping, samples, annotations["blocks"], audit, recording)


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


def paired_results(reports):
    by_mapping = {
        mapping: {block_key(block): block for block in report["blocks"]}
        for mapping, report in reports.items()
    }
    first, repeated = by_mapping[FIRST], by_mapping[REPEATED]
    common = first.keys() & repeated.keys()
    pairs = []
    for key in first:
        if key not in common:
            continue
        metrics = {
            mapping: {source: block_metrics(blocks[key], source) for source in SOURCES}
            for mapping, blocks in by_mapping.items()
        }
        differences = {
            source: {
                name: metrics[REPEATED][source][name] - value
                if value is not None and metrics[REPEATED][source][name] is not None
                else None
                for name, value in metrics[FIRST][source].items()
            }
            for source in SOURCES
        }
        pairs.append(
            {
                "condition": key[0],
                "name": key[1],
                "metrics": metrics,
                "repeated_minus_first": differences,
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
    if set(mappings) != {FIRST, REPEATED}:
        raise ValueError(
            "Expected one first-attempt and one repeated-upright display take"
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
    pairs, unmatched = paired_results(reports)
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
