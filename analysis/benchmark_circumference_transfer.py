# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pandas==3.0.1", "scipy==1.17.0"]
# ///
"""Transfer a frozen chest-and-waist drive to a separate respiratory archive."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_circumference_linkage import (
    median_or_none,
    reference_breaths,
    robust_span,
    rotor_readout,
    score_breaths,
)
from benchmark_linkage_headroom import (
    CHEST_WEIGHT,
    motion_limits,
    range_result,
    setup_drive,
)
from benchmark_optical_linkage import transmitted_travel
from scipy.integrate import cumulative_trapezoid
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

COHORT = range(1, 81)
SETUP_START = 2
SETUP_END = 20
TEST_END = 55
MAX_TAPE_AGE = 0.04
EIT_SHIFTS = (-0.25, 0, 0.25)
WEIGHTS = (0, CHEST_WEIGHT, 0.5, 0.75, 1)


def verified_csv(directory, manifest, label, columns, *, rows=7000):
    with (directory / Path(label).name).open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != manifest.get(label):
            raise ValueError(f"{label} does not match the release SHA-256 manifest")
        source.seek(0)
        return pd.read_csv(source, usecols=columns, nrows=rows).to_numpy()


def venturi_flow(inspiratory_pressure, expiratory_pressure):
    """Reproduce the v1.0.0 processing script's signed flow from pressure."""
    pressure = (inspiratory_pressure + 0.150) - (expiratory_pressure + 0.064)
    area = np.pi * (0.010 / 2) ** 2
    ratio = (0.010 / 0.015) ** 4
    gain = 1000 * 0.97 * area * np.sqrt(2 * 98.0665 / (1.225 * (1 - ratio)))
    return gain * np.sign(pressure) * np.sqrt(np.abs(pressure))


def previous_tape_samples(time, tape, ticks):
    latest = np.searchsorted(time, ticks, side="right") - 1
    safe = np.maximum(0, latest)
    fresh = (latest >= 0) & (ticks - time[safe] <= MAX_TAPE_AGE)
    return np.where(fresh[:, None], tape[safe], np.nan)


def eligible_breaths(time, flow, integrated):
    """Select boundaries with local centering, then score the original integrated flow."""
    centered = integrated - uniform_filter1d(integrated, size=801, mode="nearest")
    starts = find_peaks(-centered, prominence=0.05, distance=100)[0]
    return [
        (a, b, v)
        for a, b, v in reference_breaths(time, flow, starts)
        if min(np.max(v) - v[[0, -1]]) >= 0.10
    ]


def source_time_offset(raw_time, raw, published_time, published):
    """Find a unique 100-sample copy of pressure and both tapes at the release origin."""
    signature = published[:100]
    if len(signature) != 100:
        return None
    matches = np.flatnonzero(
        np.isclose(raw, signature[0], atol=1e-8, rtol=0).all(axis=1)
    )
    copies = [
        i
        for i in matches
        if i + len(signature) <= len(raw)
        and np.allclose(raw[i : i + len(signature)], signature, atol=1e-8, rtol=0)
    ]
    if len(copies) != 1:
        return None
    start = copies[0]
    return float(np.median(raw_time[start : start + 100] - published_time[:100]))


def prepare_flow(raw):
    # Work in the acquisition clock from the original pressure/tape release.
    stop = np.flatnonzero((raw[:, 0] < 0) | (raw[:, 0] > TEST_END + 0.1))
    if len(stop):
        raw = raw[: stop[0]]
    if len(raw) < 2 or not np.isfinite(raw).all() or np.any(np.diff(raw[:, 0]) < 0):
        return None, "invalid acquisition clock or samples"
    # Where two samples share a timestamp, keep the last available sample.
    raw = raw[np.r_[np.diff(raw[:, 0]) > 0, True]]
    raw_time, _, inhale, exhale, *_ = raw.T
    time = np.arange(100 * TEST_END) / 100
    signal = previous_tape_samples(raw_time, raw[:, 4:6], time)
    if (
        raw_time[-1] < time[-1]
        or np.max(np.diff(raw_time)) > MAX_TAPE_AGE
        or not np.isfinite(signal[time >= SETUP_START]).all()
    ):
        return None, "incomplete acquisition coverage"
    flow = np.interp(time, raw_time, venturi_flow(inhale, exhale))
    integrated = cumulative_trapezoid(flow, time, initial=0)
    breaths = eligible_breaths(time, flow, integrated)
    setup_breaths = [
        v for a, b, v in breaths if SETUP_START <= time[a] and time[b] <= SETUP_END
    ]
    reserved = [row for row in breaths if SETUP_END <= time[row[0]]]
    if len(setup_breaths) < 2 or len(reserved) < 3:
        return (time, signal, reserved, None), "too few complete reference breaths"
    scale = robust_span(np.concatenate(setup_breaths))
    if scale <= 0:
        return (time, signal, reserved, None), "zero reference range"
    return (time, signal, reserved, scale), None


def independent_aeration(raw, published, time, *, start_s=SETUP_END):
    if published.shape[1] == 7:
        return None  # The release includes one processed file without EIT channels.
    if published.shape[1] != 10:
        raise ValueError("Unexpected columns in the processed release")
    offset = source_time_offset(
        raw[:, 0], raw[:, [1, 4, 5]], published[:, 0], published[:, [1, 4, 5]]
    )
    if offset is None:
        return None
    baseline = time >= start_s
    stamp, level = published[:, 7:9].T
    keep = (stamp > 0) & (stamp + offset < TEST_END + 1) & np.isfinite(level)
    aligned_stamps, value = stamp[keep] + offset, level[keep]
    needed = time[baseline]
    if (
        len(value) < 3
        or aligned_stamps[0] > needed[0] + EIT_SHIFTS[0]
        or aligned_stamps[-1] < needed[-1] + EIT_SHIFTS[-1]
        or np.any(np.diff(aligned_stamps) <= 0)
        or np.max(np.diff(aligned_stamps)) > 0.05
    ):
        return None
    aligned = np.asarray(
        [np.interp(needed + s, aligned_stamps, value) for s in EIT_SHIFTS]
    )
    return aligned if all(robust_span(arc) > 1e-10 for arc in aligned) else None


def aeration_scores(signal, aeration):
    if aeration is None or np.ptp(signal) <= 1e-10:
        return {}
    return {
        "aeration_r": {
            str(shift): float(np.corrcoef(signal, arc)[0, 1])
            for shift, arc in zip(EIT_SHIFTS, aeration, strict=True)
        }
    }


def modeled_linkage(time, tape):
    """Choose one gear from the early motion and keep it through all later readings."""
    early = (time >= SETUP_START) & (time < SETUP_END)
    active = time >= SETUP_START
    centered = tape - np.median(tape[early])
    drive = setup_drive(centered[early], (2, 3, 4), 20, -2.5)
    if drive is None:
        return None, None, None
    limits = motion_limits(centered[early], [centered[active]])
    geometry = {"reduction": drive.near_reduction, **range_result(drive, limits)}
    if not (geometry["full_range"] and geometry["visible_setup"]):
        return drive, geometry, None
    return (
        drive,
        geometry,
        transmitted_travel(drive.position(centered[active]), 0.10, relaxation=0),
    )


def compare_motion(experiment, aeration):
    time, tapes, breaths, reference_scale = experiment
    early = (time >= SETUP_START) & (time < SETUP_END)
    late = time >= SETUP_END
    waveforms = {}
    for weight in WEIGHTS:
        motion = tapes @ [weight, 1 - weight]
        motion -= np.median(motion[early])
        span = robust_span(motion[early])
        if span <= 1e-10:
            continue
        scores = (
            score_breaths(time, motion, breaths, span, reference_scale)
            if reference_scale is not None
            else {}
        )
        waveforms[str(weight)] = {**scores, **aeration_scores(motion[late], aeration)}
    drive, rotor, travel = modeled_linkage(
        time, tapes @ [CHEST_WEIGHT, 1 - CHEST_WEIGHT]
    )
    if travel is not None:
        trace = drive.distance(rotor_readout(travel, 0, 10, 0))
        prediction = np.full(len(time), np.nan)
        prediction[early | late] = trace
        span = robust_span(prediction[early & np.isfinite(prediction)])
        rotor.update(aeration_scores(prediction[late], aeration))
        if span > 1e-10 and reference_scale is not None:
            rotor["scores"] = score_breaths(
                time, prediction, breaths, span, reference_scale
            )
    return {"tape": waveforms, "rotor_40_mm": rotor}


def summarize(rows):
    scores = [row["tape"] for row in rows if "tape" in row]
    keys = (
        "median_r",
        "rise_gain",
        "fall_gain",
        "peak_phase_locking",
        "median_peak_delay_s",
    )
    output = {"tape": {}}
    for weight in map(str, WEIGHTS):
        group = [
            r[weight] for r in scores if r.get(weight, {}).get("median_r") is not None
        ]
        eit = [
            r[weight]["aeration_r"] for r in scores if "aeration_r" in r.get(weight, {})
        ]
        output["tape"][weight] = {
            "people": len(group),
            "breaths": sum(r["correlation_breaths"] for r in group),
            "r_at_least_0p9": sum(r["median_r"] >= 0.90 for r in group),
            **{
                key: median_or_none([r[key] for r in group if r[key] is not None])
                for key in keys
            },
            "aeration_people": len(eit),
            "aeration_r": {
                str(s): median_or_none([r[str(s)] for r in eit]) for s in EIT_SHIFTS
            },
        }
    fixed_weight = str(CHEST_WEIGHT)
    paired = np.array(
        [
            [r[key]["median_r"] for key in ("0", fixed_weight, "1")]
            for r in scores
            if all(
                r.get(key, {}).get("median_r") is not None
                for key in ("0", fixed_weight, "1")
            )
        ]
    ).reshape(-1, 3)
    changes = paired[:, 1] - paired[:, 0]
    output["paired_against_waist"] = {
        "people": len(changes),
        "improved": int(np.count_nonzero(changes > 0)),
        "median_delta_r": median_or_none(changes),
        "best_single_beaten": int(
            np.count_nonzero(paired[:, 1] > np.maximum(paired[:, 0], paired[:, 2]))
        ),
    }
    drive_rows = [row for row in rows if row.get("rotor_40_mm") is not None]
    mounts = [row["rotor_40_mm"] for row in drive_rows]
    modeled_rows = [
        row
        for row in drive_rows
        if row["rotor_40_mm"].get("scores", {}).get("median_r") is not None
    ]
    modeled = [row["rotor_40_mm"]["scores"] for row in modeled_rows]
    paired_rotor = [
        (
            row["rotor_40_mm"]["scores"]["median_r"],
            row["tape"][fixed_weight]["median_r"],
        )
        for row in modeled_rows
        if row["tape"].get(fixed_weight, {}).get("median_r") is not None
    ]
    optical_mounts = [r["aeration_r"] for r in mounts if "aeration_r" in r]
    output["rotor_40_mm"] = {
        "complete_tape_recordings": len(scores),
        "setup_ratio_selected": len(mounts),
        "full_range_and_setup": sum(
            r["full_range"] and r["visible_setup"] for r in mounts
        ),
        "people": len(modeled),
        "r_at_least_0p9": sum(r["median_r"] >= 0.90 for r in modeled),
        "matched_tape_people": len(paired_rotor),
        "matched_tape_r": median_or_none([tape for _, tape in paired_rotor]),
        "paired_delta_r_from_mount_and_packets": median_or_none(
            [r - tape for r, tape in paired_rotor]
        ),
        "aeration_people": len(optical_mounts),
        "aeration_r": {
            str(s): median_or_none([r[str(s)] for r in optical_mounts])
            for s in EIT_SHIFTS
        },
        **{
            key: median_or_none([r[key] for r in modeled if r[key] is not None])
            for key in keys
        },
    }
    return output


def source_recordings(directory, *, rows=7000):
    manifest = {
        name: digest
        for digest, name in (
            line.split(maxsplit=1)
            for line in (directory / "SHA256SUMS.txt").read_text().splitlines()
        )
    }
    for subject in COHORT:
        raw = verified_csv(
            directory,
            manifest,
            f"PQ_rawData/Subject{subject}.csv",
            list(range(6)),
            rows=rows,
        )
        published = verified_csv(
            directory,
            manifest,
            f"Processed_Dataset/ProcessedData_Subject{subject:02d}.csv",
            None,
            rows=rows,
        )
        yield subject, raw, published


def audit(directory):
    results = []
    for subject, raw, published in source_recordings(directory):
        experiment, failure = prepare_flow(raw)
        row = {"subject": subject, "flow_exclusion": failure}
        if experiment:
            row.update(
                compare_motion(
                    experiment, independent_aeration(raw, published, experiment[0])
                )
            )
        results.append(row)
    return {"summary": summarize(results), "subjects": results}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    args = cli.parse_args()
    print(json.dumps(audit(args.directory), indent=2, allow_nan=False))
