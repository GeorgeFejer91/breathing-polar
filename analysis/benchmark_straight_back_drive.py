# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare drive reductions for the measured straight mid-back path."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from benchmark_back_path_geometry import MARKERS, read_routes
from benchmark_linkage_headroom import CENTER_ERROR_MM, MIN_SETUP_TRAVEL_MM, Drive
from benchmark_packet_trends import (
    RECIPE_BY_NAME,
    SHORT_MEDIAN,
    completed_packet_outputs,
)
from benchmark_standing_chest_depth import (
    DATASET,
    DT,
    clean,
    paired_trial,
    read_camera,
    setup_axes,
    summarize,
    trial_files,
)
from benchmark_standing_strap import (
    HALF_RANGE_MM,
    SETUP_S,
    calibration,
    simulate_rotor,
    summarize_transport,
)
from threadpoolctl import threadpool_limits

LINEAR = {
    f"{ratio:g}:1": Drive(ratio, ratio, 0, 0, HALF_RANGE_MM)
    for ratio in (1, 1.25, 1.5, 2)
}
PROGRESSIVE = {
    f"1:{far}:knee{near}": Drive(1, far, near, 0, HALF_RANGE_MM)
    for near in (3, 5, 7)
    for far in (2, 3)
}
DRIVES = {**LINEAR, **PROGRESSIVE}
REVERSAL_MM = 0.48
PLAY_MM = 0.10
DEVELOPMENT_WEARERS = 8


def decode(drive, displacement, play=PLAY_MM):
    travel = drive.position(displacement)
    return simulate_rotor(
        travel, np.zeros_like(travel), 1, average_packet=True, play_mm=play
    )


def estimate(drive, displacement, span, play=PLAY_MM):
    levels = drive.distance(decode(drive, displacement, play))
    recipe = RECIPE_BY_NAME[SHORT_MEDIAN]
    return completed_packet_outputs(levels, (recipe,), span)[recipe.name]


def step_challenge(drive, play):
    """Test a fixed shallow reversal after approaching each level from the other way."""
    hold_ticks = round(4 / DT)
    traces = np.array(
        [
            [center + direction * 0.75, center, center + direction * REVERSAL_MM]
            for center in (-12, 0, 12)
            for direction in (-1, 1)
        ]
    )
    results = []
    for targets in traces:
        output = estimate(drive, np.repeat(targets, hold_ticks), 4, play).reshape(3, -1)
        late = np.median(output[:, -round(1 / DT) :], axis=1)
        results.append(
            {
                "center_mm": float(targets[1]),
                "direction": int(np.sign(targets[2] - targets[1])),
                "retained": float((late[2] - late[1]) / (targets[2] - targets[1])),
                "late_level_error_mm": float(abs(late[2] - targets[2])),
                "last_second_range_mm": float(np.ptp(output[2, -round(1 / DT) :])),
            }
        )
    return results


def prepare(folder):
    cameras = trial_files(folder / "Full Marker Set", ".npy")
    references = trial_files(folder / "Spirometer Files", ".txt")
    if "test1" not in cameras or "test1" not in references:
        return None

    def load(name):
        return read_camera(cameras[name], relative_to_back=True, extra_markers=MARKERS)

    data = load("test1")
    axes = setup_axes(data["xyz"])
    time, waves, _, raw = read_routes(data, axes)
    initial = time < SETUP_S
    center = float(np.nanmedian(raw["straight"][initial]))
    setup = raw["straight"][initial] - center
    span = calibration(waves["straight"][initial])
    reference = np.loadtxt(references["test1"], skiprows=1)
    reference_scale = calibration(
        reference[reference[:, 0] - reference[0, 0] < SETUP_S * 1000, 1]
    )
    if span is None or reference_scale is None:
        return None
    maximum = float(np.nanmax(abs(setup)))
    trials = []
    for name in sorted((cameras.keys() & references.keys()) - {"test1"}):
        time, _, sync, raw = read_routes(load(name), axes)
        displacement = raw["straight"] - center
        maximum = max(maximum, float(np.nanmax(abs(displacement))))
        trials.append(
            (time, sync, displacement, np.loadtxt(references[name], skiprows=1))
        )
    return {
        "setup": setup,
        "span": span[1],
        "reference_scale": reference_scale,
        "maximum": maximum,
        "trials": trials,
    }


def fit(drive, record):
    setup = calibration(decode(drive, record["setup"]))
    remaining = drive.half_range_mm - float(drive.position(record["maximum"]))
    return {
        "readable": bool(setup and setup[1] >= MIN_SETUP_TRAVEL_MM),
        "travel_margin_mm": remaining,
    }


def coverage(drive, people):
    rows = [fit(drive, person) for person in people.values()]
    return {
        "fits_and_readable": sum(
            r["readable"] and r["travel_margin_mm"] >= 0 for r in rows
        ),
        "with_half_mm_center_error": sum(
            r["readable"] and r["travel_margin_mm"] >= CENTER_ERROR_MM for r in rows
        ),
        "worst_margin_mm": min(r["travel_margin_mm"] for r in rows),
    }


def waveform_scores(people, options):
    modes = tuple(options)
    records = {}
    for wearer, track in people.items():
        if any(fit(drive, track)["travel_margin_mm"] < 0 for drive in options.values()):
            continue
        setup = {
            key: calibration(estimate(drive, track["setup"], track["span"]))
            for key, drive in options.items()
        }
        if any(anchor is None for anchor in setup.values()):
            continue
        scales = {**setup, "reference": track["reference_scale"]}
        trials = {}
        for index, (time, sync, displacement, reference) in enumerate(track["trials"]):
            waves = {
                key: estimate(drive, displacement, track["span"])
                for key, drive in options.items()
            }
            paired = paired_trial(
                (time, waves, sync),
                reference,
                match_waveforms=True,
                step_signals=modes,
                phase_calibration=scales,
            )
            if paired:
                trials[index] = paired
        if trials:
            records[wearer] = {"trials": trials, "scales": scales, "setup_sign": {}}
    if not records:
        return {"people": 0, "trials": 0, "scores": {}}
    summaries = summarize(records, required=modes, outputs=modes, oriented_sites=())
    return {
        "people": len(records),
        "trials": sum(len(r["trials"]) for r in records.values()),
        "scores": {
            key: {
                "waveform_r": row["median_trial_waveform_r"]["median"],
                "depth_r": row["depth_r"]["median"],
                "expirations": row["covered_expirations"],
                **summarize_transport(records, key, outputs=modes),
            }
            for key, row in summaries.items()
        },
    }


def report(root):
    folders = sorted(
        (p for p in root.glob("Spiro*") if p.is_dir() and p.name[5:].isdigit()),
        key=lambda p: int(p.name[5:]),
    )
    people = [(folder.name, prepare(folder)) for folder in folders]
    people = [(name, track) for name, track in people if track and track["trials"]]
    development, held_out = (
        dict(people[:DEVELOPMENT_WEARERS]),
        dict(people[DEVELOPMENT_WEARERS:]),
    )
    if not held_out:
        raise ValueError("Need development and held-out participants")
    results = {}
    for name, drive in DRIVES.items():
        steps = {
            str(play): step_challenge(drive, play) for play in (0, 0.05, PLAY_MM, 0.15)
        }
        results[name] = {
            "drive": asdict(drive),
            "development": coverage(drive, development),
            "held_out": coverage(drive, held_out),
            "all_people": coverage(drive, dict(people)),
            "worst_shallow_reversal_retention": min(
                r["retained"] for r in steps[str(PLAY_MM)]
            ),
            "reversals_by_play_mm": steps,
        }

    def rank(name):
        row = results[name]
        return (
            row["development"]["with_half_mm_center_error"],
            row["worst_shallow_reversal_retention"],
            row["development"]["worst_margin_mm"],
        )

    selected_linear = max(LINEAR, key=rank)
    selected_progressive = max(PROGRESSIVE, key=rank)
    options = {name: DRIVES[name] for name in ("2:1", "1.5:1", selected_progressive)}
    return clean(
        {
            "source": DATASET,
            "development_people": len(development),
            "held_out_people": len(held_out),
            "selected_linear": selected_linear,
            "selected_progressive": selected_progressive,
            "drives": results,
            "matched_waveforms": waveform_scores(held_out, options),
        }
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        print(json.dumps(report(args.data), indent=2, allow_nan=False))
