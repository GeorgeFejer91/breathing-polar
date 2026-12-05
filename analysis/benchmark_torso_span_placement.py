# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare straight torso spans and positive mechanical mixtures in the standing archive."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_back_path_geometry import drum_span
from benchmark_linkage_headroom import MIN_SETUP_TRAVEL_MM
from benchmark_packet_trends import (
    RECIPE_BY_NAME,
    SHORT_MEDIAN,
    completed_packet_outputs,
)
from benchmark_standing_chest_depth import (
    DATASET,
    camera_waves,
    clean,
    paired_trial,
    read_camera,
    relative_seconds,
    sample,
    setup_axes,
    summarize,
    supported,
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

SPANS = {
    "upper_back": ("L4_1", "L7_1"),
    "middle_back": ("L4_3", "L7_3"),
    "pelvis": ("L4_7", "L7_7"),
    "front_ribs": ("L13_4", "L11_4"),
    "front_costal_margin": ("L13_5", "L11_5"),
    "center_depth": ("L1_3", "L9_4"),
    "left_flank": ("L4_3", "L13_4"),
    "right_flank": ("L7_3", "L11_4"),
}
BACK = ("upper_back", "middle_back", "pelvis")
FRONT = ("front_ribs", "front_costal_margin")
MIXTURES = {
    "paired_flanks": {"left_flank": 0.5, "right_flank": 0.5},
    "back_and_upper": {"middle_back": 0.75, "upper_back": 0.25},
    "back_and_pelvis": {"middle_back": 0.75, "pelvis": 0.25},
    "front_and_back": {"middle_back": 0.5, "front_ribs": 0.5},
    "back_and_center_depth": {"middle_back": 0.5, "center_depth": 0.5},
    "back_and_flanks_75": {"middle_back": 0.75, "paired_flanks": 0.25},
    "back_and_flanks_50": {"middle_back": 0.5, "paired_flanks": 0.5},
    "back_and_flanks_25": {"middle_back": 0.25, "paired_flanks": 0.75},
    "four_sided_loop": {"middle_back": 0.25, "front_ribs": 0.25, "paired_flanks": 0.5},
}
PLACEMENTS = (*SPANS, *MIXTURES)
OUTPUTS = (*PLACEMENTS, "shape")
MARKERS = set().union(*SPANS.values())
GEAR = 0.5
DEVELOPMENT_WEARERS = 8


def spans(xyz):
    return {
        name: np.linalg.norm(xyz[first] - xyz[second], axis=-1)
        for name, (first, second) in SPANS.items()
    }


def mix(lengths):
    tracks = lengths.copy()
    for name, weights in MIXTURES.items():
        tracks[name] = sum(
            weight * tracks[source] for source, weight in weights.items()
        )
    return tracks


def read_tracks(data, axes):
    grid, waves, sync = camera_waves(data, axes)
    elapsed = relative_seconds(data["time_merged"])
    front = supported(grid, relative_seconds(data["time_front"]) - elapsed[0])
    back = supported(grid, relative_seconds(data["time_back"]) - elapsed[0])
    tracks = {}
    for name, length in spans(data["xyz"]).items():
        coverage = back if name in BACK else front if name in FRONT else front & back
        tracks[name] = np.where(
            coverage, sample(elapsed - elapsed[0], length, grid), np.nan
        )
    return grid, mix(tracks), waves["shape"], sync


def estimate(tracks, anchors):
    recipe = RECIPE_BY_NAME[SHORT_MEDIAN]
    estimates = {}
    for name, (middle, span) in anchors.items():
        movement = tracks[name] - middle
        means = simulate_rotor(
            movement, np.zeros_like(movement), GEAR, average_packet=True
        )
        estimates[name] = completed_packet_outputs(means, (recipe,), span)[recipe.name]
    return estimates


def participant(folder):
    cameras = trial_files(folder / "Full Marker Set", ".npy")
    references = trial_files(folder / "Spirometer Files", ".txt")
    if "test1" not in cameras or "test1" not in references:
        return None

    def load(name):
        return read_camera(cameras[name], extra_markers=MARKERS)

    setup = load("test1")
    axes = setup_axes(setup["xyz"])
    time, tracks, shape, _ = read_tracks(setup, axes)
    early = time < SETUP_S
    anchors = {name: calibration(values[early]) for name, values in tracks.items()}
    if any(anchor is None for anchor in anchors.values()):
        return None
    scales = {
        name: calibration(values[early])
        for name, values in estimate(tracks, anchors).items()
    }
    for name in PLACEMENTS:
        if scales[name] is None:
            return None
    reference = np.loadtxt(references["test1"], skiprows=1)
    scales["reference"] = calibration(
        reference[reference[:, 0] - reference[0, 0] < SETUP_S * 1000, 1]
    )
    scales["shape"] = calibration(shape[early])
    if scales["reference"] is None or scales["shape"] is None:
        return None

    setup_drum = {
        k: drum_span(tracks[k][early] - center, GEAR)
        for k, (center, _) in anchors.items()
    }
    travel = {
        k: float(np.nanmax(abs(tracks[k][early] - center))) * GEAR
        for k, (center, _) in anchors.items()
    }
    trials = {}
    for name in sorted((cameras.keys() & references.keys()) - {"test1"}):
        time, tracks, shape, sync = read_tracks(load(name), axes)
        trial = paired_trial(
            (time, {**estimate(tracks, anchors), "shape": shape}, sync),
            np.loadtxt(references[name], skiprows=1),
            match_waveforms=True,
            step_signals=PLACEMENTS,
            phase_calibration=scales,
        )
        for key, (center, _) in anchors.items():
            finite = tracks[key][np.isfinite(tracks[key])]
            if len(finite):
                travel[key] = max(
                    travel[key], float(np.max(abs(finite - center))) * GEAR
                )
        if trial:
            trials[name] = trial
    return {
        "trials": trials,
        "scales": scales,
        "setup_sign": {},
        "travel": travel,
        "setup_drum": setup_drum,
    }


def control_score(row):
    # Average six measures with perfect agreement scored as 1.
    return float(
        np.mean(
            [
                row["waveform_r"],
                row["depth_r"],
                row["phase_locking"],
                max(0, 1 - abs(row["fall_gain"] - 1)),
                max(0, 1 - row["peak_mae"]),
                max(0, 1 - row["trough_mae"]),
            ]
        )
    )


def paired_correlation_change(by_person, baseline, metric):
    deltas = np.array(
        [
            by_person[key][metric] - baseline[key][metric]
            for key in by_person.keys() & baseline.keys()
        ]
    )
    finite = deltas[np.isfinite(deltas)]
    return {
        "people": len(finite),
        "improved": int(np.count_nonzero(finite > 0)),
        "median_delta": float(np.median(finite)) if len(finite) else None,
    }


def cohort(people):
    geometry = summarize(people, required=OUTPUTS, outputs=OUTPUTS, oriented_sites=())
    baseline = geometry["middle_back"]["per_person"]
    rows = {}
    for name, row in geometry.items():
        result = {
            "waveform_r": row["median_trial_waveform_r"]["median"],
            "depth_r": row["depth_r"]["median"],
            "expirations": row["covered_expirations"],
            **summarize_transport(people, name, outputs=OUTPUTS),
        }
        if all(
            result[key] is not None
            for key in (
                "waveform_r",
                "depth_r",
                "phase_locking",
                "peak_mae",
                "trough_mae",
                "fall_gain",
            )
        ):
            result["control_score"] = control_score(result)
        if name in PLACEMENTS:
            result["fits_and_readable"] = sum(
                record["setup_drum"][name] >= MIN_SETUP_TRAVEL_MM
                and record["travel"][name] <= HALF_RANGE_MM
                for record in people.values()
            )
            result["max_drum_travel_mm"] = max(
                p["travel"][name] for p in people.values()
            )
        if name != "middle_back":
            result["paired_against_middle_back"] = {
                metric: paired_correlation_change(row["per_person"], baseline, metric)
                for metric in ("median_trial_waveform_r", "depth_r")
            }
        rows[name] = result
    return rows


def report(data):
    folders = sorted(
        (p for p in data.glob("Spiro*") if p.is_dir() and p.name[5:].isdigit()),
        key=lambda p: int(p.name[5:]),
    )
    people = [(folder.name, participant(folder)) for folder in folders]
    eligible = [
        (name, record) for name, record in people if record and record["trials"]
    ]
    development = dict(eligible[:DEVELOPMENT_WEARERS])
    held_out = dict(eligible[DEVELOPMENT_WEARERS:])
    if not held_out:
        raise ValueError("Need development and held-out participants")
    training = cohort(development)
    selected = max(
        (name for name in PLACEMENTS if "control_score" in training[name]),
        key=lambda name: training[name]["control_score"],
    )
    return clean(
        {
            "source": DATASET,
            "selected_on_development": selected,
            "development_people": len(development),
            "held_out_people": len(held_out),
            "held_out_trials": sum(len(p["trials"]) for p in held_out.values()),
            "development": training,
            "held_out": cohort(held_out),
        }
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        print(json.dumps(report(args.data), indent=2, allow_nan=False))
