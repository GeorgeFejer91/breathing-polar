# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "threadpoolctl==3.6.0"]
# ///
"""Compare sparse optical strap paths and an H10 rotor model against standing spirometry."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_circumference_linkage import ROTOR_RADIUS_MM, rotor_samples
from benchmark_linkage_headroom import MIN_SETUP_TRAVEL_MM
from benchmark_optical_linkage import transmitted_travel
from benchmark_standing_chest_depth import (
    DATASET,
    DT,
    back_frame,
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
from threadpoolctl import threadpool_limits

PATHS = {
    "front_width": ("L11_4", "L13_4"),
    "front_chest": ("L11_4", "L9_4", "L13_4"),
    "back_chest": ("L4_3", "L1_3", "L7_3"),
    "chest_loop": ("L11_4", "L9_4", "L13_4", "L4_3", "L1_3", "L7_3", "L11_4"),
    "lower_loop": ("L11_7", "L9_8", "L13_7", "L4_7", "L1_7", "L7_7", "L11_7"),
}
MARKERS = set().union(*PATHS.values())
MECHANICAL = {
    "rotor_1x": (1, 0, "latest"),
    "rotor_2x": (2, 0, "latest"),
    "rotor_2x_with_roll": (2, 1, "latest"),
    "rotor_2x_opposite_roll": (2, -1, "latest"),
    "rotor_reduced": (0.5, 0, "latest"),
    "rotor_reduced_lead": (0.5, 0, "sample_lead"),
    "rotor_reduced_lead_with_roll": (0.5, 1, "sample_lead"),
    "rotor_reduced_mean": (0.5, 0, "mean"),
    "rotor_reduced_mean_lead": (0.5, 0, "mean_lead"),
    "rotor_reduced_mean_lead_with_roll": (0.5, 1, "mean_lead"),
}
OUTPUTS = (*PATHS, "weighted_loops", *MECHANICAL, "shape")
PACKET_TICKS = round(0.180 / DT)
PLAY_MM = 0.10
HALF_RANGE_MM = 20
SETUP_S = 20


def path_length(points):
    return np.linalg.norm(np.diff(points, axis=1), axis=-1).sum(axis=1)


def simulate_rotor(
    extension,
    support_roll,
    gain,
    *,
    lead_span=None,
    average_packet=False,
    play_mm=PLAY_MM,
):
    """Use each completed 180 ms block's latest 50 Hz position. Travel is in mm."""
    valid = np.isfinite(extension) & np.isfinite(support_roll)
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    decoded = np.full_like(extension, np.nan)
    for i, j in edges.reshape(-1, 2):
        travel = transmitted_travel(gain * extension[i:j], play_mm, relaxation=0)
        angle_as_travel = travel + ROTOR_RADIUS_MM * support_roll[i:j]
        decoded[i:j] = rotor_samples(angle_as_travel, center=0) / gain
    last_complete = (np.arange(len(extension)) // PACKET_TICKS) * PACKET_TICKS - 1
    ends = np.arange(PACKET_TICKS - 1, len(extension), PACKET_TICKS)
    rows = decoded[ends[:, None] + np.arange(1 - PACKET_TICKS, 1)]
    if average_packet:
        mean = rows[:, 0] + (rows - rows[:, :1]).mean(axis=-1)
        if lead_span is not None and len(mean):
            delta = np.diff(mean, prepend=mean[0])
            mean += np.clip(
                np.where(np.isfinite(delta), delta, 0), -lead_span / 4, lead_span / 4
            )
        decoded[ends] = mean
    held = np.where(last_complete >= 0, decoded[last_complete], np.nan)
    if lead_span is None or average_packet:
        return held
    third = PACKET_TICKS // 3
    steps = np.diff(rows.reshape(-1, 3, third).mean(axis=-1), axis=-1)
    consistent = steps[:, 0] * steps[:, 1] > 0
    velocity = np.where(
        consistent, np.sign(steps[:, 0]) * np.min(abs(steps), axis=-1) / (third * DT), 0
    )
    velocity_at_tick = (
        velocity[np.maximum(0, last_complete // PACKET_TICKS)]
        if len(ends)
        else np.zeros(len(extension))
    )
    age = (np.arange(len(extension)) - last_complete) * DT
    return held + np.clip(
        velocity_at_tick * (age + 0.10), -lead_span / 4, lead_span / 4
    )


def geometry(data, axes):
    grid, waves, sync = camera_waves(data, axes)
    stamps = relative_seconds(data["time_merged"])
    elapsed = stamps - stamps[0]
    front = supported(grid, relative_seconds(data["time_front"]) - stamps[0])
    back = supported(grid, relative_seconds(data["time_back"]) - stamps[0])
    markers = data["xyz"]

    def available(values, coverage):
        return np.where(coverage, sample(elapsed, values, grid), np.nan)

    for name, path in PATHS.items():
        points = np.stack([markers[marker] for marker in path], axis=1)
        coverage = (
            back
            if name == "back_chest"
            else front
            if name.startswith("front")
            else front & back
        )
        length = available(path_length(points), coverage)
        # Match the optical mode's trailing 200 ms average and retain camera gaps.
        finite = np.isfinite(length)
        count = np.convolve(finite.astype(int), np.ones(10, dtype=int))[: len(grid)]
        mean = np.convolve(np.where(finite, length, 0), np.ones(10) / 10)[: len(grid)]
        waves[name] = np.where(count == 10, mean, np.nan)
        if name == "back_chest":
            contact_length = length
    waves["weighted_loops"] = 0.25 * waves["chest_loop"] + 0.75 * waves["lower_loop"]
    back_up, back_forward = back_frame(markers)
    lateral = np.cross(back_up, back_forward)
    roll = np.arctan2(lateral @ axes[0], back_up @ axes[0])
    return (
        grid,
        {k: waves[k] for k in OUTPUTS if k in waves},
        sync,
        contact_length,
        available(roll, back),
    )


def modeled_waves(waves, contact, roll, neutral, setup_span):
    return {
        **waves,
        **{
            name: simulate_rotor(
                contact - neutral,
                roll * sign,
                gain,
                lead_span=setup_span if mode.endswith("_lead") else None,
                average_packet=mode.startswith("mean"),
            )
            + neutral
            for name, (gain, sign, mode) in MECHANICAL.items()
        },
    }


def calibration(values):
    finite = values[np.isfinite(values)]
    if not len(finite):
        return None
    low, high = np.quantile(finite, (0.05, 0.95))
    return (float((high + low) / 2), float(high - low)) if high - low > 1e-8 else None


def participant(folder, *, mechanical=MECHANICAL, build_waves=modeled_waves):
    camera = trial_files(folder / "Full Marker Set", ".npy")
    reference = trial_files(folder / "Spirometer Files", ".txt")
    if "test1" not in camera:
        return None

    def load(path):
        return read_camera(path, relative_to_back=True, extra_markers=MARKERS)

    original = load(camera["test1"])
    axes = setup_axes(original["xyz"])
    t, waves, _, contact, roll = geometry(original, axes)
    early = t < SETUP_S
    neutral = float(np.nanmedian(contact[early]))
    if not np.isfinite(neutral):
        return None
    length_setup = calibration(waves["back_chest"][early])
    if length_setup is None:
        return None
    signals = build_waves(waves, contact, roll, neutral, length_setup[1])
    scales = {k: calibration(v[early]) for k, v in signals.items()}
    if "test1" in reference:
        ref = np.loadtxt(reference["test1"], skiprows=1)
        scales["reference"] = calibration(
            ref[ref[:, 0] - ref[0, 0] < SETUP_S * 1000, 1]
        )
    comparison_scales = (
        {
            k: scales[k]
            for k in (*mechanical, "back_chest", "shape", "reference")
            if scales.get(k)
        }
        if scales.get("reference")
        else None
    )
    zero_roll = np.zeros_like(roll)
    direct_setup = {
        gain: calibration(simulate_rotor(contact - neutral, zero_roll, gain)[early])
        for gain in {recipe[0] for recipe in mechanical.values()}
    }
    observed_span = {
        k: direct_setup[gain][1] * gain if direct_setup[gain] else 0
        for k, (gain, _, _) in mechanical.items()
    }
    position_max = {
        k: float(np.nanmax(abs(gain * (contact[early] - neutral))))
        for k, (gain, _, _) in mechanical.items()
    }
    record = {"trials": {}, "setup_sign": {}}
    for key in sorted((camera.keys() & reference.keys()) - {"test1"}):
        t, waves, sync, contact, roll = geometry(load(camera[key]), axes)
        waves = build_waves(waves, contact, roll, neutral, length_setup[1])
        reference_data = np.loadtxt(reference[key], skiprows=1)
        trial = paired_trial(
            (t, waves, sync),
            reference_data,
            match_waveforms=True,
            step_signals=mechanical,
            phase_calibration=comparison_scales,
        )
        if trial:
            record["trials"][key] = trial
        # Check the whole recorded tracking interval, including the later sync breath.
        excursion = np.nanmax(abs(contact - neutral))
        for name, (gain, _, _) in mechanical.items():
            position_max[name] = max(position_max[name], gain * excursion)
    return {
        **record,
        "scales": scales,
        "setup_rotor_span": observed_span,
        "maximum_geometry_mm": position_max,
    }


def median_or_none(items):
    return float(np.median(items)) if len(items) else None


def summarize_transport(people, name, *, outputs=OUTPUTS):
    by_person = []
    for record in people.values():
        setup = record["scales"].get(name)
        reference = record["scales"].get("reference")
        if not setup or not reference:
            continue
        breaths, phase = [], []
        for trial in record["trials"].values():
            for b in trial["shifts"][0]["breaths"]:
                if all(b[mode] is not None for mode in outputs):
                    breaths.append(b[name] / b["liters"] * reference[1] / setup[1])
            metrics = trial.get("phase", {}).get(name, {})
            if metrics.get("phase_locking") is not None:
                phase.append(metrics)
        if breaths:
            by_person.append(
                {
                    "fall_gain": np.median(breaths),
                    **{
                        key: median_or_none(
                            [v[key] for v in phase if v[key] is not None]
                        )
                        for key in (
                            "phase_locking",
                            "phase_coverage",
                            "mean_phase_offset_degrees",
                            "peak_mae",
                            "trough_mae",
                        )
                    },
                }
            )
    return {
        k: median_or_none([p[k] for p in by_person if p[k] is not None])
        for k in (
            "fall_gain",
            "phase_locking",
            "phase_coverage",
            "mean_phase_offset_degrees",
            "peak_mae",
            "trough_mae",
        )
    }


def report(data):
    people = {}
    for folder in sorted(data.glob("Spiro*")):
        if folder.is_dir() and folder.name[5:].isdigit():
            person = participant(folder)
            if person is not None:
                people[folder.name] = person
    if not people:
        raise ValueError("No valid standing setup recordings")

    def concordant(t):
        return abs(t["sync_lag_s"] - t["xcorr_lag_s"]) <= 0.5

    trials = [
        trial for person in people.values() for trial in person["trials"].values()
    ]
    geometry_summary = {}
    for name in MECHANICAL:
        rows = [
            (p["setup_rotor_span"][name], p["maximum_geometry_mm"][name])
            for p in people.values()
        ]
        geometry_summary[name] = {
            "setup_span_median_mm": float(np.median([s for s, _ in rows])),
            "largest_travel_mm": float(max(t for _, t in rows)),
            "qualified": sum(
                s >= MIN_SETUP_TRAVEL_MM and t <= HALF_RANGE_MM for s, t in rows
            ),
        }
    return clean(
        {
            "source": DATASET,
            "participants": len(people),
            "trials": len(trials),
            "concordant_trials": sum(map(concordant, trials)),
            "matched": summarize(
                people, required=OUTPUTS, outputs=OUTPUTS, oriented_sites=()
            ),
            "matched_concordant": summarize(
                people,
                required=OUTPUTS,
                outputs=OUTPUTS,
                oriented_sites=(),
                selection=concordant,
            ),
            "paired_level_and_phase": {
                k: summarize_transport(people, k)
                for k in ("back_chest", *MECHANICAL, "shape")
            },
            "rotor_headroom": geometry_summary,
        }
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        print(json.dumps(report(args.data), indent=2, allow_nan=False))
