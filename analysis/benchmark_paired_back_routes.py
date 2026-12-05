# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "pyxdf==1.17.5", "pandas==3.0.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///

"""Compare back strap routes on the same recorded breaths with paired H10 timing."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_back_path_geometry import route_lengths
from benchmark_linkage_ble import COUNT, captures
from benchmark_paired_packet_phase import packet_phase_readout, standing_waves
from benchmark_paired_rotor_geometry import read_three_axes, setup, wide_drum_inputs
from benchmark_rotor_axis_setup import ADJUSTED_HOLDS_S, FULL_HOLDS_S
from benchmark_standing_chest_depth import DATASET, clean, paired_trial
from benchmark_straight_back_packets import (
    modeled_travel,
    standing_setup,
    summarize_standing,
)
from benchmark_straight_back_support import AXLES, DRIVE, cohorts, select_axis
from threadpoolctl import threadpool_limits

ROUTES = ("straight", "guided", "contact", "guide_out_10")
PHASES = (0, COUNT // 2)


def route_scores(held_out, *, axis, geometry, quiet):
    records = {}
    wearers = held_out["straight"]
    if not wearers or any(
        wearers.keys() != tracks.keys() for tracks in held_out.values()
    ):
        raise ValueError("Every route must have the same standing wearers")
    for wearer, track in wearers.items():
        tracks = [(name, held_out[name][wearer]) for name in ROUTES]
        scales = {"reference": track["reference_scale"]}
        settings = {}
        for route, other in tracks:
            if other["reference_scale"] != scales["reference"]:
                raise ValueError(f"Different spirometer setup for {wearer}")
            settings[route] = standing_setup(other, axis, 0)
        trials = {}
        for index, group in enumerate(
            zip(*(t["trials"] for _, t in tracks), strict=True)
        ):
            time, _, motion, sync, end, reference = group[0]
            waves = {}
            for (route, other), (t, displacement, body, cue, stop, spiro) in zip(
                tracks, group, strict=True
            ):
                if stop != end or not all(
                    np.array_equal(a, b, equal_nan=True)
                    for a, b in (
                        (t, time),
                        (body, motion),
                        (cue, sync),
                        (spiro, reference),
                    )
                ):
                    raise ValueError(
                        f"Routes must use the same standing trial for {wearer}"
                    )
                anchors, scale = settings[route]
                signals = standing_waves(
                    time,
                    displacement,
                    motion[:, len(AXLES) :],
                    anchors,
                    index % 3 * (COUNT // 3),
                    axis=axis,
                    geometry=geometry,
                    quiet=quiet,
                    phases=PHASES,
                )
                optical = f"{route} / optical path"
                waves[optical] = signals.pop("optical width")
                scales[optical] = (0, other["span"])
                for name, levels in signals.items():
                    waves[f"{route} / {name}"] = levels
                    scales[f"{route} / {name}"] = scale
            if trial := paired_trial(
                (time, waves, sync),
                reference,
                match_waveforms=True,
                step_signals=waves,
                phase_calibration=scales,
            ):
                trials[index] = trial
        if trials:
            records[wearer] = {"trials": trials, "scales": scales, "setup_sign": {}}
    return summarize_standing(records, tuple(k for k in scales if k != "reference"))


def hold_route_scores(geometry, quiet):
    travel, posture, time = wide_drum_inputs()
    # Round the previously measured cohort median width and guide gap to mm.
    width = 211 + DRIVE.distance(travel)
    zeros = np.zeros_like(width)
    left = np.zeros((len(time), 3))
    right = np.column_stack((width, zeros, zeros))
    outward = np.tile([0, 1, 0], (len(time), 1))
    slip = np.zeros_like(time)
    for (start, _), (_, adjusted_stop) in zip(
        FULL_HOLDS_S, ADJUSTED_HOLDS_S, strict=True
    ):
        slip[(time >= start + 2) & (time < adjusted_stop)] = 2
    paths = [
        route_lengths(
            left, np.column_stack((width / 2, 2 + delta, zeros)), right, outward
        )
        for delta in (zeros, slip)
    ]

    scores = {}
    for route in ROUTES:
        readings = []
        for path in paths:
            rotor = modeled_travel(path[route] - path[route][0], zeros, tilt_transfer=0)
            tick, levels, _ = packet_phase_readout(
                rotor, posture, 0, 0, quiet, 0, geometry
            )
            readings.append(DRIVE.distance(levels))
        normal, shifted = readings
        row = {
            "held_level_mm": [],
            "false_step_mm": [],
            "reversal_mm": [],
            "complete_holds": 0,
        }
        for (start, end), (adjusted_start, adjusted_end) in zip(
            FULL_HOLDS_S, ADJUSTED_HOLDS_S, strict=True
        ):
            hold = (tick >= start) & (tick < end)
            before = (tick >= end - 1) & hold
            after = (
                (tick >= adjusted_end - 1)
                & (tick >= adjusted_start)
                & (tick < adjusted_end)
            )
            row["complete_holds"] += int(np.isfinite(shifted[hold]).all())
            old = np.median(shifted[before])
            new = np.median(shifted[after])
            row["held_level_mm"].append(old)
            row["false_step_mm"].append(np.median(shifted[before] - normal[before]))
            row["reversal_mm"].append(np.sign(old) * (old - new))
        scores[route] = row
    return scores


def report(optics, chamber):
    development, straight = cohorts(optics, track_reader=read_three_axes)
    axis = select_axis(development, columns=slice(len(AXLES)))
    held_out = {"straight": straight}
    for route in ROUTES[1:]:
        _, held_out[route] = cohorts(optics, route=route, track_reader=read_three_axes)
    delays, _ = captures(chamber)
    quiet = delays["quiet"]
    geometry = setup(20)
    return clean(
        {
            "standing_source": DATASET,
            "chamber_source": "https://doi.org/10.5281/zenodo.23750299",
            "axle_degrees_from_front_to_back": AXLES[axis],
            "held_out_quiet": route_scores(
                held_out, axis=axis, geometry=geometry, quiet=quiet
            ),
            "hold_with_guide_shift": hold_route_scores(geometry, quiet),
        }
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--optics", type=Path, required=True)
    cli.add_argument("--chamber", type=Path, required=True)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        print(json.dumps(report(args.optics, args.chamber), indent=2, allow_nan=False))
