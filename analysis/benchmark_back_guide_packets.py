# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare straight and guided back straps through the live packet tracker."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_back_path_geometry import MARKERS, route_lengths, unit_rows
from benchmark_linkage_packets import READOUTS
from benchmark_standing_chest_depth import (
    DATASET,
    DT,
    back_frame,
    clean,
    paired_trial,
    previous_sample,
    read_camera,
    relative_seconds,
    trial_files,
)
from benchmark_standing_strap import HALF_RANGE_MM, SETUP_S, calibration
from benchmark_straight_back_packets import (
    ANCHORS,
    PACKET_SAMPLES,
    STANDING_ARRIVAL,
    measure_travel,
    modeled_travel,
    summarize_standing,
)
from benchmark_straight_back_reversals import CHANGE_THRESHOLD_MM
from benchmark_straight_back_support import DRIVE, cohorts, select_axis
from threadpoolctl import threadpool_limits

ROUTES = ("straight", "half guided", "guided")
PLAY_MM = 0.05
TRANSFER = 0.1875
RATE = 200
GUIDE_STEP_MM = 2.0
PHASES = (0, PACKET_SAMPLES // 3, 2 * PACKET_SAMPLES // 3)
MODES = tuple(
    name
    for route in ROUTES
    for name in (
        f"{route} optical",
        *(
            f"{route} {arrival} {readout}"
            for arrival in STANDING_ARRIVAL
            for readout in READOUTS
        ),
    )
)


def route_mix(straight, guided):
    return {
        "straight": straight,
        "half guided": (straight + guided) * 0.5,
        "guided": guided,
    }


def guide_perturbation(left, center, right, outward, step):
    chord = unit_rows(right - left)
    normal = unit_rows(
        outward - np.sum(outward * chord, axis=-1, keepdims=True) * chord
    )
    before = route_lengths(left, center, right, outward)
    after = route_lengths(left, center + step * normal, right, outward)
    return route_mix(
        after["straight"] - before["straight"], after["guided"] - before["guided"]
    )


def fixed_mount(displacement, support):
    return modeled_travel(displacement, support, play=PLAY_MM, tilt_transfer=TRANSFER)


def compare_standing(straight, guided, axis):
    if straight.keys() != guided.keys():
        raise ValueError("The two routes must have the same standing participants")
    records = {}
    travel_bounds = {route: [] for route in ROUTES}
    for wearer, track in straight.items():
        peer = guided[wearer]
        setup = route_mix(track["setup_input"], peer["setup_input"])
        angles = track["setup_angle"][:, axis]
        anchors = {}
        scales = {"reference": track["reference_scale"]}
        travel = {}
        for route, length in setup.items():
            scales[f"{route} optical"] = calibration(length)
            anchors[route] = np.nanquantile(
                fixed_mount(length, angles), [0.05, 0.50, 0.95]
            )
            height = DRIVE.distance(anchors[route])
            for name in MODES:
                if name.startswith(route + " ") and name != f"{route} optical":
                    scales[name] = (float(height[1]), float(np.ptp(height)))
            travel[route] = float(np.nanmax(abs(DRIVE.position(length))))
        trials = {}
        for index, (first, second) in enumerate(
            zip(track["trials"], peer["trials"], strict=True)
        ):
            time, displacement, angle, sync, _, reference = first
            if not np.array_equal(time, second[0]) or not np.array_equal(
                reference, second[-1], equal_nan=True
            ):
                raise ValueError("Standing paths must share their time and reference")
            waves = {}
            for route, length in route_mix(displacement, second[1]).items():
                waves[f"{route} optical"] = length
                travel[route] = max(
                    travel[route], float(np.nanmax(abs(DRIVE.position(length))))
                )
                tilt = fixed_mount(length, angle[:, axis])
                for arrival in STANDING_ARRIVAL:
                    clock, positions = measure_travel(
                        tilt, anchors[route], RATE, PHASES[index % len(PHASES)], arrival
                    )
                    for readout, height in zip(READOUTS, positions.T, strict=True):
                        waves[f"{route} {arrival} {readout}"] = previous_sample(
                            clock, height, np.round(time, 9)
                        )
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
            for route, bound in travel.items():
                travel_bounds[route].append(bound)
    return {
        **summarize_standing(records, MODES),
        "mechanical_headroom": {
            route: {
                "within_20_mm": sum(x <= HALF_RANGE_MM for x in bounds),
                "max_mm": max(bounds),
            }
            for route, bounds in travel_bounds.items()
        },
    }


def setup_snapshots(folder):
    setup_path = trial_files(folder / "Full Marker Set", ".npy")["test1"]
    data = read_camera(setup_path, relative_to_back=True, extra_markers=MARKERS)
    stamps = relative_seconds(data["time_merged"])
    _, anterior = back_frame(data["xyz"])
    points = [data["xyz"][marker] for marker in MARKERS] + [-anterior]
    valid = (stamps - stamps[0] < SETUP_S) & np.isfinite(np.stack(points)).all(
        axis=(0, 2)
    )
    points = [point[valid] for point in points]
    paths = route_lengths(*points)
    widths = paths["straight"]
    targets = np.quantile(widths, [0.05, 0.50, 0.95])
    samples = np.argmin(abs(widths[None, :] - targets[:, None]), axis=1)
    nominal = route_mix(paths["straight"], paths["guided"])
    centers = {route: float(np.median(length)) for route, length in nominal.items()}
    for index in samples:
        yield (
            [point[index] for point in points],
            {
                route: length[index] - centers[route]
                for route, length in nominal.items()
            },
        )


def guide_hold_scores(root, people):
    rows = {route: [] for route in ROUTES}
    clock = np.arange(9 / DT) * DT
    ramp = np.clip((clock - 4.0) / 0.5, 0, 1)
    for wearer in people:
        for points, center in setup_snapshots(root / wearer):
            for step in (-GUIDE_STEP_MM, GUIDE_STEP_MM):
                for route, movement in guide_perturbation(*points, step).items():
                    path = center[route] + movement * ramp
                    travel = fixed_mount(path, np.zeros_like(path))
                    for phase in PHASES:
                        t, positions = measure_travel(
                            travel, ANCHORS, RATE, phase, "jitter"
                        )
                        height = positions[:, READOUTS.index("last 30 ms")]
                        false_step = abs(
                            np.median(height[t >= 8.0])
                            - np.median(height[(t >= 3.0) & (t < 4.0)])
                        )
                        rows[route].append(false_step)
    return {
        route: {
            "tests": len(values),
            "false_steps": int(
                np.count_nonzero(np.asarray(values) >= CHANGE_THRESHOLD_MM)
            ),
            "median_mm": float(np.median(values)),
            "max_mm": max(values),
        }
        for route, values in rows.items()
    }


def report(root):
    straight_dev, straight_held = cohorts(root)
    guided_dev, guided_held = cohorts(root, route="guided")
    axis = select_axis(straight_dev)
    development = compare_standing(straight_dev, guided_dev, axis)
    dev_holds = guide_hold_scores(root, straight_dev)
    eligible = [route for route in ROUTES if dev_holds[route]["false_steps"] == 0]
    scores = development["readouts"]
    route, readout = max(
        ((route, readout) for route in eligible for readout in READOUTS),
        key=lambda item: min(
            scores[f"{item[0]} {arrival} {item[1]}"]["control_score"]
            for arrival in STANDING_ARRIVAL
        ),
    )
    return clean(
        {
            "source": DATASET,
            "selected_route": route,
            "selected_readout": readout,
            "development": development,
            "development_guide_holds": dev_holds,
            "held_out": compare_standing(straight_held, guided_held, axis),
            "held_out_guide_holds": guide_hold_scores(root, straight_held),
        }
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        print(json.dumps(report(args.data), indent=2, allow_nan=False))
