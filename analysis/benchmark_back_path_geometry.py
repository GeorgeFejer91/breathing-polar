# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare a three-point back strap with straight-span and placement alternatives."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_linkage_headroom import MIN_SETUP_TRAVEL_MM
from benchmark_packet_trends import (
    RECIPE_BY_NAME,
    SHORT_MEDIAN,
    completed_packet_outputs,
)
from benchmark_standing_chest_depth import (
    DATASET,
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
from benchmark_standing_strap import (
    HALF_RANGE_MM,
    SETUP_S,
    calibration,
    simulate_rotor,
    summarize_transport,
)
from threadpoolctl import threadpool_limits

MARKERS = ("L4_3", "L1_3", "L7_3")
ROUTES = (
    "guided",
    "straight",
    "contact",
    "excess",
    "guide_left_20",
    "guide_right_20",
    "guide_out_10",
    "guide_out_20",
    "anchors_out_10",
    "anchors_in_15",
    "anchors_in_30",
)
MODELS = {
    "guided_packet_mean": ("guided", False),
    "straight_packet_mean": ("straight", False),
    "guided_packet_trend": ("guided", True),
    "straight_packet_trend": ("straight", True),
    "straight_setup_packet_trend": ("straight", True),
    "contact_packet_trend": ("contact", True),
    "guide_out_10_packet_trend": ("guide_out_10", True),
}
OUTPUTS = (*ROUTES, *MODELS, "shape")


def unit_rows(vectors):
    norm = np.linalg.norm(vectors, axis=-1, keepdims=True)
    finite = np.isfinite(norm) & (norm > 0)
    return np.divide(vectors, norm, out=np.full_like(vectors, np.nan), where=finite)


def path(left, center, right):
    return np.linalg.norm(center - left, axis=-1) + np.linalg.norm(
        right - center, axis=-1
    )


def route_lengths(left, center, right, outward):
    """Use measured points, plus rigid offsets in the current torso frame."""
    chord = right - left
    width = np.linalg.norm(chord, axis=-1)
    lateral = unit_rows(chord)
    normal = unit_rows(
        outward - np.sum(outward * lateral, axis=-1, keepdims=True) * lateral
    )
    middle = center - left
    along = np.sum(middle * lateral, axis=-1)
    gap = np.sum(middle * normal, axis=-1)
    # A two-segment transverse path contacts the middle point only if it protrudes.
    # At zero protrusion both segments add up to the straight span.
    lift = np.maximum(0, gap)
    length = path(left, center, right)
    return {
        "guided": length,
        "straight": width,
        "contact": np.hypot(along, lift) + np.hypot(width - along, lift),
        "excess": length - width,
        "guide_left_20": path(left, center - 20 * lateral, right),
        "guide_right_20": path(left, center + 20 * lateral, right),
        "guide_out_10": path(left, center + 10 * normal, right),
        "guide_out_20": path(left, center + 20 * normal, right),
        "anchors_out_10": path(left, center - 10 * normal, right),
        "anchors_in_15": path(left + 15 * lateral, center, right - 15 * lateral),
        "anchors_in_30": path(left + 30 * lateral, center, right - 30 * lateral),
        "outward_gap": gap,
    }


def read_routes(data, axes):
    grid, waves, sync = camera_waves(data, axes)
    xyz = data["xyz"]
    _, anterior = back_frame(xyz)
    lengths = route_lengths(*(xyz[marker] for marker in MARKERS), -anterior)
    stamps = relative_seconds(data["time_merged"])
    back = supported(grid, relative_seconds(data["time_back"]) - stamps[0])
    direct = {
        k: np.where(back, sample(stamps - stamps[0], v, grid), np.nan)
        for k, v in lengths.items()
    }
    filtered = {"shape": waves["shape"]}
    for k in ROUTES:
        v = direct[k]
        finite = np.isfinite(v)
        count = np.convolve(finite.astype(int), np.ones(10, dtype=int))[: len(grid)]
        mean = np.convolve(np.where(finite, v, 0), np.ones(10) / 10)[: len(grid)]
        filtered[k] = np.where(count == 10, mean, np.nan)
    return grid, filtered, sync, direct


def model_outputs(raw, settings, straight_setup_gain):
    estimates = {}
    for name, (route, use_trend) in MODELS.items():
        neutral, span = settings[route]
        x = raw[route] - neutral
        gain = straight_setup_gain if name == "straight_setup_packet_trend" else 0.5
        mean = simulate_rotor(x, np.zeros_like(x), gain, average_packet=True)
        if use_trend:
            recipe = RECIPE_BY_NAME[SHORT_MEDIAN]
            mean = completed_packet_outputs(mean, (recipe,), span)[recipe.name]
        estimates[name] = mean + neutral
    return estimates


def drum_span(displacement, gain):
    estimate = simulate_rotor(displacement, np.zeros_like(displacement), gain)
    span = calibration(estimate)
    return span[1] * gain if span else 0


def choose_straight_gain(displacement):
    if drum_span(displacement, 0.5) >= MIN_SETUP_TRAVEL_MM:
        return 0.5
    return 1.0


def participant(folder):
    cameras = trial_files(folder / "Full Marker Set", ".npy")
    references = trial_files(folder / "Spirometer Files", ".txt")
    if "test1" not in cameras:
        return None

    def load(name):
        return read_camera(cameras[name], relative_to_back=True, extra_markers=MARKERS)

    setup = load("test1")
    axes = setup_axes(setup["xyz"])
    time, waves, _, raw = read_routes(setup, axes)
    early = time < SETUP_S
    path_calibration = {k: calibration(waves[k][early]) for k, _ in MODELS.values()}
    if any(v is None for v in path_calibration.values()):
        return None
    settings = {
        k: (float(np.nanmedian(raw[k][early])), measure[1])
        for k, measure in path_calibration.items()
    }
    displacement = raw["straight"][early] - settings["straight"][0]
    straight_setup_gain = choose_straight_gain(displacement)
    initial = {**waves, **model_outputs(raw, settings, straight_setup_gain)}
    scales = {k: calibration(x[early]) for k, x in initial.items()}
    if "test1" in references:
        ref = np.loadtxt(references["test1"], skiprows=1)
        scales["reference"] = calibration(
            ref[ref[:, 0] - ref[0, 0] < SETUP_S * 1000, 1]
        )
    phase = (
        {k: v for k, v in scales.items() if v is not None}
        if scales.get("reference")
        else None
    )
    setup_travel = {}
    max_travel = {}
    for k, (neutral, _) in settings.items():
        displacement = raw[k][early] - neutral
        setup_travel[k] = drum_span(displacement, 0.5)
        max_travel[k] = float(np.nanmax(abs(displacement))) / 2
    displacement = raw["straight"][early] - settings["straight"][0]
    setup_travel["straight_setup"] = drum_span(displacement, straight_setup_gain)
    trials = {}
    for name in sorted((cameras.keys() & references.keys()) - {"test1"}):
        time, waves, sync, track = read_routes(load(name), axes)
        trial = paired_trial(
            (
                time,
                {**waves, **model_outputs(track, settings, straight_setup_gain)},
                sync,
            ),
            np.loadtxt(references[name], skiprows=1),
            match_waveforms=True,
            step_signals=MODELS,
            phase_calibration=phase,
        )
        if trial is None:
            continue
        trials[name] = trial
        for key, (neutral, _) in settings.items():
            max_travel[key] = max(
                max_travel[key], float(np.nanmax(abs(track[key] - neutral))) / 2
            )
    gap = raw["outward_gap"][early & np.isfinite(raw["outward_gap"])]
    max_travel["straight_setup"] = max_travel["straight"] * 2 * straight_setup_gain
    return {
        "setup_sign": {},
        "scales": scales,
        "trials": trials,
        "maximum_travel_mm": max_travel,
        "setup_drum_span_mm": setup_travel,
        "straight_setup_gain": straight_setup_gain,
        "setup_gap_mm": float(np.median(gap)),
        "setup_contact_fraction": float(np.mean(gap > 0)),
        "setup_width_mm": float(np.nanmedian(raw["straight"][early])),
    }


def settle_challenge(width, gap, span):
    """Disturb the center only, then make the anchors move on the next true breath step."""
    left = np.tile([0.0, 0, 0], (3, 1))
    right = np.array([[width, 0, 0], [width, 0, 0], [width + span * 0.12, 0, 0]])
    guide = np.array(
        [[width / 2, gap, 0], [width / 2, gap + 2, 0], [right[-1, 0] / 2, gap + 2, 0]]
    )
    posterior = np.tile([0.0, 1, 0], (3, 1))
    paths = route_lengths(left, guide, right, posterior)
    return {
        k: {
            "guide_motion_error_mm": float(v[1] - v[0]),
            "true_small_span_change_mm": float(v[2] - v[1]),
        }
        for k, v in paths.items()
        if k in ("guided", "straight", "contact", "guide_out_10")
    }


def report(data):
    people = {
        p.name: participant(p)
        for p in sorted(data.glob("Spiro*"))
        if p.is_dir() and p.name[5:].isdigit()
    }
    people = {k: v for k, v in people.items() if v is not None}
    if not people:
        raise ValueError("No valid standing setup records")
    scores = summarize(people, required=OUTPUTS, outputs=OUTPUTS, oriented_sites=())
    for name, row in scores.items():
        row.update(summarize_transport(people, name, outputs=OUTPUTS))
        row["setup_span"] = float(
            np.median(
                [p["scales"][name][1] for p in people.values() if p["scales"].get(name)]
            )
        )
        row["setup_unit"] = "liters" if name == "shape" else "mm"
    geometry = {}
    for route in next(iter(people.values()))["setup_drum_span_mm"]:
        setup = [p["setup_drum_span_mm"][route] for p in people.values()]
        travel = [p["maximum_travel_mm"][route] for p in people.values()]
        geometry[route] = {
            "setup_drum_span_p50_mm": float(np.median(setup)),
            "largest_travel_mm": max(travel),
            "fits_and_readable": sum(
                s >= MIN_SETUP_TRAVEL_MM and t <= HALF_RANGE_MM
                for s, t in zip(setup, travel, strict=True)
            ),
        }
    width, gap, contact = (
        float(np.median([p[key] for p in people.values()]))
        for key in ("setup_width_mm", "setup_gap_mm", "setup_contact_fraction")
    )
    return clean(
        {
            "source": DATASET,
            "participants": len(people),
            "trials": sum(len(p["trials"]) for p in people.values()),
            "matched": scores,
            "headroom": geometry,
            "straight_setup_direct_drive": sum(
                p["straight_setup_gain"] == 1 for p in people.values()
            ),
            "setup_width_mm": width,
            "setup_gap_mm": gap,
            "setup_contact_fraction": contact,
            "synthetic_guide_motion_during_hold": settle_challenge(
                width, gap, scores["straight"]["setup_span"]
            ),
        }
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        output = json.dumps(report(args.data), indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(output, encoding="utf-8")
    else:
        print(output, end="")
