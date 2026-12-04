# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0"]
# ///
"""Compare virtual tilt sensor positions on real, supine chest motion."""

import argparse
import json
from itertools import pairwise
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from polar_depth_posture import fit_depth_dependent_posture
from polar_lean_projection import minimax_weights
from polar_signal_processing import HZ, ema
from polar_voluntary_tracker import ThreeLevelCalibration, fit_posture_calibration
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation
from score_wearer_control import hold, waveform

SOURCE_HZ = 100
LEAN_DEGREES = 2.0
MIN_BELT_SPAN_MM = 0.5
MIN_TILT_SPAN = 0.002
SITE_ROWS = ("upper", "middle", "lower")
SITE_COLUMNS = ("left_side", "center", "right_side")
HOLD_WEARERS = (1, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11)
DEPTH_COMPARISONS = (
    "upright_anchors",
    "middle_posture_anchors",
    "all_depth_posture_anchors",
    "posture_dependent_anchors",
)


def unit(vectors):
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def shape_frame(patch):
    """Model the orientation of a device bridging a rectangle of four markers."""
    lateral = unit(
        (patch[:, 0, 1] + patch[:, 1, 1]) - (patch[:, 0, 0] + patch[:, 1, 0])
    )
    longitudinal = (patch[:, 0, 0] + patch[:, 0, 1]) - (patch[:, 1, 0] + patch[:, 1, 1])
    lateral_projection = np.sum(longitudinal * lateral, axis=1, keepdims=True)
    headward = unit(longitudinal - lateral_projection * lateral)
    normal = np.cross(lateral, headward)
    return np.stack((lateral, headward, normal), axis=1)


def quiet_holds(switch, nasal):
    """Find hand-switch pairs whose trimmed interval has low nasal variation."""
    pressed = switch > 2.5
    starts = np.flatnonzero(np.diff(np.r_[False, pressed].astype(int)) == 1)
    filtered = sosfiltfilt(butter(2, 1.0, fs=SOURCE_HZ, output="sos"), nasal)
    motion = np.abs(np.diff(filtered, prepend=filtered[0]))
    padding = int(1.5 * SOURCE_HZ)
    context = 6 * SOURCE_HZ
    bouts = []
    for start, stop in pairwise(starts):
        if (
            stop - start < 7 * SOURCE_HZ
            or start < context + padding
            or stop + context + padding > len(switch)
        ):
            continue
        inside = motion[start + padding : stop - padding]
        prior = motion[start - padding - context : start - padding]
        after = motion[stop + padding : stop + padding + context]
        ratio = np.median(inside) / max(min(np.median(prior), np.median(after)), 1e-8)
        if ratio <= 0.75:
            bouts.append((start / SOURCE_HZ, stop / SOURCE_HZ))
    return bouts


def axes_for_gravity(grid_calibration, posture):
    frame = shape_frame(grid_calibration)
    if posture == "recorded_supine":
        gravity = np.array([0.0, 0.0, 1.0])
        lean_axes = unit(np.median(frame[:, :2], axis=0))
    else:
        gravity = unit(np.median(frame[:, 1], axis=0))
        lean_axes = unit(np.median(frame[:, [0, 2]], axis=0))
    change = np.deg2rad(LEAN_DEGREES) * lean_axes
    directions = Rotation.from_rotvec(np.r_[change, -change]).apply(gravity)
    setup_angles = np.deg2rad(5) * lean_axes
    setup_lean = Rotation.from_rotvec(np.r_[setup_angles, -setup_angles]).apply(gravity)
    return gravity, directions, setup_lean


def window(time, start, stop):
    return (time >= start) & (time < stop)


def held_readout(
    frames,
    gravity,
    leaned_gravity,
    neutral,
    anchored,
    lean_contrast=None,
    subtraction=1.0,
    *,
    setup_lean=None,
    max_noise_gain=None,
):
    local_gravity = frames @ gravity
    center = np.median(local_gravity[neutral], axis=0)
    change = np.median(local_gravity[anchored], axis=0) - center
    weighted = change.copy()
    if lean_contrast is not None:
        nuisance = unit(np.median(frames[neutral] @ lean_contrast, axis=0))
        weighted -= subtraction * (change @ nuisance) * nuisance
    if setup_lean is not None and np.linalg.norm(change) >= MIN_TILT_SPAN:
        lean_changes = np.median(frames[neutral] @ (setup_lean - gravity).T, axis=0).T
        weighted = minimax_weights(change, lean_changes, max_noise_gain)
    width = np.linalg.norm(weighted)
    if width < 1e-10:
        return None
    axis = weighted / width
    scale = float(change @ axis)
    if scale < MIN_TILT_SPAN:
        return None
    readout = (local_gravity - center) @ axis / scale
    offsets = frames @ (leaned_gravity - gravity).T
    lean_effect = np.abs(np.einsum("tij,i->tj", offsets, axis)) / scale
    return readout, lean_effect, scale


def measures(time, reference, readout, lean_effect, bouts):
    rows = []
    for start, stop in bouts:
        on_hold = window(time, start + 1.5, start + 5.5)
        before = window(time, start - 3.5, start - 1.5)
        after = window(time, stop + 1.5, stop + 3.5)
        compare = window(time, start - 3.5, stop + 3.5)
        entry = np.median(reference[on_hold]) - np.median(reference[before])
        release = np.median(reference[after]) - np.median(reference[on_hold])
        rows.append(
            {
                "start_s": start,
                "end_s": stop,
                **waveform(reference[compare], readout[compare]),
                **{
                    name: value
                    for name, value in hold(
                        time[on_hold], reference[on_hold], readout[on_hold]
                    ).items()
                    if name in ("level_mae", "signed_drift", "reference_signed_drift")
                },
                "max_forward_lean_error": float(
                    np.max(lean_effect[on_hold][:, [0, 2]])
                ),
                "max_side_lean_error": float(np.max(lean_effect[on_hold][:, [1, 3]])),
                "max_lean_error": float(np.max(lean_effect[on_hold])),
                "entry_gain": float(
                    (np.median(readout[on_hold]) - np.median(readout[before])) / entry
                )
                if abs(entry) >= 0.1
                else None,
                "release_gain": float(
                    (np.median(readout[after]) - np.median(readout[on_hold])) / release
                )
                if abs(release) >= 0.1
                else None,
            }
        )
    return rows


def depth_setup_readouts(
    frames, gravity, leaned, setup_lean, neutral, anchored, height
):
    """Approximate low/middle anchors using virtual tilt from the first setup interval."""
    local = frames @ gravity
    change = np.median(local[anchored], axis=0) - np.median(local[neutral], axis=0)
    if np.linalg.norm(change) < MIN_TILT_SPAN:
        raise ValueError("Insufficient setup tilt for three separate anchors")
    projection = local @ change
    low_cut, middle_low, middle_high = np.quantile(
        projection[neutral], (0.30, 0.28, 0.72)
    )
    low_mask = neutral & (projection <= low_cut)
    middle_mask = neutral & (projection >= middle_low) & (projection <= middle_high)
    cues = (low_mask, middle_mask, anchored)
    levels = [local[mask] for mask in cues]
    reference_low, reference_middle, reference_high = [
        np.median(height[mask]) for mask in cues
    ]
    high_change = reference_high - reference_middle
    low_change = reference_middle - reference_low
    if (
        abs(high_change) < MIN_BELT_SPAN_MM
        or low_change * high_change <= 0
        or abs(low_change) < 0.125
    ):
        raise ValueError("Optical reference did not separate the three setup levels")
    relative = height - reference_middle
    reference = 0.5 + 0.5 * relative / np.where(
        relative * high_change >= 0, high_change, low_change
    )
    upright = ThreeLevelCalibration.fit(*levels)
    posture = {f"middle_{i}": frames[middle_mask] @ g for i, g in enumerate(setup_lean)}
    outer = {
        target: {f"{target}_{i}": frames[mask] @ setup_lean[i] for i in (0, 1)}
        for target, mask in ((0, low_mask), (1, anchored))
    }
    middle_model, _ = fit_posture_calibration(levels, posture)
    depth_model, summary = fit_posture_calibration(
        levels, posture, outer_postures=outer
    )
    posture_model = None
    try:
        posture_model = fit_depth_dependent_posture(levels, posture, outer)
    except ValueError:
        pass
    models = (upright, middle_model, depth_model, posture_model or upright)
    readings = {}
    for label, model in zip(DEPTH_COMPARISONS, models, strict=True):
        base = model.levels(local)
        perturbed = model.levels((frames @ leaned.T).transpose(0, 2, 1))
        readings[label] = (base, np.abs(perturbed - base[:, None]))
    return (
        reference,
        readings,
        summary["correction_selected"],
        posture_model is not None,
    )


def screen_trial(trial, data, *, depth_setup=False):
    markers = data["vicon_s"]
    biopac = data["mp36_s"]
    report = {"trial": trial, "wearer": HOLD_WEARERS[trial - 1], "sites": {}}
    if markers.shape != (60, biopac.shape[1]):
        return {**report, "reason": "unexpected marker count or sampling alignment"}
    bouts = quiet_holds(biopac[0], biopac[3])
    report["button_and_nasal_bouts"] = len(bouts)
    if len(bouts) < 2:
        return {**report, "reason": "fewer than two candidate hold intervals"}
    step = SOURCE_HZ // HZ
    # Each average is given the time of its newest contributing optical sample.
    frames = markers.shape[1] // step
    xyz = markers.T[: frames * step].reshape(frames, step, 20, 3).mean(axis=1)
    grid = ema(xyz[:, :16].reshape(-1, 4, 4, 3), 0.25)
    time = (np.arange(1, frames + 1) * step - 1) / SOURCE_HZ
    first, _ = bouts[0]
    neutral = window(time, first - 6, first - 1.5)
    anchored = window(time, first + 1.5, first + 5.5)
    # The two belt markers are spatially separate from the simulated sensor patches.
    height = ema(xyz[:, 18:, 2].mean(axis=1), 0.25)
    baseline = np.median(height[neutral])
    displacement = np.median(height[anchored]) - baseline
    if abs(displacement) < MIN_BELT_SPAN_MM:
        return {
            **report,
            "reason": "insufficient displacement of the optical belt markers during setup",
        }
    reference = (height - baseline) / displacement
    outer = grid[neutral][:, [0, 3]][:, :, [0, 3]]
    for posture in ("recorded_supine", "virtual_upright"):
        gravity, leaned_gravity, setup_lean = axes_for_gravity(outer, posture)
        contrast = setup_lean[0] - setup_lean[2]
        for row, row_name in enumerate(SITE_ROWS):
            for col, col_name in enumerate(SITE_COLUMNS):
                frame = shape_frame(grid[:, row : row + 2, col : col + 2])
                for calibration, reduction, noise_gain in (
                    ("direct", 0.0, None),
                    ("half_forward_lean_subtraction", 0.5, None),
                    ("subtract_forward_lean", 1.0, None),
                    ("minimax_1p5", 0.0, 1.5),
                    ("minimax_3", 0.0, 3.0),
                ):
                    estimate = held_readout(
                        frame,
                        gravity,
                        leaned_gravity,
                        neutral,
                        anchored,
                        contrast if reduction else None,
                        reduction,
                        setup_lean=setup_lean if noise_gain is not None else None,
                        max_noise_gain=noise_gain,
                    )
                    name = f"{posture}/{calibration}/{row_name}_{col_name}"
                    report["sites"][name] = (
                        {"reason": "insufficient virtual tilt during setup"}
                        if estimate is None
                        else {
                            "tilt_setup_span_g": float(estimate[2]),
                            "holds": measures(
                                time, reference, *estimate[:2], bouts[1:]
                            ),
                        }
                    )
                if depth_setup and posture == "virtual_upright":
                    try:
                        ground, waveforms, adjusted, posture_fit = depth_setup_readouts(
                            frame,
                            gravity,
                            leaned_gravity,
                            setup_lean,
                            neutral,
                            anchored,
                            height,
                        )
                    except ValueError as error:
                        for label in DEPTH_COMPARISONS:
                            report["sites"][
                                f"{posture}/{label}/{row_name}_{col_name}"
                            ] = {"reason": str(error)}
                    else:
                        for label, signals in waveforms.items():
                            variant = {
                                "holds": measures(time, ground, *signals, bouts[1:])
                            }
                            if label == "all_depth_posture_anchors":
                                variant["depth_correction_selected"] = adjusted
                            if label == "posture_dependent_anchors":
                                variant["posture_dependent_anchors_fit"] = posture_fit
                            report["sites"][
                                f"{posture}/{label}/{row_name}_{col_name}"
                            ] = variant
    return report


def aggregate(records):
    outcomes = (
        "signed_r",
        "level_rmse",
        "level_mae",
        "entry_gain",
        "release_gain",
        "max_forward_lean_error",
        "max_side_lean_error",
        "max_lean_error",
    )
    sites = sorted({key for record in records for key in record["sites"]})
    result = {}
    for site in sites:
        by_wearer = {}
        for record in records:
            holds = record["sites"].get(site, {}).get("holds", [])
            if holds:
                by_wearer.setdefault(record["wearer"], []).extend(holds)
        pooled = {"wearers": len(by_wearer), "holds": sum(map(len, by_wearer.values()))}
        for key in outcomes:
            rows = [
                [h[key] for h in values if h[key] is not None]
                for values in by_wearer.values()
            ]
            medians = [np.median(values) for values in rows if values]
            pooled[key] = float(np.median(medians)) if medians else None
        result[site] = pooled
    return result


def matched_variants(records, calibrations):
    results = {}
    for posture in ("recorded_supine", "virtual_upright"):
        for row in SITE_ROWS:
            for col in SITE_COLUMNS:
                place = f"{row}_{col}"
                names = [
                    f"{posture}/{calibration}/{place}" for calibration in calibrations
                ]
                common = [
                    {**record, "sites": {name: record["sites"][name] for name in names}}
                    for record in records
                    if all(record["sites"].get(name, {}).get("holds") for name in names)
                ]
                results.update(aggregate(common))
    return results


def report(archive, *, depth_setup=False):
    trials = []
    with ZipFile(archive) as source:
        for member in sorted(source.namelist()):
            if Path(member).suffix.lower() != ".mat":
                continue
            number = int(Path(member).stem.removeprefix("Hold_T"))
            with source.open(member) as file:
                signals = loadmat(file, variable_names=("vicon_s", "mp36_s"))
            trials.append(screen_trial(number, signals, depth_setup=depth_setup))
    results = {
        "trials": sorted(trials, key=lambda row: row["trial"]),
        "median_with_each_wearer_weighted_equally": aggregate(trials),
        "matched_calibration_comparisons": matched_variants(
            trials, ("direct", "half_forward_lean_subtraction", "subtract_forward_lean")
        ),
        "matched_minimax_comparisons": matched_variants(
            trials, ("direct", "minimax_1p5", "minimax_3")
        ),
    }
    if depth_setup:
        results["matched_depth_setup_comparisons"] = matched_variants(
            trials, DEPTH_COMPARISONS
        )
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--depth-setup", action="store_true")
    args = cli.parse_args()
    print(
        json.dumps(
            report(args.archive, depth_setup=args.depth_setup),
            indent=2,
            allow_nan=False,
        )
    )
