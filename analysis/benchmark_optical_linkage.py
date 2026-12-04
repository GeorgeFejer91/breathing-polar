# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0"]
# ///
"""Screen a passive expansion-to-tilt mount using measured optical chest motion."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from benchmark_optical_placement import (
    HOLD_WEARERS,
    HZ,
    MIN_BELT_SPAN_MM,
    MIN_TILT_SPAN,
    SOURCE_HZ,
    aggregate,
    axes_for_gravity,
    held_readout,
    measures,
    quiet_holds,
    shape_frame,
    window,
)
from polar_signal_processing import ema
from scipy.io import loadmat
from scipy.signal import lfilter
from score_wearer_control import cycle_score, waveform

RADII_MM = (15, 30)
SETUP_SENSITIVITY_DEGREES = 5
TILT_SITES = {"direct_center": (1, 1), "direct_upper_right": (0, 2)}
STRESS_SITES = ("along_1", "along_2")
STRESS_RADIUS_MM = 15
RELAX_S = 2.0
STRESS_CASES = {
    # Reversal travel in mm, lost sustained fraction, inverse's assumed lost fraction.
    "ideal": (0.0, 0.0, 0.0),
    "play_0.25": (0.25, 0.0, 0.0),
    "play_0.5": (0.5, 0.0, 0.0),
    "play_1": (1.0, 0.0, 0.0),
    "relax_0.2": (0.0, 0.2, 0.0),
    "relax_0.2_inverse": (0.0, 0.2, 0.2),
    "relax_0.2_partial_inverse": (0.0, 0.2, 0.1),
    "ideal_incorrect_inverse": (0.0, 0.0, 0.2),
    "play_0.5_relax_0.2": (0.5, 0.2, 0.0),
    "play_0.5_relax_0.2_inverse": (0.5, 0.2, 0.2),
}


def path_lengths(grid):
    """Length along a strip, or a pair of longitudinal strips with equal travel."""
    cross = np.linalg.norm(np.diff(grid, axis=2), axis=-1).sum(axis=2)
    along = np.linalg.norm(np.diff(grid, axis=1), axis=-1).sum(axis=1)
    paths = {
        f"{axis}_{i + 1}": paths[:, i]
        for axis, paths in (("cross", cross), ("along", along))
        for i in range(4)
    }
    for i in range(3):
        paths[f"along_{i + 1}_{i + 2}_mean"] = (along[:, i] + along[:, i + 1]) / 2
    return paths


def linkage_angles(frames, gravity, extension_mm, radius_mm, axis):
    """Rotate the pod, then estimate its angle using only its gravity components."""
    local = frames @ np.atleast_2d(gravity).T
    headward, other = local[:, 1], local[:, axis]
    angle = extension_mm[:, None] / radius_mm
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.arctan2(
        sine * headward + cosine * other, cosine * headward - sine * other
    )


def relative_angle(angle, center):
    return (angle - center + np.pi) % (2 * np.pi) - np.pi


def transmitted_travel(extension, play_mm, relaxation):
    """Model the strip and drum before acceleration is observed."""
    if play_mm:
        travel = np.empty_like(extension, dtype=float)
        half = play_mm / 2
        travel[0] = extension[0]
        for i in range(1, len(travel)):
            position = extension[i]
            travel[i] = min(max(travel[i - 1], position - half), position + half)
    else:
        travel = extension
    return travel - relaxation * ema(travel, RELAX_S) if relaxation else travel


def undo_relaxation(angle, relaxation):
    """Invert only the assumed relaxation using present and earlier sensor angles."""
    if not relaxation:
        return angle
    memory = np.exp(-1 / (HZ * RELAX_S))
    instantaneous = 1 - relaxation * (1 - memory)
    initial = angle[0]
    restored = lfilter([1, -memory], [instantaneous, -memory], angle - initial, axis=0)
    return restored + initial / (1 - relaxation)


def linkage_readout(mount, gravity, leaned, travel, radius, axis, neutral, inverse):
    observed = linkage_angles(mount, gravity, travel, radius, axis)[:, 0]
    center = np.median(observed[neutral])
    signal = undo_relaxation(relative_angle(observed, center), inverse)
    perturbed = linkage_angles(mount, leaned, travel, radius, axis)
    if inverse:
        adjusted = undo_relaxation(relative_angle(perturbed, center), inverse)
        error = np.abs(adjusted - signal[:, None])
    else:
        error = np.abs(relative_angle(perturbed, observed[:, None]))
    return signal, error


def stress_candidates(grid, neutral, gravity, leaned):
    mount = shape_frame(grid[:, 1:3, 1:3])
    lengths = path_lengths(grid)
    for location in STRESS_SITES:
        length = lengths[location]
        extension = length - np.median(length[neutral])
        for name, (play, relaxation, inverse) in STRESS_CASES.items():
            travel = transmitted_travel(extension, play, relaxation)
            signal, error = linkage_readout(
                mount, gravity, leaned, travel, STRESS_RADIUS_MM, 0, neutral, inverse
            )
            yield f"{location}/{name}", signal, error, MIN_TILT_SPAN


def candidates(grid, neutral, anchored=None, *, stress=False):
    """Generate virtual raw readouts without importing belt or cue values."""
    outer = grid[neutral][:, [0, 3]][:, :, [0, 3]]
    gravity, leaned, _ = axes_for_gravity(outer, "virtual_upright")
    if stress:
        yield from stress_candidates(grid, neutral, gravity, leaned)
        return
    for label, (row, col) in TILT_SITES.items():
        frame = shape_frame(grid[:, row : row + 2, col : col + 2])
        if anchored is None:
            signal = frame @ gravity
            centered = signal[neutral] - np.mean(signal[neutral], axis=0)
            _, _, axes = np.linalg.svd(centered, full_matrices=False)
            # Use positive pitch as the fixed sign for the unscripted comparison.
            direction = axes[0] * np.sign(axes[0, 2])
            yield label, signal @ direction, None, MIN_TILT_SPAN
        else:
            estimate = held_readout(frame, gravity, leaned, neutral, anchored)
            if estimate is not None:
                result, lean_effect, setup_span = estimate
                yield (
                    label,
                    result * setup_span,
                    lean_effect * setup_span,
                    MIN_TILT_SPAN,
                )

    mount = shape_frame(grid[:, 1:3, 1:3])
    for location, length in path_lengths(grid).items():
        extension = length - np.median(length[neutral])
        yield f"{location}/path_only", extension, np.zeros((len(grid), 4)), 0.25
        for radius in RADII_MM:
            for name, axis in (("pitch", 2), ("in_plane", 0)):
                signal, error = linkage_readout(
                    mount, gravity, leaned, extension, radius, axis, neutral, 0.0
                )
                yield f"{location}/{name}_{radius}mm", signal, error, MIN_TILT_SPAN


def hold_trial(number, grid, time, belt_height, biopac, *, stress=False):
    record = {"trial": number, "wearer": HOLD_WEARERS[number - 1], "sites": {}}
    bouts = quiet_holds(biopac[0], biopac[3])
    if len(bouts) < 2:
        return {**record, "reason": "fewer than two candidate hold intervals"}
    first, _ = bouts[0]
    neutral = window(time, first - 6, first - 1.5)
    anchored = window(time, first + 1.5, first + 5.5)
    center = np.median(belt_height[neutral])
    span = np.median(belt_height[anchored]) - center
    if abs(span) < MIN_BELT_SPAN_MM:
        return {**record, "reason": "insufficient optical belt travel in setup"}
    reference = (belt_height - center) / span
    for label, signal, lean, minimum in candidates(
        grid, neutral, anchored, stress=stress
    ):
        baseline = np.median(signal[neutral])
        excursion = np.median(signal[anchored]) - baseline
        if abs(excursion) < minimum:
            continue
        record["sites"][label] = {
            "setup_span": float(excursion),
            "max_angle_degrees": float(np.rad2deg(np.max(np.abs(signal))))
            if stress or label.endswith("mm")
            else None,
            "holds": measures(
                time,
                reference,
                (signal - baseline) / excursion,
                lean / abs(excursion),
                bouts[1:],
            ),
        }
    return record


def irregular_trial(number, grid, time, belt, *, stress=False):
    """Compare against the independent BIOPAC strain belt after a fixed setup."""
    setup = time < 30
    low, high = np.quantile(belt[setup], [0.1, 0.9])
    record = {"trial": number, "sites": {}}
    if not np.isfinite(high - low) or high - low <= 1e-8:
        return {**record, "reason": "no usable strain-belt setup span"}
    reference = (belt[~setup] - low) / (high - low)
    for label, signal, _, minimum in candidates(grid, setup, stress=stress):
        low, high = np.quantile(signal[setup], [0.1, 0.9])
        if high - low < minimum:
            continue
        readout = (signal[~setup] - low) / (high - low)
        record["sites"][label] = {
            **waveform(reference, readout),
            **cycle_score(time[~setup], reference, readout, 0.20),
        }
    return record


def records(archive, *, irregular=False, stress=False):
    prefix = "Irregular_T" if irregular else "Hold_T"
    step = SOURCE_HZ // HZ
    with ZipFile(archive) as source:
        for member in sorted(source.namelist()):
            if Path(member).suffix.lower() != ".mat":
                continue
            number = int(Path(member).stem.removeprefix(prefix))
            with source.open(member) as file:
                data = loadmat(file, variable_names=("vicon_s", "mp36_s"))
            markers, biopac = data["vicon_s"], data["mp36_s"]
            if markers.shape != (60, biopac.shape[1]):
                yield {
                    "trial": number,
                    "sites": {},
                    "reason": "unexpected marker count or alignment",
                }
                continue
            count = markers.shape[1] // step
            # Time-stamp each block at its last 100 Hz sample, with no lookahead.
            time = (np.arange(1, count + 1) * step - 1) / SOURCE_HZ
            xyz = markers.T[: count * step].reshape(count, step, 20, 3).mean(axis=1)
            grid = ema(xyz[:, :16].reshape(-1, 4, 4, 3), 0.25)
            if irregular:
                belt = ema(
                    biopac[1, : count * step].reshape(count, step).mean(axis=1), 0.25
                )
                yield irregular_trial(number, grid, time, belt, stress=stress)
            else:
                belt_height = ema(xyz[:, 18:, 2].mean(axis=1), 0.25)
                yield hold_trial(number, grid, time, belt_height, biopac, stress=stress)


def compare_to_center(rows, *, min_linkage_setup_degrees=0):
    """Give every geometry its direct-tilt comparison on the same recorded holds."""
    result = {}
    for label in sorted({label for row in rows for label in row["sites"]}):
        keys = ("direct_center", label)
        minimum = np.deg2rad(min_linkage_setup_degrees) if label.endswith("mm") else 0
        common = [
            {**row, "sites": {key: row["sites"][key] for key in keys}}
            for row in rows
            if all(key in row["sites"] for key in keys)
            and abs(row["sites"][label]["setup_span"]) >= minimum
        ]
        result[label] = aggregate(common)
    return result


def summarize_stress(holds):
    results = {}
    for location in STRESS_SITES:
        names = [f"{location}/{case}" for case in STRESS_CASES]
        minimum_span = np.deg2rad(SETUP_SENSITIVITY_DEGREES)
        accepted = [
            row
            for row in holds
            if abs(row["sites"].get(names[0], {}).get("setup_span", 0)) >= minimum_span
        ]
        matched = [
            {**row, "sites": {name: row["sites"][name] for name in names}}
            for row in accepted
            if all(name in row["sites"] for name in names)
        ]
        scores = aggregate(matched)
        for name, score in scores.items():
            by_wearer = {}
            for row in matched:
                values = by_wearer.setdefault(row["wearer"], [])
                for event in row["sites"][name]["holds"]:
                    values.append(
                        abs(event["signed_drift"] - event["reference_signed_drift"])
                    )
            score["hold_drift_error"] = float(
                np.median([np.median(values) for values in by_wearer.values()])
            )
            results[name] = score
    return results


def small_reversals():
    """Measure retained gain for an isolated reversal after a larger engagement."""
    results = {}
    for name, (play, relaxation, inverse) in STRESS_CASES.items():
        by_size = {}
        fixed = np.repeat([0.0, 4.0], [80, 120])
        unchanged = undo_relaxation(
            transmitted_travel(fixed, play, relaxation), inverse
        )
        for size in (0.10, 0.25, 0.5, 1.0, 2.0):
            # The mechanics are symmetric, so the opposite movement has equal gain.
            command = fixed.copy()
            command[-40:] -= size
            measured = undo_relaxation(
                transmitted_travel(command, play, relaxation), inverse
            )
            by_size[str(size)] = float(np.median(unchanged[-5:] - measured[-5:]) / size)
        results[name] = by_size
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("holds", type=Path)
    cli.add_argument("--irregular", type=Path)
    cli.add_argument("--mechanical-stress", action="store_true")
    args = cli.parse_args()
    holds = list(records(args.holds, stress=args.mechanical_stress))
    report = {"holds": holds}
    if args.mechanical_stress:
        report["matched_stress_cases"] = summarize_stress(holds)
        report["small_reversal_gain"] = small_reversals()
    else:
        report["matched_to_center"] = compare_to_center(holds)
        report["matched_with_five_degree_linkage_setup"] = compare_to_center(
            holds, min_linkage_setup_degrees=SETUP_SENSITIVITY_DEGREES
        )
    if args.irregular:
        report["irregular"] = list(
            records(args.irregular, irregular=True, stress=args.mechanical_stress)
        )
    print(json.dumps(report, indent=2, allow_nan=False))
