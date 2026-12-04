# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare H10 orientation and motion with Vernier force range across reserved depth conditions."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_cue_control import MIN_TICKS
from benchmark_depth_conditions import CONDITIONS, compare_conditions
from benchmark_paired_deviations import CYCLE_MS
from benchmark_polar_correlation import load_trials
from benchmark_polar_only import align_packets
from polar_repeat_setup import HZ, MAX_AGE
from reconstruct_pilot_feedback import (
    PACKET_SAMPLES,
    ROOT,
    parse_markers,
    read_recording,
)

NATIVE_FEATURES = (
    "native_magnitude_range_mg",
    "median_packet_dynamic_rms_mg",
    "pooled_dynamic_rms_mg",
    "packet_mean_magnitude_range_mg",
)
AXIS_DEGREES = np.arange(180)


def native_motion(rows):
    """Motion intensity in mg, with each row staying in its original complete packet."""
    centers = rows.mean(axis=1)
    centered = rows - centers[:, None]
    rms = np.sqrt(np.mean(np.sum(centered**2, axis=2), axis=1))
    return (
        float(np.ptp(np.quantile(np.linalg.norm(rows, axis=2), [0.1, 0.9]))),
        float(np.median(rms)),
        float(np.sqrt(np.mean(rms**2))),
        float(np.ptp(np.quantile(np.linalg.norm(centers, axis=1), [0.1, 0.9]))),
    )


def directions(xyz):
    norm = np.linalg.norm(xyz, axis=1)
    if len(norm) < 2 or not np.isfinite(norm).all() or np.any(norm <= 0):
        raise ValueError("Expected at least two finite nonzero packet vectors")
    return xyz / norm[:, None]


def angular_range_degrees(xyz):
    """90th percentile angle across distinct unordered pairs of packet directions."""
    direction = directions(xyz)
    i, j = np.triu_indices(len(direction), k=1)
    cosine = np.einsum("ij,ij->i", direction[i], direction[j])
    return float(np.quantile(np.rad2deg(np.arccos(np.clip(cosine, -1, 1))), 0.9))


def setup_axes(setup_xyz):
    """180 unoriented axes, one degree apart in the plane normal to mean setup gravity."""
    mean = directions(setup_xyz).mean(axis=0)
    if np.linalg.norm(mean) < 1e-8:
        raise ValueError("Setup has no resolved mean acceleration direction")
    gravity = mean / np.linalg.norm(mean)
    # Project the device axis least parallel to gravity, including vertical mounts.
    anchor = np.eye(3)[np.argmin(np.abs(gravity))]
    first = anchor - (anchor @ gravity) * gravity
    first /= np.linalg.norm(first)
    second = np.cross(gravity, first)
    radians = np.deg2rad(AXIS_DEGREES)[:, None]
    return np.cos(radians) * first + np.sin(radians) * second


def covered_slice(times, start, stop, max_gap):
    left, right = np.searchsorted(times, (start, stop))
    selected = times[left:right]
    if len(selected) < 2 or np.max(np.diff(np.r_[start, selected, stop])) > max_gap:
        return None
    return slice(left, right)


def trial_slots(
    packet, xyz, stamps, force, start, stop, scored_ms, axes=(), native=None
):
    end_axes = 2 + len(axes)
    # Two primary motion features also get an even/odd native-row sensitivity.
    width = end_axes if native is None else end_axes + len(NATIVE_FEATURES) + 4
    values = np.full((4, width), np.nan)
    counts = []
    for cycle in range(4):
        slot = scored_ms[scored_ms // CYCLE_MS == cycle]
        if len(slot) < MIN_TICKS or not np.all(np.diff(slot) == 100):
            counts.append(None)
            continue
        # Native clock bounds are half open. Scored 10 Hz ticks cover 100 ms each.
        left = start + max(scored_ms[0], cycle * CYCLE_MS) / 1000
        right = min(
            stop, start + min(scored_ms[-1] + 1000 / HZ, (cycle + 1) * CYCLE_MS) / 1000
        )
        p = covered_slice(packet, left, right, MAX_AGE)
        v = covered_slice(stamps, left, right, 0.30)
        if p is None or v is None or not np.isfinite(force[v]).all():
            counts.append(None)
            continue
        values[cycle, :2] = (
            angular_range_degrees(xyz[p]),
            np.ptp(np.quantile(force[v], [0.1, 0.9])),
        )
        if len(axes):
            # Signed inclination to the plane perpendicular to each fixed axis.
            inclination = np.rad2deg(
                np.arcsin(np.clip(directions(xyz[p]) @ axes.T, -1, 1))
            )
            values[cycle, 2:end_axes] = np.ptp(
                np.quantile(inclination, [0.1, 0.9], axis=0), axis=0
            )
        if native is not None:
            rows = native[p]
            values[cycle, end_axes:] = (
                *native_motion(rows),
                *native_motion(rows[:, 0::2])[:2],
                *native_motion(rows[:, 1::2])[:2],
            )
        counts.append([int(p.stop - p.start), int(v.stop - v.start)])
    return values, counts


def report(data, replay):
    trials = [t for t in load_trials(replay) if t.repeat in (5, 6)]
    files = sorted(data.glob("*/metadata.json"))
    if len(files) != 2 or len(trials) != 24:
        raise ValueError("Expected both original pilots and 24 reserved trials")
    groups, counts, sweep = {}, [], {}
    for pilot, file in enumerate(files, 1):
        streams = read_recording(file.parent)
        times, raw, rate = streams["Accelerometer"]
        packet, _ = align_packets(times, raw, rate)
        native = raw.reshape(-1, PACKET_SAMPLES, 3)
        xyz = native.mean(axis=1)
        stamps, force, _ = streams["Respiration"]
        _, start, end, _, _, tracking = parse_markers(*streams["markers"][:2])
        windows = {n: (a, b) for n, _, _, a, b in tracking}
        left = (start + end - 30) / 2
        setup = (packet - (PACKET_SAMPLES - 1) / rate >= left) & (packet < left + 30)
        axes = setup_axes(xyz[setup])
        sweep[pilot] = {
            "setup_packets": int(setup.sum()),
            "axis_at_0_degrees": axes[0].tolist(),
            "axis_at_90_degrees": axes[90].tolist(),
        }
        for t in trials:
            if t.pilot != pilot:
                continue
            display = "gray" if t.condition.endswith("_no_feedback") else "color"
            group = groups.setdefault((pilot, t.repeat, display), {})
            condition = t.condition.removesuffix("_no_feedback")
            if condition in group:
                raise ValueError("Duplicate depth condition")
            group[condition], n = trial_slots(
                packet,
                xyz,
                stamps,
                force[:, 0],
                *windows[t.number],
                t.elapsed_ms[t.score_span],
                axes,
                native,
            )
            counts.append({"pilot": pilot, "trial": t.number, "slot_counts": n})
    if len(groups) != 8 or any(set(g) != set(CONDITIONS) for g in groups.values()):
        raise ValueError("Expected eight complete depth triplets")
    rows = []
    for (pilot, repeat, display), group in sorted(groups.items()):
        common, depth = compare_conditions(group)
        row = {
            "pilot": pilot,
            "repeat": repeat,
            "display": display,
            "common_slots": np.flatnonzero(common).tolist(),
        }
        for name, column in zip(
            ("polar_angular_range_deg", "vernier_range_n"), depth[:, :2].T, strict=True
        ):
            row[name] = {
                **dict(zip(CONDITIONS, column.tolist(), strict=True)),
                "deep_minus_shallow": float(column[0] - column[2]),
            }
        end_axes = 2 + len(AXIS_DEGREES)
        row["directional_deep_minus_shallow_deg"] = (
            depth[0, 2:end_axes] - depth[2, 2:end_axes]
        ).tolist()
        motion_depth = depth[:, end_axes:]
        delta = motion_depth[0] - motion_depth[2]
        row["native_motion"] = {}
        for i, key in enumerate(NATIVE_FEATURES):
            entry = {
                **dict(zip(CONDITIONS, motion_depth[:, i].tolist(), strict=True)),
                "deep_minus_shallow": float(delta[i]),
            }
            if i < 2:
                # Alternate rows see the same breaths; dropping a slot tests sensitivity
                # to which of the four observed cycles contributed to a trial median.
                col = end_axes + i
                deep, shallow = (
                    group["deep"][common, col],
                    group["shallow"][common, col],
                )
                leave_one_out = [
                    float(
                        np.median(np.delete(deep, j)) - np.median(np.delete(shallow, j))
                    )
                    for j in range(len(deep))
                ]
                entry.update(
                    alternate_row_differences=[
                        float(delta[len(NATIVE_FEATURES) + i]),
                        float(delta[len(NATIVE_FEATURES) + 2 + i]),
                    ],
                    positive_slot_contrasts=int(np.sum(deep > shallow)),
                    leave_one_slot_out_differences=leave_one_out,
                )
            row["native_motion"][key] = entry
        rows.append(row)
    for pilot, summary in sweep.items():
        contrast = np.array(
            [
                r["directional_deep_minus_shallow_deg"]
                for r in rows
                if r["pilot"] == pilot
            ]
        )
        # Bin every direction, including directions that never agree. Evaluate only the
        # sign of the trial labels, independently of the size of the Vernier change.
        summary["axes_by_count_of_four_positive"] = np.bincount(
            (contrast > 0).sum(axis=0), minlength=5
        ).tolist()
        summary["axes_by_count_of_four_at_least_0.1_deg"] = np.bincount(
            (contrast >= 0.1).sum(axis=0), minlength=5
        ).tolist()
    return {
        "groups": rows,
        "direction_sweep": sweep,
        "slot_count_order": ["native_packets", "native_vernier_samples"],
        "trials": counts,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
