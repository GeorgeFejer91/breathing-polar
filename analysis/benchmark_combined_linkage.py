# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare a single skin strip with simultaneous travel across and along the torso."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_linkage_axis import (
    MIN_SETUP_ANGLE,
    MIN_VISIBLE_G,
    anchor,
    on_clock,
    optical_trials,
    raw_linkage,
    read_linkage,
    summarize,
    virtual_gravity,
)
from benchmark_optical_linkage import path_lengths, relative_angle
from benchmark_optical_packet_lead import hold_scores
from benchmark_optical_placement import (
    HOLD_WEARERS,
    SOURCE_HZ,
    quiet_holds,
    shape_frame,
    window,
)
from polar_signal_processing import ema
from score_wearer_control import cycle_score, waveform
from threadpoolctl import threadpool_limits

IRREGULAR_WEARERS = (3, 4, 6, 7, 8)
FREE_WEARERS = np.repeat(np.arange(1, 12), [3, 3, 8, 5, 5, 5, 4, 5, 5, 5, 3])
FREE_BAD_BELTS = {11, 12, 13, 14, 49, 50, 51}
ROTOR_AXIS = 30


def assemblies(grid):
    strips = path_lengths(grid)
    across = [f"cross_{i}" for i in range(1, 5)]
    along = [f"along_{i}" for i in range(1, 5)]
    ones = {key: strips[key] for key in across + along}
    pairs = {f"{a}+{b}": (strips[a] + strips[b]) / 2 for a, b in product(across, along)}
    return {
        **ones,
        **pairs,
        "four_across_mean": np.mean([strips[key] for key in across], axis=0),
        "four_along_mean": np.mean([strips[key] for key in along], axis=0),
        "eight_strip_mean": np.mean(list(ones.values()), axis=0),
        "front_perimeter_quarter": np.mean(
            [strips[keys[i]] for keys in (across, along) for i in (0, 3)], axis=0
        ),
    }


def scale_readout(signal, low, high, smallest):
    adjusted, gain = anchor(signal, low, high)
    if abs(gain) >= smallest:
        return ema(adjusted / gain, 0.25)
    return None


def packet_rotor(frame, gravity, travel, n_ticks, low, high, bundle, tail_samples):
    raw = raw_linkage(frame, gravity, travel, ROTOR_AXIS)
    received = on_clock(
        raw, n_ticks, quantized=True, bundle=bundle, tail_samples=tail_samples
    )
    angle, visible = read_linkage(received, ROTOR_AXIS)
    visibility = float(np.quantile(visible[low], 0.05))
    if visibility < MIN_VISIBLE_G:
        return None, visibility
    relative = relative_angle(angle, angle[np.flatnonzero(low)[0]])
    return scale_readout(relative, low, high, MIN_SETUP_ANGLE), visibility


def strip_layouts(grid, selection):
    frame = shape_frame(grid[:, 1:3, 1:3])
    return (
        (name, length, frame)
        for name, length in assemblies(grid).items()
        if selection is None or name in selection
    )


def collect(
    archive,
    kind,
    *,
    bundle,
    tail_samples,
    selection=None,
    layouts=strip_layouts,
    hold_scorer=hold_scores,
):
    rows = {}
    for trial, xyz, biopac in optical_trials(archive):
        t = 0.35 + np.arange(int((xyz.shape[1] / SOURCE_HZ - 1) * 10)) / 10
        native = np.arange(xyz.shape[1]) / SOURCE_HZ
        grid = xyz.T[:, :48].reshape(-1, 4, 4, 3)
        if kind == "holds":
            bouts = quiet_holds(biopac[0], biopac[3])
            if len(bouts) < 2:
                continue
            start = bouts[0][0]
            pre = window(native, start - 6, start - 1.5)
            low = window(t, start - 6, start - 1.5)
            high = window(t, start + 1.5, start + 5.5)
            reference = xyz[[56, 59]].mean(axis=0)
            wearer = HOLD_WEARERS[trial - 1]
        else:
            if (kind == "free" and trial in FREE_BAD_BELTS) or (
                kind == "post" and trial == 4
            ):
                continue
            pre, low, high = native < 30, t < 30, None
            reference = biopac[1]
            wearers = FREE_WEARERS if kind == "free" else IRREGULAR_WEARERS
            wearer = int(wearers[trial - 1])
        ref = scale_readout(np.interp(t, native, reference), low, high, 1e-8)
        if ref is None:
            continue
        gravity, _ = virtual_gravity(grid, pre, 0)
        rows[trial] = (wearer, [])
        for name, length, frame in layouts(grid, selection):
            travel = length - np.median(length[pre])
            excursion = float(np.max(np.abs(travel)))
            instant = scale_readout(np.interp(t, native, travel), low, high, 0.25)
            rotor, visible = packet_rotor(
                frame, gravity, travel, len(t), low, high, bundle, tail_samples
            )
            for label, estimate, visibility in (
                ("ideal", instant, None),
                ("rotor", rotor, visible),
            ):
                if estimate is None:
                    continue
                if kind == "holds":
                    scores = [hold_scorer(t, ref, estimate, a, b) for a, b in bouts[1:]]
                else:
                    use = t >= 30
                    scores = [
                        {
                            **waveform(ref[use], estimate[use]),
                            **cycle_score(t[use], ref[use], estimate[use], 0.20),
                        }
                    ]
                key = f"{label}/{name}"
                rows[trial][1].extend(
                    (key, wearer, excursion, visibility, s) for s in scores
                )
    return rows


def all_scored(trials, include):
    return (row for person, rows in trials.values() if include(person) for row in rows)


def matched_rotors(trials, include, selected, *, irregular, summarize_result=summarize):
    keys = {"rotor/along_2", f"rotor/{selected}"}
    paired = []
    for person, rows in trials.values():
        comparison = [row for row in rows if row[0] in keys]
        if include(person) and {row[0] for row in comparison} == keys:
            paired.extend(comparison)
    return summarize_result(paired, irregular=irregular)


def choose_geometry(rows, required_wearers):
    """Use recorded agreement for population design selection only, on training wearers."""
    candidates = summarize(rows, irregular=True)
    best = max(
        (
            key
            for key, stats in candidates.items()
            if key.startswith("ideal/")
            and stats["wearers"] == required_wearers
            and "signed_r" in stats
        ),
        key=lambda key: (candidates[key]["signed_r"], -candidates[key]["level_rmse"]),
    )
    return best.split("/")[1]


def leave_wearer_out(trials):
    folds, combined = {}, []
    for wearer in IRREGULAR_WEARERS:
        geometry = choose_geometry(
            all_scored(trials, lambda p: p != wearer), len(IRREGULAR_WEARERS) - 1
        )
        person_rows = [
            (key.split("/")[0], *values)
            for key, *values in all_scored(trials, lambda p: p == wearer)
            if key.endswith("/" + geometry)
        ]
        combined.extend(person_rows)
        folds[wearer] = geometry
    return {"selection_by_wearer": folds, "scores": summarize(combined, irregular=True)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("irregular", type=Path)
    cli.add_argument("holds", type=Path)
    cli.add_argument("--free", type=Path)
    cli.add_argument("--post", type=Path)
    cli.add_argument("--packet-ms", choices=(100, 360), type=int, default=360)
    cli.add_argument("--tail-ms", choices=(10, 120), type=int, default=120)
    args = cli.parse_args()
    with threadpool_limits(1):
        delivery = {"bundle": args.packet_ms // 10, "tail_samples": args.tail_ms // 10}
        irregular = collect(args.irregular, "irregular", **delivery)
        selected = choose_geometry(
            all_scored(irregular, lambda _: True), len(IRREGULAR_WEARERS)
        )
        selection = {"along_2", selected, "four_across_mean"}
        holds = collect(args.holds, "holds", selection=selection, **delivery)
        groups = {
            "irregular": irregular,
            "holds": holds,
        }
        if args.free:
            groups["free_new_wearers"] = collect(
                args.free, "free", selection=selection, **delivery
            )
        if args.post:
            groups["post"] = collect(args.post, "post", selection=selection, **delivery)
        report = {
            "selected": selected,
            "irregular_leave_one_wearer_out": leave_wearer_out(irregular),
            "rotors_matched_on_setup": {},
            "post_selected_by_wearer": {},
        }
        for group, trials in groups.items():
            include = (
                (lambda p: p not in IRREGULAR_WEARERS)
                if group == "free_new_wearers"
                else (lambda _: True)
            )
            report[group] = summarize(
                all_scored(trials, include), irregular=group != "holds"
            )
            report["rotors_matched_on_setup"][group] = matched_rotors(
                trials, include, selected, irregular=group != "holds"
            )
            if group == "post":
                report["post_selected_by_wearer"] = {
                    wearer: scores["signed_r"]
                    for method, wearer, _, _, scores in all_scored(trials, include)
                    if method == f"rotor/{selected}"
                }
        print(json.dumps(report, indent=2, allow_nan=False))
