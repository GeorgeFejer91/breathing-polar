# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare mounts driven by local outward chest displacement with lengthwise strips."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_combined_linkage import (
    IRREGULAR_WEARERS,
    all_scored,
    collect,
    strip_layouts,
)
from benchmark_linkage_axis import summarize
from benchmark_optical_placement import shape_frame, unit
from threadpoolctl import threadpool_limits

FOOTPRINTS = {
    "full grid": (0, 3, 0, 3),
    "upper left": (0, 2, 0, 2),
    "upper right": (0, 2, 1, 3),
    "lower left": (1, 3, 0, 2),
    "lower right": (1, 3, 1, 3),
}
SUPPORTS = (
    "all four",
    "omit upper left",
    "omit upper right",
    "omit lower left",
    "omit lower right",
)
CONTROLS = ("along_2", "cross_3+along_2")
RECIPES = tuple(product(FOOTPRINTS, SUPPORTS, (1, 2), ("outward", "inward")))


def bridge_distance(feet, contact, support):
    """Use the signed distance from the probe to a moving plane defined by its feet."""
    frame = shape_frame(feet)
    if support == "all four":
        origin = feet.mean(axis=(1, 2))
    else:
        corners = feet.reshape(-1, 4, 3)
        i = SUPPORTS.index(support) - 1
        triangle = corners[:, np.arange(4) != i]
        a = triangle[:, 1] - triangle[:, 0]
        b = triangle[:, 2] - triangle[:, 0]
        normal = unit(np.cross(a, b))
        normal *= np.where(np.sum(normal * frame[:, 2], axis=1) < 0, -1, 1)[:, None]
        head = frame[:, 1]
        head = unit(head - np.sum(head * normal, axis=1)[:, None] * normal)
        frame = np.stack((np.cross(head, normal), head, normal), axis=1)
        origin = triangle.mean(axis=1)
    distance = np.sum((contact - origin) * frame[:, 2], axis=1)
    return distance, frame


def label(footprint, support, lever, direction):
    return f"{footprint}, {support}, {lever}x {direction}"


def layouts(grid, selection):
    wanted = set(CONTROLS) if selection is None else set(CONTROLS) & selection
    yield from strip_layouts(grid, wanted)
    geometries = {}
    for footprint, feet, lever, direction in RECIPES:
        name = label(footprint, feet, lever, direction)
        if selection is not None and name not in selection:
            continue
        key = footprint, feet
        if key not in geometries:
            top, bottom, left, right = FOOTPRINTS[footprint]
            supports = grid[:, [top, bottom]][:, :, [left, right]]
            contact = grid[:, top + 1 : bottom, left + 1 : right].mean(axis=(1, 2))
            geometries[key] = bridge_distance(supports, contact, feet)
        distance, frame = geometries[key]
        yield name, distance * (lever if direction == "outward" else -lever), frame


def select(rows):
    candidates = summarize(rows, irregular=True)
    winner = max(
        (
            key
            for key, stats in candidates.items()
            if key.startswith("rotor/")
            and key.removeprefix("rotor/") not in CONTROLS
            and "signed_r" in stats
        ),
        key=lambda key: (
            candidates[key]["wearers"],
            candidates[key]["signed_r"],
            -candidates[key]["level_rmse"],
        ),
    )
    return winner.removeprefix("rotor/")


def select_joint(irregular, holds, include):
    shapes = summarize(all_scored(irregular, include), irregular=True)
    plateaus = summarize(all_scored(holds, include), irregular=False)
    n_shapes = len({wearer for wearer, _ in irregular.values() if include(wearer)})
    n_plateaus = len({wearer for wearer, _ in holds.values() if include(wearer)})

    def priority(key):
        shape, hold = shapes[key], plateaus[key]
        coverage = min(shape["wearers"] / n_shapes, hold["wearers"] / n_plateaus)
        hold_quality = (hold["r"] + 1 - min(hold["plateau_mae"], 2)) / 2
        return coverage, (shape["signed_r"] + hold_quality) / 2

    best = max(
        (
            key
            for key, shape in shapes.items()
            if key.startswith("rotor/")
            and key.removeprefix("rotor/") not in CONTROLS
            and "signed_r" in shape
            and key in plateaus
            and "r" in plateaus[key]
        ),
        key=priority,
    )
    return best.removeprefix("rotor/")


def leave_wearer_out(trials, holds=None):
    selections = {}
    sources = {"irregular": trials}
    if holds is not None:
        sources["holds"] = holds
    available = {kind: [] for kind in sources}
    matched = {kind: [] for kind in sources}
    for wearer in IRREGULAR_WEARERS:

        def include(p):
            return p != wearer

        winner = (
            select(all_scored(trials, include))
            if holds is None
            else select_joint(trials, holds, include)
        )
        selections[wearer] = winner
        choices = {"rotor/" + v for v in (*CONTROLS, winner)}
        for kind, entries in sources.items():
            for person, rows in entries.values():
                if person != wearer:
                    continue
                eligible = [row for row in rows if row[0] in choices]
                picked = [
                    (
                        "rotor/selected bridge"
                        if row[0] == "rotor/" + winner
                        else row[0],
                        *row[1:],
                    )
                    for row in eligible
                ]
                available[kind].extend(picked)
                if {row[0] for row in eligible} == choices:
                    matched[kind].extend(picked)
    return {
        "selection_by_wearer": selections,
        **{
            kind: {
                "available": summarize(available[kind], irregular=kind == "irregular"),
                "matched": summarize(matched[kind], irregular=kind == "irregular"),
            }
            for kind in sources
        },
    }


def summarize_selection(trials, selected, *, kind):
    keys = {"rotor/" + v for v in (*CONTROLS, selected)}
    comparison = keys | {k.replace("rotor/", "ideal/", 1) for k in keys}
    matched, available = [], []
    for wearer, rows in trials.values():
        if kind == "free" and wearer in IRREGULAR_WEARERS:
            continue
        available.extend(row for row in rows if row[0] in comparison)
        matched_rows = [row for row in rows if row[0] in keys]
        if {row[0] for row in matched_rows} == keys:
            matched.extend(matched_rows)
    return {
        "available": summarize(available, irregular=kind != "holds"),
        "matched_rotors": summarize(matched, irregular=kind != "holds"),
    }


def report(irregular, holds, free, post, *, packet_ms):
    settings = {
        "bundle": packet_ms // 10,
        "tail_samples": min(packet_ms, 120) // 10,
        "layouts": layouts,
    }
    screen = collect(irregular, "irregular", **settings)
    winner = select(all_scored(screen, lambda _: True))
    hold_screen = collect(holds, "holds", **settings)
    joint = select_joint(screen, hold_screen, lambda _: True)
    frozen = {winner, joint, *CONTROLS}
    groups = {"holds": hold_screen}
    for kind, archive in (("free", free), ("post", post)):
        if archive is not None:
            groups[kind] = collect(archive, kind, selection=frozen, **settings)
    return {
        "packet_ms": packet_ms,
        "screened_geometries": len(RECIPES),
        "selected": winner,
        "joint_selected": joint,
        "leave_wearer_out_irregular": leave_wearer_out(screen),
        "leave_wearer_out_joint": leave_wearer_out(screen, hold_screen),
        "geometry_screen": summarize(
            all_scored(screen, lambda _: True), irregular=True
        ),
        "hold_geometry_screen": summarize(
            all_scored(hold_screen, lambda _: True), irregular=False
        ),
        **{
            kind: summarize_selection(rows, winner, kind=kind)
            for kind, rows in groups.items()
        },
        "joint": {
            kind: summarize_selection(rows, joint, kind=kind)
            for kind, rows in groups.items()
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("irregular", type=Path)
    cli.add_argument("holds", type=Path)
    cli.add_argument("--free", type=Path)
    cli.add_argument("--post", type=Path)
    cli.add_argument("--packet-ms", choices=(100, 360), type=int, default=360)
    args = cli.parse_args()
    with threadpool_limits(1):
        print(
            json.dumps(
                report(
                    args.irregular,
                    args.holds,
                    args.free,
                    args.post,
                    packet_ms=args.packet_ms,
                ),
                indent=2,
                allow_nan=False,
            )
        )
