"""Verify the six capstan meshes, weight ratios and cord paths on the bench."""

import argparse
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from check_combiner_fixture import SOURCE as CARRIAGE_SOURCE
from check_combiner_fixture import dimensions
from check_wide_fixture import render, triangles, verify_mesh

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "tape_reducer.scad"
PRESETS = (2, 3, 4)


def report(executable, path, *, source=SOURCE, **parameters):
    render(executable, path, "report", source=source, **parameters)
    return dimensions(path)


def settings(ratio):
    common = 20 * ratio
    wide_waist = min(110, 25 * ratio + 39)
    return (
        (0, 0),
        (common, common),
        (-common, -common),
        (108, -36),
        (-108, 36),
        (-110, wide_waist),
        (110, -wide_waist),
    )


def probe(executable, directory, ratio, chest, waist, offset=0):
    tag = f"ratio{ratio}-{chest}-{waist}-{offset}"
    args = {"ratio": ratio, "chest_mm": chest, "waist_mm": waist}
    measured = report(executable, directory / f"{tag}.echo", **args)
    desired = -(chest + 3 * waist) / (4 * ratio)
    stage_a = -chest / (2 * ratio)
    stage_b = -3 * waist / (2 * ratio)
    if not (
        math.isclose(measured["stage_a_mm"], stage_a, abs_tol=0.001)
        and math.isclose(measured["stage_b_mm"], stage_b, abs_tol=0.001)
        and math.isclose(measured["carriage_mm"], desired, abs_tol=0.001)
        and math.isclose(
            measured["minimum_wrap_deg"],
            180 - math.degrees(max(abs(chest), abs(waist)) / 72),
            abs_tol=0.001,
        )
    ):
        raise ValueError(f"{tag}: unexpected stage travel or wrap")

    mesh = directory / f"{tag}.stl"
    render(
        executable, mesh, "clearance", source=SOURCE, probe_z_offset_mm=offset, **args
    )
    contact = any(any(vertex[0] < 999 for vertex in face) for face in triangles(mesh))
    if contact != bool(offset):
        raise ValueError(f"{tag}: unexpected intersection result for cord envelopes")
    return measured


def verify_mesh_file(executable, directory, ratio, tape):
    name = f"capstan-{tape}-{ratio}-to-1.stl"
    render(
        executable,
        directory / name,
        "drum",
        source=SOURCE,
        ratio=ratio,
        tape=f'"{tape}"',
    )
    rebuilt = triangles(directory / name)
    shipped = triangles(HERE / name)
    for facets in (rebuilt, shipped):
        verify_mesh(facets, height_mm=25)
        radius = max(math.hypot(*p[:2]) for face in facets for p in face)
        if not math.isclose(radius, 73.5, abs_tol=0.001):
            raise ValueError(f"Unexpected print diameter of {name}")
    if {tuple(sorted(face)) for face in rebuilt} != {
        tuple(sorted(face)) for face in shipped
    }:
        raise ValueError(f"{name} differs from its CAD rebuild")
    print(f"{name}: {len(rebuilt)} triangles", flush=True)


def verify_carriage_extreme(executable, directory, direction):
    """Check the longer individual leads created by the 2:1 tape reducers."""
    chest, waist = -110 * direction, 89 * direction
    a, b = -chest / 4, -3 * waist / 4
    mesh = directory / f"carriage-tape-extreme-{direction}.stl"
    render(
        executable,
        mesh,
        "clearance",
        source=CARRIAGE_SOURCE,
        input_a_mm=a,
        input_b_mm=b,
    )
    if any(any(vertex[0] < 999 for vertex in face) for face in triangles(mesh)):
        raise ValueError(f"Tape extreme ({chest}, {waist}) intersects the carriage")


def verify(executable):
    with TemporaryDirectory() as work, ThreadPoolExecutor(max_workers=3) as pool:
        directory = Path(work)
        carriage = report(
            executable, directory / "carriage.echo", source=CARRIAGE_SOURCE
        )
        meshes = [
            pool.submit(verify_mesh_file, executable, directory, ratio, tape)
            for ratio in PRESETS
            for tape in ("chest", "waist")
        ]
        for result in meshes:
            result.result()
        checks = {}
        for ratio in PRESETS:
            neutral = report(
                executable, directory / f"neutral-{ratio}.echo", ratio=ratio
            )
            if (
                neutral["output_plane_mm"] != carriage["plane_mm"]
                or neutral["output_spacing_mm"] != carriage["lead_spacing_mm"]
                or neutral["rim_gap_mm"] != 13
            ):
                raise ValueError(
                    "The reducer leads no longer align with the averaging pulley"
                )
            for position in settings(ratio):
                checks[ratio, position] = (
                    neutral,
                    pool.submit(probe, executable, directory, ratio, *position),
                )
        control = pool.submit(probe, executable, directory, 4, 0, 0, 2.5)
        carriage_checks = [
            pool.submit(verify_carriage_extreme, executable, directory, sign)
            for sign in (-1, 1)
        ]
        length_keys = (
            "chest_input_length_mm",
            "waist_input_length_mm",
            "chest_output_length_mm",
            "waist_output_length_mm",
        )
        for (ratio, position), (neutral, future) in checks.items():
            observed = future.result()
            if any(
                not math.isclose(observed[k], neutral[k], abs_tol=0.002)
                for k in length_keys
            ):
                raise ValueError(f"Preset {ratio}:1 changes cord length at {position}")
            print(
                f"{ratio}:1 {position}: carriage {observed['carriage_mm']:+g} mm, clear",
                flush=True,
            )
        control.result()
        for check in carriage_checks:
            check.result()
    print(
        "All reducer poses preserve cord length. The carriage clears its two longer lead poses."
    )
    print("The displaced probe contacts a flange.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openscad", default="openscad")
    verify(parser.parse_args().openscad)
