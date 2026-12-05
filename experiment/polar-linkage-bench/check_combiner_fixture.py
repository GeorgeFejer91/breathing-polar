"""Verify the printable averaging pulley and sample the carriage's CAD travel."""

import argparse
import math
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from check_wide_fixture import SOURCE as DRUM_SOURCE
from check_wide_fixture import render, triangles, verify_mesh

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "combiner.scad"
POSES = ((-20, -20), (-12, 8), (0, 0), (40, -40), (-40, 40), (20, 20))


def dimensions(report):
    return {
        key: float(value)
        for key, value in re.findall(r"(\w+) = (-?[\d.]+)", report.read_text())
    }


def verify_interface(executable, directory):
    drum_report = directory / "drum-dimensions.echo"
    carrier_report = directory / "carriage-dimensions.echo"
    render(executable, drum_report, "wide_report", source=DRUM_SOURCE)
    render(executable, carrier_report, "report", source=SOURCE)
    drum = dimensions(drum_report)
    carrier = dimensions(carrier_report)
    if (
        drum["drive_tangent_x_mm"] != 15
        or drum["drive_plane_mm"] != carrier["plane_mm"]
    ):
        raise ValueError(
            "Mounting the rail under the wide drum no longer aligns the tethers"
        )
    print(
        f"Both drive tethers are {carrier['plane_mm']:g} mm from the board", flush=True
    )


def check_pose(executable, directory, a, b, offset=0):
    tag = f"{a}-{b}-{offset}"
    report = directory / f"{tag}.echo"
    parameters = {"input_a_mm": a, "input_b_mm": b}
    render(executable, report, "report", source=SOURCE, **parameters)
    values = dimensions(report)
    expected_travel = (a + b) / 2
    if (
        values["position_mm"] != expected_travel
        or not math.isclose(
            values["left_straight_mm"] + values["right_straight_mm"], 140
        )
        or values["lead_spacing_mm"] != 22
        or values["plane_mm"] != 25
        or not math.isclose(values["rail_reserve_mm"], 27.1 - abs(expected_travel))
    ):
        raise ValueError(f"Unexpected fitted dimensions or cord length at ({a}, {b})")
    probe = directory / f"{tag}.stl"
    render(
        executable,
        probe,
        "clearance",
        source=SOURCE,
        probe_z_offset_mm=offset,
        **parameters,
    )
    hits = sum(any(point[0] < 999 for point in face) for face in triangles(probe))
    if bool(hits) != bool(offset):
        raise ValueError(f"Unexpected cord clearance at ({a}, {b}) and offset {offset}")
    return expected_travel


def verify(executable):
    with TemporaryDirectory() as work:
        directory = Path(work)
        verify_interface(executable, directory)
        for name, height in (("carriage", 15), ("sheave", 6)):
            mesh_path = directory / f"combiner-{name}.stl"
            render(executable, mesh_path, name, source=SOURCE)
            rebuilt = triangles(mesh_path)
            shipped = triangles(HERE / mesh_path.name)
            verify_mesh(rebuilt, height_mm=height)
            verify_mesh(shipped, height_mm=height)
            if {tuple(sorted(face)) for face in rebuilt} != {
                tuple(sorted(face)) for face in shipped
            }:
                raise ValueError(f"The shipped {name} differs from the rebuild")
            print(f"{name} STL verified with {len(rebuilt)} triangles", flush=True)
        with ThreadPoolExecutor(max_workers=3) as pool:
            checks = {
                (a, b): pool.submit(check_pose, executable, directory, a, b)
                for a, b in POSES
            }
            control = pool.submit(check_pose, executable, directory, 0, 0, 1.5)
            for (a, b), result in checks.items():
                movement = result.result()
                print(
                    f"Clear cord path A={a:+d}, B={b:+d}, carriage={movement:+g} mm",
                    flush=True,
                )
            control.result()
    print("The shifted control cord intersects the fixture as expected.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--openscad", default="openscad", help="OpenSCAD CLI executable"
    )
    args = parser.parse_args()
    verify(args.openscad)
