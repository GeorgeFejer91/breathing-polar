"""Check the weighted yoke, cable guide alignment, and independent drum travel."""

import argparse
import math
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from check_wide_fixture import HERE, POSES_MM, render, triangles, verify_mesh


def verify_print(openscad, directory, part, height):
    target = directory / f"{part.replace('_', '-')}.stl"
    render(openscad, target, part)
    mesh = triangles(target)
    verify_mesh(mesh, height_mm=height)
    shipped = triangles(HERE / target.name)
    if {tuple(sorted(face)) for face in mesh} != {
        tuple(sorted(face)) for face in shipped
    }:
        raise ValueError(f"The shipped {target.name} and rebuilt mesh differ")
    print(f"{target.name}: {len(mesh)} triangles, closed and connected", flush=True)


def occupied(openscad, directory, part, *, travel, swing=0, ballast=-95, shift=0):
    target = directory / f"{part}-{travel}-{swing}-{ballast}-{shift}.stl"
    render(
        openscad,
        target,
        part,
        travel_mm=travel,
        support_deg=swing,
        ballast_y_mm=ballast,
        probe_z_offset_mm=shift,
    )
    return any(vertex[0] < 999 for face in triangles(target) for vertex in face)


def verify_kinematics(openscad, directory):
    for swing, travel in ((-12, 0), (12, 0), (12, 20), (-12, -20)):
        target = directory / f"angle-{swing}-{travel}.echo"
        render(openscad, target, "weighted_report", support_deg=swing, travel_mm=travel)
        values = {
            key: float(value)
            for key, value in re.findall(r"(\w+) = (-?[\d.]+)", target.read_text())
        }
        expected = {
            "rotor_world_deg": swing - math.degrees(travel / 15),
            "rear_guide_z_mm": 68,
            "front_guide_z_mm": 76,
            "pivot_inner_spacer_mm": 4,
            "axle_fastener_gap_mm": 4,
        }
        for key, value in expected.items():
            if not math.isclose(values[key], value, rel_tol=0, abs_tol=0.0001):
                raise ValueError(f"Unexpected {key} at {swing} degrees and {travel} mm")
    print("Coaxial rotor travel and moving guide planes verified", flush=True)


def verify_clearance(openscad, directory):
    with ThreadPoolExecutor(max_workers=3) as pool:
        cords = {
            travel: pool.submit(
                occupied, openscad, directory, "weighted_cord_clearance", travel=travel
            )
            for travel in POSES_MM
        }
        poses = (
            (-20, -12, -132),
            (0, 0, -95),
            (20, 12, -34),
            (-20, 12, -34),
            (20, -12, -132),
        )
        bodies = {
            (travel, swing, ballast): pool.submit(
                occupied,
                openscad,
                directory,
                "weighted_parts_clearance",
                travel=travel,
                swing=swing,
                ballast=ballast,
            )
            for travel, swing, ballast in poses
        }
        rubbing_control = pool.submit(
            occupied,
            openscad,
            directory,
            "weighted_cord_clearance",
            travel=0,
            shift=1.5,
        )
        for travel, result in cords.items():
            if result.result():
                raise ValueError(f"A cord intersects the fixture at {travel:+d} mm")
        for pose, result in bodies.items():
            if result.result():
                raise ValueError(
                    f"Rotating parts intersect at (travel, swing, ballast) {pose}"
                )
        if not rubbing_control.result():
            raise ValueError("The offset cord should rub against the fixture")
    print("Clear cord and part envelopes in ten sampled poses. Shifted cord detected.")


def verify(openscad):
    with TemporaryDirectory() as work:
        directory = Path(work)
        verify_print(openscad, directory, "weighted_yoke", height=14)
        verify_print(openscad, directory, "weighted_bridge", height=36)
        verify_kinematics(openscad, directory)
        verify_clearance(openscad, directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--openscad", default="openscad", help="OpenSCAD CLI executable"
    )
    verify(parser.parse_args().openscad)
