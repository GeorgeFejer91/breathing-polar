"""Verify the printable wide drum and sample its OpenSCAD cord-clearance sweep."""

import argparse
import math
import re
import struct
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "fixture.scad"
POSES_MM = (-20, -10, 0, 10, 20)


def render(openscad, target, part, *, source=SOURCE, **parameters):
    arguments = ["-o", str(target), "-D", f'part="{part}"']
    if target.suffix == ".stl":
        arguments.extend(["--export-format", "binstl"])
    for key, value in parameters.items():
        arguments.extend(["-D", f"{key}={value}"])
    completed = subprocess.run(
        [openscad, *arguments, str(source)], capture_output=True, text=True, timeout=180
    )
    log = completed.stdout + completed.stderr
    if (
        completed.returncode
        or not target.exists()
        or re.search(r"\b(?:ERROR|WARNING):", log)
    ):
        raise RuntimeError(f"OpenSCAD failed for {target.name}\n{log}")


def triangles(path):
    raw = path.read_bytes()
    count = struct.unpack_from("<I", raw, 80)[0]
    if count == 0 or len(raw) != 84 + 50 * count:
        raise ValueError(f"Invalid binary STL {path.name}")
    return [
        tuple(tuple(round(v, 5) for v in facet[i : i + 3]) for i in (3, 6, 9))
        for facet in struct.iter_unpack("<12fH", raw[84:])
    ]


def verify_mesh(mesh, height_mm):
    edges = Counter()
    neighbors = defaultdict(set)
    for face in mesh:
        if len(set(face)) != 3:
            raise ValueError("The part has a degenerate triangle")
        for a, b in pairwise((*face, face[0])):
            edges[a, b] += 1
            neighbors[a].add(b)
    if any(n != 1 or edges[b, a] != 1 for (a, b), n in edges.items()):
        raise ValueError("The part is not a closed, consistently oriented mesh")
    reached = set()
    pending = [next(iter(neighbors))]
    while pending:
        vertex = pending.pop()
        if vertex not in reached:
            reached.add(vertex)
            pending.extend(neighbors[vertex] - reached)
    if len(reached) != len(neighbors):
        raise ValueError("The part contains disconnected geometry")
    if (min(v[2] for v in reached), max(v[2] for v in reached)) != (0, height_mm):
        raise ValueError("The part changed height or is not lying on the print plane")


def clearance(openscad, directory, travel, probe_offset=0):
    target = directory / f"clear-{travel}-{probe_offset}.stl"
    render(
        openscad,
        target,
        "wide_clearance",
        travel_mm=travel,
        probe_z_offset_mm=probe_offset,
    )
    return sum(any(v[0] < 999 for v in face) for face in triangles(target))


def verify(openscad):
    with TemporaryDirectory() as work:
        directory = Path(work)
        mesh_path = directory / "wide-drum.stl"
        render(openscad, mesh_path, "wide_drum")
        rebuilt = triangles(mesh_path)
        verify_mesh(rebuilt, height_mm=18)
        shipped = triangles(HERE / "wide-drum.stl")
        if {tuple(sorted(face)) for face in rebuilt} != {
            tuple(sorted(face)) for face in shipped
        }:
            raise ValueError("The shipped STL and rebuilt mesh differ")
        for signed_travel in (-20, 20):
            report = directory / f"wrap-{signed_travel}.echo"
            render(openscad, report, "wide_report", travel_mm=signed_travel)
            rear, front = (
                float(value)
                for value in re.findall(
                    r"(?:rear|front)_wrap_degrees = ([\d.]+)", report.read_text()
                )
            )
            offset = math.degrees(signed_travel / 15)
            if not (
                math.isclose(rear, 135 - offset, abs_tol=0.001)
                and math.isclose(front, 135 + offset, abs_tol=0.001)
            ):
                raise ValueError(f"Unexpected cord wrap for {signed_travel} mm")
        with ThreadPoolExecutor(max_workers=3) as pool:
            probes = {
                travel: pool.submit(clearance, openscad, directory, travel)
                for travel in POSES_MM
            }
            collision_control = pool.submit(clearance, openscad, directory, 0, 1.5)
            for travel, result in probes.items():
                if result.result():
                    raise ValueError(f"Cord envelope intersects fixture at {travel} mm")
                print(f"Clear cord path at {travel:+d} mm", flush=True)
            if not collision_control.result():
                raise ValueError("The shifted control cord should intersect a flange")
        print(f"STL verified with {len(rebuilt)} triangles. Minimum wrap 58.6 degrees.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--openscad", default="openscad", help="OpenSCAD CLI executable"
    )
    args = parser.parse_args()
    verify(args.openscad)
