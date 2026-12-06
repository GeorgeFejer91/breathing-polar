# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8", "pandas==3.0.1", "tzdata==2025.3"]
# ///
"""Compare direct chest depth and an ideal Polar rotor with a concurrent belt."""

import argparse
import csv
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen
from zoneinfo import ZoneInfo

import numpy as np
from benchmark_circumference_linkage import MODELED_REDUCTION, rotor_readout
from benchmark_parallel_waveforms import HOLD_TICKS, hold_accuracy, hold_starts
from scipy.signal import butter, sosfiltfilt
from score_wearer_control import (
    cycle_depth_agreement,
    cycle_intervals,
    cycle_score,
    waveform,
)

HZ = 10
SETUP_START = 15
SETUP_END = 55
TEST_START = 85
TOLERANCE = 0.1
FRESHNESS_S = 0.25
SHIFTS = np.arange(-40, 41) / HZ
RECIPES = (
    ("latest optical depth", 0),
    ("100 ms Polar packets", 10),
    ("360 ms Polar packets", 36),
)
RELEASE = "https://agh.rodbuk.pl"
DATASET = (
    RELEASE
    + "/api/datasets/:persistentId/versions/1.0?persistentId=doi:10.58032/AGH/EGVPXQ"
)
REQUIRED = re.compile(
    r"(?:RR_(?:Tof_S\d{2}|Belt_S\d{2}_Tof)_\d{8}|02_recordings|03_protocol-phases)\.csv"
)


def verify_bytes(row, body):
    checksum = hashlib.new(row["checksum"]["type"].lower(), body).hexdigest()
    if checksum != row["checksum"]["value"] or len(body) != row["filesize"]:
        raise ValueError(f"Original file does not match the manifest: {row['name']}")


def download(folder):
    """Fetch the original CSVs and their checksums from the public version-1 release."""
    with urlopen(DATASET, timeout=30) as reply:
        version = json.load(reply)["data"]
    if (version["versionNumber"], version["versionMinorNumber"]) != (1, 0):
        raise ValueError("This benchmark requires version 1.0 of the optical archive")
    manifest = [
        {
            "name": file["label"],
            **{key: file["dataFile"][key] for key in ("id", "checksum", "filesize")},
        }
        for file in version["files"]
        if REQUIRED.fullmatch(file["label"])
    ]
    folder.mkdir(parents=True, exist_ok=True)

    def fetch(row):
        path = folder / row["name"]
        if path.exists():
            return
        url = f"{RELEASE}/api/access/datafile/{row['id']}?format=original"
        with urlopen(url, timeout=30) as reply:
            body = reply.read()
        verify_bytes(row, body)
        path.write_bytes(body)

    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(fetch, manifest))
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def require_verified_files(folder):
    rows = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    rows = [row for row in rows if REQUIRED.fullmatch(row["name"])]
    if len({row["name"] for row in rows}) != 26:
        raise ValueError("Expected 12 depth/belt pairs and two metadata CSVs")
    for row in rows:
        verify_bytes(row, (folder / row["name"]).read_bytes())


def load_trace(path, columns):
    time, values = np.loadtxt(
        path, delimiter=",", skiprows=1, usecols=columns, unpack=True
    )
    if not np.isfinite((time, values)).all() or np.any(np.diff(time) <= 0):
        raise ValueError(f"Expected ordered, finite samples in {path.name}")
    return time, values


def latest(time, values, ticks):
    index = np.searchsorted(time, ticks, side="right") - 1
    valid = (index >= 0) & (ticks - time[index] <= FRESHNESS_S)
    return np.where(valid, values[index], np.nan)


def fixed_scale(values, setup):
    low, high = np.nanquantile(values[setup], [0.05, 0.95])
    if not np.isfinite((low, high)).all() or high <= low:
        raise ValueError("The fixed sensor scale needs a nonzero setup range")
    return (values - low) / (high - low)


def virtual_polar(time, motion, ticks, setup):
    """Drive an ideal rotor with observed depth and release only completed packets."""
    native_time = np.arange(round(ticks[-1] * 100) + 1) / 100
    travel = latest(time, motion / MODELED_REDUCTION, native_time)
    center = np.nanmedian(
        travel[(native_time >= SETUP_START) & (native_time < SETUP_END)]
    )
    finite = np.flatnonzero(np.isfinite(travel))
    runs = np.split(finite, np.flatnonzero(np.diff(finite) != 1) + 1)
    for name, count in RECIPES[1:]:
        level = np.full_like(travel, np.nan)
        for run in runs:
            if len(run) >= count:
                # Restart at the next complete packet boundary after a dropout.
                whole = run[(-run[0]) % count :]
                if len(whole) >= count:
                    level[whole] = rotor_readout(travel[whole], center, count, 0)
        yield name, fixed_scale(level[np.rint(ticks * 100).astype(int)], setup)


def band_r(reference, depth):
    if not np.isfinite((reference, depth)).all() or len(reference) < 30:
        return None
    sos = butter(2, (0.10, 0.75), fs=HZ, btype="bandpass", output="sos")
    return waveform(sosfiltfilt(sos, reference), sosfiltfilt(sos, depth))["signed_r"]


def choose_offset(reference, depth, setup):
    fits = [band_r(row[setup], depth[setup]) for row in reference]
    candidates = [
        (score, -abs(shift), i)
        for i, (score, shift) in enumerate(zip(fits, SHIFTS, strict=True))
        if score is not None
    ]
    if not candidates:
        raise ValueError("No complete initial overlap for the early clock diagnostic")
    best = max(candidates)[2]
    return best, fits[best]


def agreement(ticks, reference, output):
    return {
        **waveform(reference, output),
        **cycle_score(ticks, reference, output, TOLERANCE),
        **cycle_depth_agreement(
            reference,
            output,
            cycle_intervals(ticks, reference, TOLERANCE, FRESHNESS_S),
            TOLERANCE,
        ),
    }


def hold_windows(belt_time, ref, mark, output):
    inside = (belt_time >= float(mark["apnea_start_s"]) + 2) & (
        belt_time < float(mark["apnea_stop_s"])
    )
    if inside.sum() < HOLD_TICKS:
        return {}
    windows = list(hold_starts(ref[inside]))
    observed = output[inside]
    covered = [
        (label, window)
        for label, window in windows
        if np.isfinite(observed[window]).all()
    ]
    scores = hold_accuracy(ref[inside], observed, covered)
    for label, row in scores.items():
        row["reference_windows"] = sum(kind == label for kind, _ in windows)
    return scores


def evaluate(optical, belt, nominal, mark):
    optical_time, motion = optical
    belt_time, resistance = belt
    ticks = np.arange(int(np.floor(optical_time[-1] * HZ)) + 1) / HZ
    setup = (ticks >= SETUP_START) & (ticks < SETUP_END)
    confirm = (ticks >= SETUP_END) & (ticks < TEST_START)
    depth = fixed_scale(latest(optical_time, motion, ticks), setup)
    reference = np.array(
        [latest(belt_time, resistance, ticks + nominal + shift) for shift in SHIFTS]
    )
    neutral = len(SHIFTS) // 2
    offset, early_r = choose_offset(reference, depth, setup)
    later = (
        (ticks >= TEST_START) & np.isfinite(reference).all(axis=0) & np.isfinite(depth)
    )
    bank = {RECIPES[0][0]: depth}
    for name, series in virtual_polar(optical_time, motion, ticks, setup):
        bank[name] = series
        later &= np.isfinite(series)
    ref = np.stack([fixed_scale(row, setup) for row in reference])
    later_depth = np.where(later, depth, np.nan)
    upper = [waveform(row, later_depth)["signed_r"] for row in ref]
    later_continuous = np.all(np.diff(np.flatnonzero(later)) == 1)
    result = {
        "nominal_optical_start_on_belt_s": float(nominal),
        "early_shift_s": float(SHIFTS[offset]),
        "early_band_r": early_r,
        "confirm_band_r": band_r(ref[offset, confirm], depth[confirm]),
        "later_band_r": band_r(ref[offset, later], depth[later])
        if later_continuous
        else None,
        "retrospective_best_fixed_shift_raw_depth_r": max(
            x for x in upper if x is not None
        ),
        "methods": {},
    }
    for i, label in ((neutral, "nominal"), (offset, "earlier_aligned")):
        result["methods"][label] = {
            name: {
                **agreement(
                    ticks,
                    np.where(later, ref[i], np.nan),
                    np.where(later, values, np.nan),
                ),
                "quiet": hold_windows(
                    ticks + nominal + SHIFTS[i], ref[i], mark, values
                ),
            }
            for name, values in bank.items()
        }
    return result


def report(folder):
    require_verified_files(folder)
    with (folder / "03_protocol-phases.csv").open(newline="", encoding="utf-8") as file:
        marks = {
            row["participant_id"]: row
            for row in csv.DictReader(file)
            if row["modality"] == "tof"
        }
    result = {}
    with (folder / "02_recordings.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["modality"] != "tof":
                continue
            participant, day = row["participant_id"], row["sensor_date"]
            times, distance = load_trace(
                folder / f"RR_Tof_{participant}_{day}.csv", (0, 2)
            )
            belt = load_trace(folder / f"RR_Belt_{participant}_Tof_{day}.csv", (0, 1))
            start = datetime.fromisoformat(row["session_start"]).replace(
                tzinfo=ZoneInfo("Europe/Warsaw")
            )
            result[participant] = evaluate(
                (times - times[0], -distance),
                belt,
                times[0] - start.timestamp(),
                marks[participant],
            )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument(
        "--download",
        action="store_true",
        help="retrieve the public version-1 CSVs first",
    )
    args = cli.parse_args()
    if args.download:
        download(args.folder)
    print(json.dumps(report(args.folder), indent=2, allow_nan=False))
