# /// script
# requires-python = ">=3.11"
# dependencies = ["h5py==3.15.1", "numpy==2.4.2", "pandas==3.0.1", "scipy==1.17.0", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Test a fixed level tracked from sternal acceleration across rest and speaking."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import h5py
import numpy as np
from benchmark_adaptive_feedback import BASE, read_pilots, summarize, uncued_pace
from benchmark_chest_array import polar_rate_grid
from benchmark_polar_only import spans
from benchmark_sensor_shirt import CANDIDATES, frozen_candidates, score_window
from benchmark_volitional_feedback import OUTCOMES
from numpy.lib.stride_tricks import sliding_window_view
from polar_signal_processing import HZ, trailing_mean
from reconstruct_pilot_feedback import PACKET_SAMPLES, ROOT
from threadpoolctl import threadpool_limits

SOURCE_COMMIT = "8bdcb602e7b74aee1cc0069bb69394efb23e1e3b"
CHECKSUMS = {
    "x": "44409bfa3291db00dbed17857e4bad8e94029c017bf2ccdd0df919c218d89025",
    "y": "ea9abc59150469b14222fffbcfca32baa90bcb3fe04ee1b6c76f35454f0b27dd",
    "z": "c8abdf603181f8a7ded44c0dca5b1e6111b2d37447dac324f4659e91b1bea4fd",
    "rip": "1f1f46f26267d1c74e3bc0fc52dfb037c4e56dd26a7adff4e0a4bd40323974b3",
    "impedance": "de61d06fa1262ec293f70d6ffe8d4bd146885b48189590a43301610c84c34268",
}
# Matched task markers from the released labels. No waveform fit adjusts their offset.
TASKS = {
    "supine": {"rest": (17, 197), "aloud": (663, 753), "silent reading": (780, 871)},
    "seated": {
        "rest": (223, 403),
        "aloud": (920, 1011),
        "silent reading": (1028, 1119),
    },
    "standing": {
        "rest": (419, 600),
        "aloud": (1151, 1242),
        "silent reading": (1294, 1385),
    },
}
SHIFT_S = 0.47
END_S = 1385
SETUP_S = 60
READOUT = CANDIDATES.index("setup axis")
MEDIAN_POINTS = 5
FIELDS = (
    "signed_r",
    "phase_locking",
    "phase_coverage",
    "peak_mae",
    "trough_mae",
    "rise_gain",
    "fall_gain",
    "reference_median_bpm",
    "estimated_median_bpm",
)


def read_signals(folder, archive, fields, hz):
    path = folder / f"{archive}.zip"
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != CHECKSUMS[archive]:
            raise ValueError(f"Archive differs from the pinned release: {path.name}")
    length = (END_S + 1) * hz
    signals = []
    with ZipFile(path) as zipped:
        for field in fields:
            # Read the numeric HDF5 column only. The separate label column is an object array.
            with h5py.File(io.BytesIO(zipped.read(f"{field}.h5")), "r") as source:
                values = source[f"{field}/block0_values"]
                if values.shape != (3750 * hz + 1, 1) or values.dtype.kind != "f":
                    raise ValueError(f"Unexpected sample count or layout in {field}")
                signals.append(values[:length, 0])
    return np.column_stack(signals)


def normalize(reference, setup):
    low, center, high = np.quantile(reference[setup], (0.05, 0.50, 0.95), axis=0)
    if not np.all(high > low):
        raise ValueError("A reference has no usable setup range")
    return (reference - center) / (high - low)


def trailing_median(values):
    output = np.full_like(values, np.nan)
    for section in spans(np.isfinite(values)):
        history = np.pad(values[section], (MEDIAN_POINTS - 1, 0), mode="edge")
        output[section] = np.median(sliding_window_view(history, MEDIAN_POINTS), axis=1)
    return output


def simulated_holds():
    # Both holds and reversals exceed the 0–1 setup span. The filter starts at 0.5.
    levels = np.repeat([0.5, 1.5, 1.35, -0.5, -0.35, 0.5], 4 * HZ)
    filtered = trailing_median(levels)
    settling = (MEDIAN_POINTS - 1) // 2
    if not np.array_equal(filtered[settling:], levels[:-settling]):
        raise ValueError(
            "The trailing median did not preserve the synthetic hold levels"
        )
    return {"held_levels": levels[:: 4 * HZ].tolist(), "step_delay_s": settling / HZ}


def score_task(time, reference, estimate, start, end, blocks):
    scores = []
    for left, right in zip(blocks[:-1], blocks[1:], strict=True):
        section = (time >= start + left * (end - start)) & (
            time < start + right * (end - start)
        )
        scores.append(
            score_window(time[section], reference[section], estimate[section])
        )
    result = {"blocks": len(scores)}
    for field in FIELDS:
        values = [row[field] for row in scores if row[field] is not None]
        result[field] = float(np.median(values)) if values else None
    result["blocks_at_signed_r_0_90"] = sum(
        (row["signed_r"] or 0) >= 0.90 for row in scores
    )
    return result


def test_rate(xyz, rip, impedance, rate, shift):
    clock = np.arange(END_S * HZ) / HZ
    time, held, _ = polar_rate_grid(
        xyz,
        1000,
        clock + shift,
        packet_samples=PACKET_SAMPLES,
        quantized=True,
        native_hz=rate,
    )
    time = clock[-len(time) :]
    reference = np.column_stack(
        (
            rip[(time * 256 + 1e-8).astype(int)],
            impedance[((time + 0.476) * 250 + 1e-8).astype(int)],
        )
    )
    reference = trailing_mean(reference, 2)
    setups = {}
    for posture, tasks in TASKS.items():
        start = tasks["rest"][0]
        setup = (time >= start) & (time < start + SETUP_S)
        scaled = normalize(reference, setup)
        fixed = frozen_candidates(time, held, setup)[:, READOUT]
        setups[posture] = scaled, fixed, trailing_median(fixed)

    results = {}
    for posture, tasks in TASKS.items():
        scaled = setups[posture][0]
        # Each reference is fixed by its own same-posture 60 s setup. The tilt puts no
        # belt parameters into its waveform, amplitude, or time base.
        by_task = results[posture] = {}
        for task, (start, end) in tasks.items():
            if task == "rest":
                start += SETUP_S
                blocks = np.linspace(0, 1, 5)
            else:
                blocks = np.linspace(0, 1, 4)
            by_task[task] = {
                "abdomen compared with thorax": score_task(
                    time, scaled[:, 0], scaled[:, 1], start, end, blocks
                ),
                "impedance compared with thorax": score_task(
                    time, scaled[:, 0], scaled[:, 2], start, end, blocks
                ),
            }
            waves = {
                "supine setup reused": setups["supine"][1],
                "same posture setup": setups[posture][1],
                "same posture with trailing median": setups[posture][2],
            }
            for name, candidate in waves.items():
                by_task[task][name] = score_task(
                    time, scaled[:, 0], candidate, start, end, blocks
                )
    return results


def pilot_scores(data, replay):
    names = BASE, "live rest + gain with trailing median"

    def levels(_streams, _timeline, parent, _tracker, settings):
        fixed = settings["gain"] * parent
        return np.column_stack((fixed, trailing_median(fixed)))

    pilots = read_pilots(data, replay, levels, chronological=True)
    reserved, rests = summarize(pilots, development=False, names=names)
    trials = np.array(
        [row for paced, _ in pilots for repeat, row in paced if repeat >= 5]
    )
    for col, name in enumerate(names):
        reserved[name]["trials_at_signed_r_0_90"] = int(
            np.sum(trials[:, col, OUTCOMES.index("r")] >= 0.90)
        )
        reserved[name]["uncued_pace"] = uncued_pace(rests, col)
    return {"reserved_paced_trials": len(trials), "scores": reserved}


def report(folder, data, replay):
    xyz = 1000 * np.column_stack(
        [read_signals(folder, axis, [f"df_acc_{axis}"], 1000)[:, 0] for axis in "xyz"]
    )
    rip = read_signals(folder, "rip", ["df_thorax", "df_abdomen"], 256)
    impedance = read_signals(folder, "impedance", ["df_impedance"], 250)
    return {
        "public_source_commit": SOURCE_COMMIT,
        "accelerometer_to_reference_marker_offset_s": SHIFT_S,
        "trailing_median_simulated_holds": simulated_holds(),
        "reserved_h10_vernier": pilot_scores(data, replay),
        "matched_markers": {
            str(rate): test_rate(xyz, rip, impedance, rate, SHIFT_S)
            for rate in (100, 200)
        },
        "as_exported_200_hz_sensitivity": test_rate(xyz, rip, impedance, 200, 0),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_directory", type=Path)
    parser.add_argument("--pilot-data", type=Path, default=ROOT / "data/xdf-csv")
    parser.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        print(
            json.dumps(
                report(args.archive_directory, args.pilot_data, args.replay),
                indent=2,
                allow_nan=False,
            )
        )
