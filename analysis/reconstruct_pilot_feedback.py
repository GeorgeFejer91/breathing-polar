# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.6"]
# ///
"""Replay the MPI feedback channels for the two exported Respyra pilot recordings."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CALIBRATION_SECONDS = 15.0
CALIBRATION_SCALE = 0.8
PACKET_SAMPLES = 36  # Observed grouping in both pilot exports at nominal 100 Hz.
COLUMNS = (
    "data_origin", "recording_id", "trial_number", "condition", "feedback_gain",
    "tracking_frame_index", "recording_time_s", "trial_time_s", "target_force_n",
    "vernier_force_n", "vernier_sample_age_s", "polar_packet_age_s",
    "vernier_feedback", "polar_chest_pca_feedback", "polar_chest_dt_feedback",
)


def read_clock_offsets(directory):
    offsets = defaultdict(list)
    with (directory / "clock-offsets.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            offsets[int(row["stream_id"])].append((float(row["clock_time_s"]), float(row["offset_s"])))
    return offsets


def correct_clock(stamps, clock_points):
    if len(clock_points) < 2:
        raise ValueError("Insufficient clock offsets")
    clock_t, clock_offset = np.array(clock_points).T
    center = clock_t.mean()
    intercept, drift = np.polynomial.polynomial.polyfit(clock_t - center, clock_offset, 1)
    return stamps + (intercept + drift * (stamps - center))


def read_recording(directory):
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    offsets = read_clock_offsets(directory)
    streams = {}
    channels = {"Accelerometer": ("AccX", "AccY", "AccZ"), "Respiration": ("Force",),
                "stim": ("channel_1",), "markers": ("channel_1",)}
    for stream in metadata["streams"]:
        header = stream["header"]
        kind = header["type"][0]
        if kind not in channels:
            continue
        if kind in streams:
            raise ValueError(f"Expected a single {kind} stream")
        with (directory / stream["csv"]).open(encoding="utf-8", newline="") as handle:
            rows = csv.reader(handle)
            if tuple(next(rows)) != ("lsl_timestamp_s", *channels[kind]):
                raise ValueError(f"Unexpected {kind} channel labels")
            if kind == "markers":
                stamps, values = zip(*[(float(stamp), label) for stamp, label in rows], strict=True)
                stamps = np.array(stamps)
            else:
                data = np.loadtxt(handle, delimiter=",", ndmin=2)
                stamps, values = data[:, 0], data[:, 1:]
        if len(stamps) != stream["sample_count"] or not np.isfinite(stamps).all():
            raise ValueError(f"Invalid {kind} timestamps or sample count")
        stamps = correct_clock(stamps, offsets[header["stream_id"]])
        if kind != "Accelerometer" and np.any(np.diff(stamps) <= 0):
            raise ValueError(f"Non-increasing timestamps in {kind}")
        streams[kind] = (stamps, values, float(header["nominal_srate"][0]))
    if set(streams) != set(channels):
        raise ValueError("A required pilot stream is missing")
    return streams


def parse_markers(stamps, labels):
    events = defaultdict(list)
    trials = []
    trial = start = None
    for stamp, label in zip(stamps, labels, strict=True):
        event, *parts = label.split("|")
        if event == "trial_start":
            if trial is not None:
                raise ValueError("Overlapping trials")
            fields = dict(part.split("=", 1) for part in parts)
            trial = (int(fields["n"]), fields["cond"], float(fields["feedback"]))
        elif event == "tracking_start":
            if trial is None or start is not None or (trials and trials[-1][:3] == trial):
                raise ValueError("Unexpected tracking start")
            start = stamp
        elif event == "tracking_end":
            if start is None or stamp <= start:
                raise ValueError("Unexpected tracking end")
            trials.append((*trial, start, stamp))
            start = None
        elif event == "trial_end":
            if start is not None or not trials or trials[-1][:3] != trial:
                raise ValueError("Trial ended without a complete tracking interval")
            trial = None
        elif event in {"session_start", "range_cal_start", "range_cal_end", "calibration_accepted"}:
            events[event].append((stamp, parts))
    if trial is not None or not trials:
        raise ValueError("Expected completed pilot trials")
    for key in ("session_start", "range_cal_start", "range_cal_end", "calibration_accepted"):
        if len(events[key]) != 1:
            raise ValueError(f"Expected exactly one {key} marker")
    fields = dict(part.split("=", 1) for part in events["calibration_accepted"][0][1])
    session_start, cal_start, cal_end = (events[key][0][0] for key in (
        "session_start", "range_cal_start", "range_cal_end"))
    if not session_start < cal_start < cal_end < trials[0][-2]:
        raise ValueError("Unexpected order of calibration and tracking")
    return session_start, cal_start, cal_end, float(fields["center"]), float(fields["amplitude"]), trials


def trimmed_range(values):
    ordered = np.sort(values)
    count = len(ordered)
    lo_index = int(count * 5 / 100)
    hi_index = max(lo_index, int(count * 95 / 100) - 1)
    return ordered[lo_index], ordered[hi_index]


def belt_calibration(times, force, phase_start, phase_end, marker_center, marker_amplitude):
    starts = np.flatnonzero((times >= phase_start) & (times + CALIBRATION_SECONDS <= phase_end))
    matches = []
    for i in starts:
        stop = np.searchsorted(times, times[i] + CALIBRATION_SECONDS)
        values = force[i:stop]
        if len(values) < 20 or not np.isfinite(values).all():
            continue
        lo, hi = trimmed_range(values)
        if (f"{(lo + hi) / 2:.4f}" == f"{marker_center:.4f}"
                and f"{max((hi - lo) * CALIBRATION_SCALE / 2, 0.5):.4f}" == f"{marker_amplitude:.4f}"):
            matches.append((i, lo, hi))
    if not matches:
        raise ValueError("No 15-second Vernier window reproduces the accepted calibration marker")
    index, lo, hi = matches[(len(matches) - 1) // 2]
    padding = 0.2 * (hi - lo)
    return {
        "start_s": float(times[index]),
        "end_s": float(times[index] + CALIBRATION_SECONDS),
        "matching_windows": len(matches),
        "candidate_start_span_s": float(times[matches[-1][0]] - times[matches[0][0]]),
        "center_n": float((lo + hi) / 2),
        "display_min_n": float(lo - padding),
        "display_max_n": float(hi + padding),
    }


def trailing_mean(axes, width):
    end = np.arange(1, len(axes) + 1)
    start = np.maximum(end - width, 0)
    sums = np.vstack((np.zeros(3), np.cumsum(axes, axis=0)))
    return (sums[end] - sums[start]) / (end - start)[:, None]


def polar_packet_snapshots(times, axes, rate):
    # Keep acquisition order. Backdated timestamps overlap at packet boundaries.
    packet_times = times.reshape(-1, PACKET_SAMPLES)
    if not np.allclose(np.diff(packet_times, axis=1), 1 / rate, rtol=0, atol=1e-6):
        raise ValueError("Polar timestamps do not match the expected packet grouping")
    ends = packet_times[:, -1]
    if np.any(np.diff(ends) <= 0) or not np.isfinite(axes).all():
        raise ValueError("Expected ordered Polar packet ends and finite axes")
    ema = np.empty_like(axes, dtype=float)
    ema[0] = axes[0]
    alpha = 1 / (1 + rate * 0.18)
    for i in range(1, len(axes)):
        ema[i] = ema[i - 1] + alpha * (axes[i] - ema[i - 1])
    short, long = max(1, round(rate * 0.2)), max(1, round(rate * 200))
    detrended = trailing_mean(axes, short) - trailing_mean(axes, long)
    indices = np.arange(PACKET_SAMPLES - 1, len(axes), PACKET_SAMPLES)
    ready = indices + 1 >= short
    return ends[ready], ema[indices[ready]], detrended[indices[ready]]


def previous_indices(source_times, observations):
    return np.searchsorted(source_times, observations, side="right") - 1


def fit_polar_calibration(force, ema, detrended):
    if len(force) < 20:
        raise ValueError("Fewer than 20 paired samples in the Polar calibration window")
    center = ema.mean(axis=0)
    centered = ema - center
    _, vectors = np.linalg.eigh(centered.T @ centered)
    axis = vectors[:, -1]
    bounds = []
    for projected in (centered @ axis, detrended @ axis):
        direction = (force - force.mean()) @ (projected - projected.mean())
        sign = -1 if direction < 0 else 1
        lo, hi = trimmed_range(sign * projected)
        padding = 0.2 * (hi - lo)
        bounds.append((sign, (lo + hi) / 2, lo - padding, hi + padding) if hi - lo > 1e-6 else None)
    return center, axis, bounds


def render_feedback(force, ema, detrended, calibration, belt_center, belt_lo, belt_hi, gain):
    center, axis, bounds = calibration
    vernier = np.clip((belt_center + gain * (force - belt_center) - belt_lo) / (belt_hi - belt_lo), 0, 1)
    results = [vernier]
    for projected, limits in zip(((ema - center) @ axis, detrended @ axis), bounds, strict=True):
        if limits is None:
            results.append(np.full(force.shape, np.nan))
        else:
            sign, midpoint, lo, hi = limits
            values = midpoint + gain * (sign * projected - midpoint)
            results.append(np.clip((values - lo) / (hi - lo), 0, 1))
    return np.column_stack(results).astype(np.float32)


def replay(directory, recording_id, writer):
    streams = read_recording(directory)
    marker_t, markers, _ = streams["markers"]
    origin, cal_start, cal_end, center, amplitude, trials = parse_markers(marker_t, markers)
    belt_t, force, _ = streams["Respiration"]
    force = force[:, 0]
    polar_t, axes, rate = streams["Accelerometer"]
    target_t, target, _ = streams["stim"]
    cal = belt_calibration(belt_t, force, cal_start, cal_end, center, amplitude)
    packet_t, ema, detrended = polar_packet_snapshots(polar_t, axes, rate)
    cal_belt = (belt_t >= cal["start_s"]) & (belt_t < cal["end_s"])
    paired = previous_indices(packet_t, belt_t[cal_belt])
    paired_ok = (paired >= 0) & (belt_t[cal_belt] - packet_t[paired] <= 1.0)
    calibration = fit_polar_calibration(force[cal_belt][paired_ok], ema[paired[paired_ok]], detrended[paired[paired_ok]])

    total = 0
    finite = np.zeros(3, dtype=int)
    for trial, condition, gain, start, end in trials:
        first, stop = np.searchsorted(target_t, [start, end])
        frames = target_t[first:stop]
        if len(frames) == 0:
            raise ValueError(f"Tracking target is absent for trial {trial}")
        belt_index = previous_indices(belt_t, frames)
        polar_index = previous_indices(packet_t, frames)
        belt_age = np.where(belt_index >= 0, frames - belt_t[belt_index], np.nan)
        polar_age = np.where(polar_index >= 0, frames - packet_t[polar_index], np.nan)
        held_force = np.where(belt_index >= 0, force[belt_index], np.nan)
        feedback_force = np.where(belt_index >= 1, held_force, np.nan)
        feedback = render_feedback(feedback_force, ema[polar_index], detrended[polar_index], calibration,
                                   cal["center_n"], cal["display_min_n"], cal["display_max_n"], gain)
        feedback[~(polar_age <= 1.0), 1:] = np.nan
        values = np.column_stack((frames - origin, frames - start, target[first:stop, 0],
                                  held_force, belt_age, polar_age, feedback))
        for frame, row in enumerate(values, start=1):
            writer.writerow(("pilot_offline_reconstruction", recording_id, trial, condition, gain, frame,
                             *(f"{value:.8f}" if np.isfinite(value) else "NaN" for value in row)))
        total += len(frames)
        finite += np.isfinite(feedback).sum(axis=0)
    cal["start_s"] -= origin
    cal["end_s"] -= origin
    return {"recording_id": recording_id, "trials": len(trials), "tracking_rows": total,
            "calibration": cal, "polar_calibration_pairs": int(paired_ok.sum()),
            "polar_packets": len(packet_t), "finite_rows": dict(zip(COLUMNS[-3:], finite.tolist()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "data/xdf-csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/reconstructed-feedback")
    args = parser.parse_args()
    recordings = sorted(path.parent for path in args.input_dir.glob("*/metadata.json"))
    if len(recordings) != 2:
        parser.error("Expected two pilot XDF CSV export directories")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir) as temporary:
        stage = Path(temporary)
        output = stage / "pilot-feedback-reconstructed.csv"
        with output.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(COLUMNS)
            checks = [replay(recording, f"pilot-{index:02d}", writer)
                      for index, recording in enumerate(recordings, start=1)]
        patch = ROOT / "experiment/mpi-feedback-comparison.patch"
        manifest = {
            "data_origin": "pilot_offline_reconstruction",
            "patch_sha256": hashlib.sha256(patch.read_bytes()).hexdigest(),
            "csv_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            "clock_correction": "Single linear fit to each stream's exported LSL clock offsets",
            "frame_time": "Recorded target emission (before frame flip)",
            "polar_availability": "Last timestamp of each inferred 36-sample packet",
            "calibration_window": "Lower median of matching 15-second Vernier windows",
            "recordings": checks,
        }
        receipt = stage / "reconstruction.json"
        receipt.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        output.replace(args.output_dir / output.name)
        receipt.replace(args.output_dir / receipt.name)
    for check in checks:
        print(f"{check['recording_id']}: {check['trials']} tracking trials, {check['tracking_rows']} rows")
    print(args.output_dir / output.name)


if __name__ == "__main__":
    main()
