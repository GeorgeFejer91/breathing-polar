# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.6", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Export native pilot data and Polar estimates aligned to measured belt samples."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

import reconstruct_pilot_feedback as replay
from benchmark_polar_processing import build_filters
from export_condition_ordered import CONDITIONS, load_paired
from validate_pilot_breathing import load_recording


WAVES = {
    "wave_chest_pca": ("existing", "ChestPCA"),
    "wave_chest_dt_200s": ("existing", "ChestDT-200s"),
    "wave_chest_dt_20s": ("existing", "ChestDT-20s"),
    "wave_bandpass_pca": ("Butterworth", "calibration PCA 0.04-0.45Hz ols"),
    "wave_signed_tilt_bandpass": ("refined bandpass", "tilt 0.065-0.22Hz ols"),
    "wave_rolling_pca": ("rolling PCA", "band 0.04-0.45Hz, 24s covariance ols"),
    "wave_recursive_tangent_pca": ("recursive tangent PCA", "gravity tau=4s, covariance tau=20s ols"),
    "wave_calibration_fir": ("calibration FIR", "0.5s taps, alpha=100"),
}
NATIVE = {
    "Accelerometer": ("polar_acc", ("polar_acc_x_mg", "polar_acc_y_mg", "polar_acc_z_mg")),
    "ECG": ("polar_ecg", ("polar_ecg_uv",)),
    "Respiration": ("vernier", ("vernier_force_n",)),
    "stim": ("target", ("target_force_n",)),
    "markers": ("marker", ("marker",)),
    "Metadata": ("metadata_sample", ("metadata_sample",)),
}
SOURCE_CHANNELS = {
    "Accelerometer": ("AccX", "AccY", "AccZ"),
    "ECG": ("ECG",),
    "Respiration": ("Force",),
    "stim": ("channel_1",),
    "markers": ("channel_1",),
    "Metadata": ("channel_1",),
}
PHAN = ("phan_score_g", "phan_threshold_g", "phan_bpm", "phan_baseline_ready",
        "phan_abs_dx_g", "phan_abs_dy_g", "phan_abs_dz_g")
FIELDS = (
    "row_type", "recording_id", "trial_number", "condition", "condition_repeat", "condition_order",
    "reordered_trial", "original_block", "feedback_gain", "color_cue", "trial_time_s",
    "tracking_start_s", "tracking_end_s", "recording_time_s", "source_stream_id",
    "source_sample_index", "source_lsl_timestamp_s", "clock_offset_s", "metadata_json_chunk",
    "vernier_force_n", "vernier_calibrated", *WAVES, "wave_source_recording_time_s",
    "wave_age_s", "wave_valid", "target_force_n", "target_age_s", "polar_packet_index",
    "polar_packet_end_s", "polar_packet_age_s", "polar_packet_gap", "polar_acc_x_mg",
    "polar_acc_y_mg", "polar_acc_z_mg", *PHAN, "phan_breath_event",
    "phan_breath_events_since_previous_plot", "polar_ecg_uv", "marker", "metadata_sample",
)


def causal_indices(source, observations):
    index = replay.previous_indices(source, observations)
    age = np.where(index >= 0, observations - source[index], np.nan)
    return np.where(age <= 1, index, -1), age


def phan_detector(axes_g, rate):
    """Preserve the phone detector's nominal time constants on the Polar sample clock."""
    short, long = round(.2 * rate), round(200 * rate)
    differences = np.abs(replay.trailing_mean(axes_g, short) - replay.trailing_mean(axes_g, long))
    score = differences.sum(axis=1)
    threshold = np.empty(len(score))
    above = np.zeros(len(score), dtype=bool)
    events = np.zeros(len(score), dtype=bool)
    value = 0.
    count = 0
    going_down = False
    last_event = 0
    width = round(rate)
    step = .000005 * 60 / rate
    for i, current in enumerate(score):
        if not 0 < value < 1:
            value = .05
        value += step if i and above[i - 1] else -step
        threshold[i] = value
        above[i] = current > value
        count += int(above[i])
        # The Unity loop checks the new flag before trimming its one-second buffer.
        if i > width:
            count -= int(above[i - width - 1])
        if count == 1:
            events[i] = not going_down and i - last_event > .25 * rate
            going_down = bool(events[i])
            if going_down:
                last_event = i

    index = np.arange(len(score)) + 1
    cumulative = np.r_[0, events.cumsum()]
    bpm = cumulative[index] - cumulative[np.maximum(0, index - round(60 * rate))]
    return score, threshold, events, bpm, index >= long, differences


def phan_values(detector, index):
    score, threshold, _, bpm, ready, differences = detector
    return dict(zip(PHAN, (round(score[index], 10), round(threshold[index], 10),
                          bpm[index], int(ready[index]), *np.round(differences[index], 10)), strict=True))


def trial_annotations(trials, labels, origin):
    rests = [int(label.split("after_trial=", 1)[1].split("|", 1)[0])
             for label in labels if label.startswith("rest_start|")]
    if (rests != [9, 18, 27] or [trial[0] for trial in trials] != list(range(1, 37))
            or Counter(t[1] for t in trials) != dict.fromkeys(CONDITIONS, 6)):
        raise ValueError("Unexpected pilot trial schedule")
    repeats = Counter()
    result = []
    for number, condition, gain, start, end in trials:
        order = CONDITIONS.index(condition) + 1
        repeats[condition] += 1
        repeat = repeats[condition]
        result.append(dict(trial_number=number, condition=condition, feedback_gain=gain,
                           condition_repeat=repeat, condition_order=order, reordered_trial=6 * (order - 1) + repeat,
                           original_block=1 + sum(number > last for last in rests),
                           color_cue="off" if condition.endswith("_no_feedback") else "on",
                           tracking_start_s=start - origin, tracking_end_s=end - origin))
    return result


def write_native(writer, directory, recording_id, streams, origin, trials, annotations, detector, packet_gaps):
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    offsets = replay.read_clock_offsets(directory)
    with (directory / "clock-offsets.csv").open(encoding="utf-8", newline="") as handle:
        for index, row in enumerate(csv.DictReader(handle)):
            writer.writerow(dict(row_type="clock_offset", recording_id=recording_id, source_sample_index=index,
                                 source_stream_id=row["stream_id"], source_lsl_timestamp_s=row["clock_time_s"],
                                 clock_offset_s=row["offset_s"]))
    # Keep fields within ordinary CSV reader limits while preserving the metadata.
    encoded = json.dumps(metadata, ensure_ascii=False, separators=(",", ":"))
    for offset in range(0, len(encoded), 16000):
        writer.writerow(dict(row_type="metadata", recording_id=recording_id, source_sample_index=offset // 16000,
                             metadata_json_chunk=encoded[offset:offset + 16000]))
    starts = np.array([trial[-2] for trial in trials])
    ends = np.array([trial[-1] for trial in trials])
    counts = Counter()
    for stream in metadata["streams"]:
        header = stream["header"]
        kind, stream_id = header["type"][0], header["stream_id"]
        row_type, columns = NATIVE[kind]
        source = directory / stream["csv"]
        if kind in streams:
            time = streams[kind][0]
        elif stream["sample_count"]:
            time = replay.correct_clock(np.loadtxt(source, delimiter=",", skiprows=1, usecols=0, ndmin=1),
                                        offsets[stream_id])
        else:
            time = np.array([])
        trial_index = replay.previous_indices(starts, time)
        tracked = (trial_index >= 0) & (time < ends[trial_index])
        base = dict(row_type=row_type, recording_id=recording_id, source_stream_id=stream_id)
        with source.open(encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            if tuple(next(reader)) != ("lsl_timestamp_s", *SOURCE_CHANNELS[kind]):
                raise ValueError(f"Unexpected {kind} CSV header")
            for index, (raw, stamp) in enumerate(zip(reader, time, strict=True)):
                original, *values = raw
                row = dict(base, source_sample_index=index, source_lsl_timestamp_s=original,
                           recording_time_s=stamp - origin)
                row.update(zip(columns, values, strict=True))
                if tracked[index]:
                    trial = trial_index[index]
                    row.update(annotations[trial], trial_time_s=stamp - starts[trial])
                if kind == "Accelerometer":
                    packet = index // replay.PACKET_SAMPLES
                    row.update(phan_values(detector, index), phan_breath_event=int(detector[2][index]),
                               polar_packet_index=packet, polar_packet_gap=int(packet_gaps[packet]),
                               polar_packet_end_s=time[(packet + 1) * replay.PACKET_SAMPLES - 1] - origin)
                writer.writerow(row)
                counts[row_type] += 1
        if counts[row_type] != stream["sample_count"]:
            raise ValueError(f"Unexpected {kind} sample count")
    return counts


def write_recording(writer, directory, recording_id, paired_fields, paired):
    streams = replay.read_recording(directory)
    marker_time, labels, _ = streams["markers"]
    origin, cal_start, cal_end, center, amplitude, trials = replay.parse_markers(marker_time, labels)
    belt_time, force, _ = streams["Respiration"]
    force = force[:, 0]
    acc_time, axes, rate = streams["Accelerometer"]
    target_time, target, _ = streams["stim"]
    calibration = replay.belt_calibration(belt_time, force, cal_start, cal_end, center, amplitude)
    relative_cal = dict(calibration, start_s=calibration["start_s"] - origin,
                        end_s=calibration["end_s"] - origin)
    with threadpool_limits(limits=1):
        rec = load_recording(directory, dict(recording_id=recording_id, calibration=relative_cal), streams=streams)
        bank = build_filters(rec, relative_cal)
    wave_time = rec.time[bank.first:]
    waveform = np.column_stack([bank.waves[key] for key in WAVES.values()])
    relative_belt = belt_time - origin
    wave_i, wave_age = causal_indices(wave_time, relative_belt)
    valid = (wave_i >= 0) & rec.available[bank.first:][wave_i]
    detector = phan_detector(axes / 1000, rate)
    endpoints = np.arange(replay.PACKET_SAMPLES - 1, len(axes), replay.PACKET_SAMPLES)
    packets = acc_time[endpoints]
    packet_gaps = np.r_[False, np.diff(packets) > 2 * replay.PACKET_SAMPLES / rate]
    packet_i, packet_age = causal_indices(packets, belt_time)
    cumulative_events = np.r_[0, detector[2].cumsum()]
    target_i = replay.previous_indices(target_time, belt_time)
    annotations = trial_annotations(trials, labels, origin)
    reference = .5 + (force - calibration["center_n"]) / (calibration["display_max_n"] - calibration["display_min_n"])
    plot_rows = 0
    for index in sorted(range(len(trials)), key=lambda index: annotations[index]["reordered_trial"]):
        number, _, _, start, end = trials[index]
        trial = dict(recording_id=recording_id, **annotations[index])
        writer.writerow(dict(row_type="trial", **trial))
        first, stop = np.searchsorted(belt_time, (start, end))
        existing = paired.pop((recording_id, number))
        if ([int(row["vernier_sample_index"]) for row in existing] != list(range(first, stop))
                or not np.array_equal([float(row["vernier_force_n"]) for row in existing], force[first:stop])):
            raise ValueError("Prior Polar benchmark disagrees with native Vernier samples")
        previous_packet = np.searchsorted(packets, start, side="left")
        previous_count = cumulative_events[previous_packet * replay.PACKET_SAMPLES]
        for j, prior in zip(range(first, stop), existing, strict=True):
            row = dict(trial, row_type="plot", source_sample_index=j, trial_time_s=belt_time[j] - start,
                       recording_time_s=relative_belt[j], vernier_force_n=force[j],
                       vernier_calibrated=reference[j], wave_valid=int(valid[j]))
            if np.isfinite(wave_age[j]):
                row["wave_age_s"] = wave_age[j]
            if valid[j]:
                row.update(zip(WAVES, waveform[wave_i[j]], strict=True))
                row["wave_source_recording_time_s"] = wave_time[wave_i[j]]
            if target_i[j] >= 0 and target_time[target_i[j]] >= start:
                row.update(target_force_n=target[target_i[j], 0], target_age_s=belt_time[j] - target_time[target_i[j]])
            if np.isfinite(packet_age[j]):
                row["polar_packet_age_s"] = packet_age[j]
            packet = packet_i[j]
            if packet >= 0:
                if int(prior["polar_packet_index"]) != packet:
                    raise ValueError("Prior Polar benchmark disagrees with inferred packet pairing")
                sample = endpoints[packet]
                count = cumulative_events[sample + 1]
                row.update(phan_values(detector, sample), polar_packet_index=packet,
                           polar_packet_end_s=packets[packet] - origin, polar_packet_gap=int(packet_gaps[packet]),
                           phan_breath_events_since_previous_plot=max(0, count - previous_count))
                past_gap = j > first and packet_i[j - 1] < 0
                if past_gap:
                    row["phan_breath_events_since_previous_plot"] = None
                previous_count = max(count, previous_count)
                row.update({field: prior[field] if prior[field] not in {"NaN", "nan"} else ""
                            for field in paired_fields})
            writer.writerow(row)
            plot_rows += 1
    counts = write_native(writer, directory, recording_id, streams, origin, trials, annotations, detector, packet_gaps)
    counts["plot"] = plot_rows
    return counts


def export(source, benchmark, destination):
    header, pairs = load_paired(benchmark)
    paired_fields = tuple(field for field in header if field.startswith("adr_"))
    pairs = {key: [dict(zip(header, row, strict=True)) for row in rows] for key, rows in pairs.items()}
    recordings = sorted(path.parent for path in source.glob("*/metadata.json"))
    if len(recordings) != 2:
        raise ValueError("Expected the two pilot XDF exports")
    destination.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with TemporaryDirectory(dir=destination.parent) as stage:
        temporary = Path(stage) / destination.name
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, (*FIELDS, *paired_fields))
            writer.writeheader()
            for ordinal, path in enumerate(recordings, 1):
                recording = f"pilot-{ordinal:02d}"
                current = write_recording(writer, path, recording, paired_fields, pairs)
                counts.update(current)
                print(f"{recording}: {current['plot']:,} paired belt rows", flush=True)
        if pairs:
            raise ValueError("Unmatched prior benchmark trials remain")
        temporary.replace(destination)
    print(f"Exported {counts['plot']:,} plot rows and {counts.total() - counts['plot']:,} native sample and marker rows")
    print(destination)


if __name__ == "__main__":
    data = replay.ROOT / "data"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=data / "xdf-csv")
    parser.add_argument("--benchmark-dir", type=Path, default=data / "breathing-benchmark")
    parser.add_argument("--output", type=Path, default=data / "waveform-reference.csv")
    args = parser.parse_args()
    export(args.input_dir, args.benchmark_dir, args.output)
