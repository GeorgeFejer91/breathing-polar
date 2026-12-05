# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5", "scipy==1.17.0"]
# ///

"""Replay H10 acceleration receipt timing measured in a public BLE chamber."""

import argparse
import csv
import io
import json
import re
import struct
from functools import partial
from hashlib import file_digest
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from benchmark_circumference_linkage import score_breaths
from benchmark_circumference_timing import METRICS
from benchmark_linkage_packets import (
    NS,
    SOURCE_HZ,
    box_scenario,
    depth_trials,
    independent_reference,
    replay_packets,
    simulated_packets,
)
from check_polar_linkage import level_to_mm
from polar_packet_readout import MAX_AGE_S

RATE, COUNT = 200, 36
INTERVAL = COUNT / RATE
UPDATES = (10, 50)
MODES = ("last 30 ms", "short lead")
TRIALS = ((0, 0), (12, 60), (24, 120))
CONDITIONS = {
    "forced_channel_no_load": "quiet",
    "forced_channel_duty75pct": "forced overlap",
}
ARCHIVE_MD5 = "437819e5b13eeabe22007fe41432d38d"
HEADER = b"btsnoop\0\0\0\0\x01\0\0\x07\xd1"
ATT_ACCELERATION = b"\x1b\x32\x00\x02"
ATT_START_ACCELERATION = b"\x12\x2f\x00\x02\x02"


def capture_times(stream):
    """Return complete ACC receipt clocks and the first matching stream request."""
    if stream.read(len(HEADER)) != HEADER:
        raise ValueError("Expected Linux monitor btsnoop v1")
    pending = {}
    starts = {}
    rows = []
    connection = None
    while record := stream.read(24):
        size, captured, flags, drops, received = struct.unpack(">4IQ", record)
        data = stream.read(captured)
        if drops or captured != size or len(data) != captured:
            raise ValueError("Incomplete host capture")
        # Linux monitor opcodes 4 and 5 are ACL TX and RX, respectively.
        direction = flags & 0xFFFF
        if direction not in (4, 5):
            continue
        handle, acl_size = struct.unpack_from("<HH", data)
        key = (flags >> 16, handle & 0xFFF)
        boundary = (handle >> 12) & 3
        body = data[4:]
        if len(body) != acl_size:
            raise ValueError("Invalid ACL packet length")
        if direction == 4:
            if boundary != 1 and body[2:].startswith(
                b"\x04\x00" + ATT_START_ACCELERATION
            ):
                starts.setdefault(key, []).append(received)
            continue
        if boundary != 1:
            if key in pending:
                raise ValueError("Incomplete acceleration notification")
            length, cid = struct.unpack_from("<HH", body)
            body = body[4:]
            if cid != 4 or not body.startswith(ATT_ACCELERATION):
                continue
        elif key in pending:
            length, start = pending.pop(key)
            body = start + body
        else:
            continue
        if len(body) < length:
            pending[key] = (length, body)
            continue
        if length != 13 + 6 * COUNT or len(body) != length or body[12] != 1:
            raise ValueError("Expected 36 signed 16-bit XYZ rows")
        if connection is not None and key != connection:
            raise ValueError("Multiple ACC connections in one capture")
        connection = key
        rows.append((int.from_bytes(body[4:12], "little"), received))
    if pending:
        raise ValueError("Capture ended inside an acceleration notification")
    return np.asarray(rows, dtype=np.int64), starts.get(connection, [])


def frame_receipts(stream):
    """Return device ns and host µs at completion of reassembled RX notifications."""
    return capture_times(stream)[0]


def receipt_trace(rows):
    """Estimate extra time above the fastest packet in the same capture."""
    device = (rows[:, 0] - rows[0, 0]) / NS
    host = (rows[:, 1] - rows[0, 1]) / 1e6
    gaps = np.diff(device)
    span = float(np.median(gaps))
    strides = np.rint(gaps / span).astype(int)
    if (
        not 0.17 < span < 0.19
        or np.any(strides < 1)
        or np.any(abs(gaps - strides * span) > 0.02)
        or np.any(np.diff(host) < 0)
    ):
        raise ValueError("Capture has inconsistent packet counts or a clock reset")
    slots = np.r_[0, np.cumsum(strides)]
    buckets = (device // 30).astype(int)
    windows = [buckets == k for k in np.unique(buckets)]
    windows = [w for w in windows if np.count_nonzero(w) >= 100]
    if len(windows) < 2:
        raise ValueError("Too few clock windows to assess the capture")
    envelope_slope, _ = np.polyfit(
        [np.median(device[w]) for w in windows],
        [np.quantile(host[w] - device[w], 0.1) for w in windows],
        1,
    )
    # Quiet captures check the time scales. A delay trend during interference
    # could be real backlog, so preserve it instead of fitting it away.
    residual = host - device
    extra = residual - residual.min()
    trace = np.full(slots[-1] + 1, np.nan)
    trace[slots] = extra
    return trace, {
        "packets": len(rows),
        "missing_slots": int(slots[-1] + 1 - len(rows)),
        "device_rate_hz": COUNT / span,
        "lower_envelope_slope_ppm": float(envelope_slope * 1e6),
        "extra_delay_p95_ms": float(np.quantile(extra, 0.95) * 1000),
        "extra_delay_max_ms": float(extra.max() * 1000),
        "extra_delay_above_750_ms": float(np.mean(extra > 0.75)),
    }


def captures(path):
    with path.open("rb") as stream:
        if file_digest(stream, "md5").hexdigest() != ARCHIVE_MD5:
            raise ValueError("The Zenodo archive checksum differs")
    traces = {"ideal": [None]}
    details = {}
    with ZipFile(path) as archive:
        (results,) = (n for n in archive.namelist() if n.endswith("/results.csv"))
        with archive.open(results) as stream:
            rows = list(csv.DictReader(io.TextIOWrapper(stream)))
        for run in rows:
            if run["condition"] not in CONDITIONS or run["device"] != "Polar_H10":
                continue
            name = Path(run["capture_file"]).name
            directory = PurePosixPath(results).parent
            with archive.open(str(directory / name)) as log:
                receipts, requests = capture_times(log)
            condition = CONDITIONS[run["condition"]]
            metadata = archive.read(
                str(directory / (Path(name).stem + "_rosbag") / "metadata.yaml")
            ).decode()
            match = re.search(
                r"name: /polar_acc\b.*?message_count: (\d+)", metadata, re.S
            )
            samples = int(match[1]) if match else 0
            if not 0 <= COUNT * len(receipts) - samples <= 7 * COUNT:
                raise ValueError(f"{name} disagrees with the ROS bag ACC count")
            trace, stats = receipt_trace(receipts)
            if condition == "quiet" and abs(stats["lower_envelope_slope_ppm"]) > 50:
                raise ValueError(f"{name} has inconsistent quiet clock rates")
            stats["distributed_summary_packets"] = int(run["acc_pmd_frame_count"])
            stats["rosbag_acc_samples"] = samples
            if len(requests) != 1 or requests[0] >= receipts[0, 1]:
                raise ValueError(f"{name} did not record one fresh ACC stream request")
            stats["start_request_to_first_receipt_s"] = float(
                (receipts[0, 1] - requests[0]) / 1e6
            )
            details[name] = stats
            traces.setdefault(condition, []).append(trace)
    if any(len(traces.get(name, [])) != 2 for name in CONDITIONS.values()):
        raise ValueError("Expected both repeats of each forced-channel condition")
    return traces, details


def apply_schedule(stamps, delay, offset_s):
    if delay is None:
        return slice(None), stamps / NS
    first = round(offset_s / INTERVAL)
    segment = delay[first : first + len(stamps)]
    if len(segment) != len(stamps):
        raise ValueError("Capture ends before the modeled trial")
    valid = np.isfinite(segment)
    # Keep order when a measured burst arrived faster than the rescaled clock.
    received = np.maximum.accumulate(stamps[valid] / NS + segment[valid])
    return valid, received


def outputs(
    travel, anchors, traces, *, noise_mg=0, updates=UPDATES, extra_readouts=None
):
    for phase, offset_s in TRIALS:
        calibration, stamps, packets = simulated_packets(
            travel, anchors, RATE, COUNT, phase, noise_mg=noise_mg
        )
        for condition, runs in traces.items():
            for delay in runs:
                valid, received = apply_schedule(stamps, delay, offset_s)
                for hz in updates:
                    clock = np.arange(0, len(travel) * NS // SOURCE_HZ, NS // hz) / NS
                    levels = replay_packets(
                        calibration,
                        RATE,
                        stamps[valid] + NS,
                        received,
                        packets[valid],
                        clock,
                        modes=MODES,
                    )
                    latest = np.searchsorted(received, clock, side="right") - 1
                    age = clock - stamps[valid][np.maximum(latest, 0)] / NS
                    overdue = (latest < 0) | (age > MAX_AGE_S)
                    readouts = dict(zip(MODES, levels.T, strict=True))
                    if extra_readouts is not None:
                        readouts.update(
                            extra_readouts(
                                calibration,
                                stamps[valid] + NS,
                                received,
                                packets[valid],
                                clock,
                                readouts["short lead"],
                            )
                        )
                    for mode, readings in readouts.items():
                        yield (
                            (f"{condition}, {hz} Hz", mode),
                            hz,
                            clock,
                            readings,
                            overdue,
                        )


def compare(time, travel, drive, anchors, references, *, traces, output_method=outputs):
    span = np.ptp(drive.distance(anchors))
    eligible = {
        key: score_breaths(time, np.zeros(len(time)), breaths, span, scale)[
            "scored_breaths"
        ]
        for key, (breaths, scale) in references.items()
    }
    results = {}
    for recipe, hz, _, output, overdue in output_method(travel, anchors, traces):
        mm = level_to_mm(output, anchors)
        trace = drive.distance(np.repeat(mm, SOURCE_HZ // hz)[: len(time)])
        scores = results.setdefault(recipe, {})
        for key, (breaths, scale) in references.items():
            score = score_breaths(time, trace, breaths, span, scale)
            score["eligible"] = eligible[key]
            score["output_ticks"] = int(np.isfinite(output).sum())
            score["old_output_ticks"] = int((overdue & np.isfinite(output)).sum())
            scores.setdefault(key, []).append(score)
    return results


def summarize_coverage(group):
    result = {}
    for reference, recipes in group.items():
        result[reference] = {}
        for (delivery, mode), people in recipes.items():
            runs = [score for person in people for score in person]
            total = sum(s["eligible"] for s in runs)
            ticks = sum(s["output_ticks"] for s in runs)
            entry = {
                "people": sum(
                    any(s["median_r"] is not None for s in p) for p in people
                ),
                "breaths_with_output_pct": 100
                * sum(s["scored_breaths"] for s in runs)
                / total
                if total
                else None,
                "breaths_with_peaks_pct": 100
                * sum(s["matched_peaks"] for s in runs)
                / total
                if total
                else None,
                "old_output_pct": 100 * sum(s["old_output_ticks"] for s in runs) / ticks
                if ticks
                else None,
            }
            for key in METRICS:
                scores = [
                    [s[key] for s in person if s[key] is not None] for person in people
                ]
                values = [np.median(p) for p in scores if p]
                entry[key] = float(np.median(values)) if values else None
            result[reference][f"{delivery} {mode}"] = entry
    return result


def score_holds(traces, *, output_method=outputs):
    time, wanted, travel, holds, anchors = box_scenario()
    cases = {}
    for (delivery, mode), _, clock, output, overdue in output_method(
        travel, anchors, traces, noise_mg=1
    ):
        summary = cases.setdefault(
            f"{delivery} {mode}",
            {
                "tested": 0,
                "complete": 0,
                "complete_and_recent": 0,
                "first_p95_mm": None,
                "final_p95_mm": None,
                "drift_mm": None,
            },
        )
        position = level_to_mm(output, anchors)
        for start, stop in holds:
            summary["tested"] += 1
            during = (clock >= start) & (clock < stop)
            hold = position[during]
            expected = np.interp((start + stop) / 2, time, wanted)
            first = position[(clock >= start) & (clock < start + 1)]
            last = position[(clock >= stop - 1) & (clock < stop)]
            summary["complete"] += int(np.isfinite(hold).all())
            summary["complete_and_recent"] += int(
                np.isfinite(hold).all() and not overdue[during].any()
            )
            early = position[(clock >= start + 1) & (clock < start + 1.5)]
            if np.isfinite(np.r_[early, last]).all():
                drift = float(abs(np.median(last) - np.median(early)))
                summary["drift_mm"] = max(summary["drift_mm"] or 0, drift)
            for key, values in (("first_p95_mm", first), ("final_p95_mm", last)):
                if np.isfinite(values).all():
                    error = float(np.quantile(abs(values - expected), 0.95))
                    summary[key] = max(summary[key] or 0, error)
    return cases


def run(chamber, depth, transfer):
    traces, stats = captures(chamber)
    compare_method = partial(compare, traces=traces)
    scoring = {"compare_method": compare_method, "summarize_method": summarize_coverage}
    return {
        "captures": stats,
        "box": score_holds(traces),
        "depth": depth_trials(depth, **scoring),
        "independent_reference": independent_reference(transfer, **scoring),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("chamber", type=Path)
    cli.add_argument("depth", type=Path)
    cli.add_argument("transfer", type=Path)
    args = cli.parse_args()
    print(
        json.dumps(
            run(args.chamber, args.depth, args.transfer), indent=2, allow_nan=False
        )
    )
