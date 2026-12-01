# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.6"]
# ///
"""Export both pilot recordings in a common condition order at their native sample rates."""

from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import reconstruct_pilot_feedback as replay


CONDITIONS = ("normal", "deep", "shallow", "normal_no_feedback", "deep_no_feedback", "shallow_no_feedback")
ORDER_FIELDS = ("condition_order", "condition_repeat", "reordered_trial", "original_block", "color_cue")
TRIAL_FIELDS = ("recording_id", "trial_number", "condition", "feedback_gain")


def load_paired(directory):
    manifest = json.loads((directory / "benchmark.json").read_text(encoding="utf-8"))
    source = directory / "paired-breathing.csv"
    with source.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != manifest["paired_csv_sha256"]:
            raise ValueError("The paired benchmark CSV does not match its manifest")
    paired = defaultdict(list)
    with source.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        if tuple(header[:4]) != TRIAL_FIELDS:
            raise ValueError("Expected the paired Vernier and Polar benchmark schema")
        for row in reader:
            paired[row[0], int(row[1])].append(row)
    return header, paired


def export(source, benchmark, destination):
    header, paired = load_paired(benchmark)
    sources = sorted(source.glob("*/metadata.json"))
    if len(sources) != 2:
        raise ValueError("Expected the two pilot XDF exports")
    vernier_index = header.index("vernier_sample_index")
    time_index = header.index("trial_time_s")
    force_index = header.index("vernier_force_n")
    destination.mkdir(parents=True, exist_ok=True)
    names = ("paired-breathing.csv", "polar-acceleration.csv", "trial-index.csv")
    vernier_count = acc_count = trial_count = 0
    with TemporaryDirectory(dir=destination) as folder:
        scratch = Path(folder)
        with ExitStack() as stack:
            wave, raw, index = [csv.writer(stack.enter_context((scratch / name).open("w", encoding="utf-8", newline="")))
                                for name in names]
            wave.writerow((*ORDER_FIELDS, *header))
            raw.writerow((*ORDER_FIELDS, *TRIAL_FIELDS, "polar_sample_index", "polar_packet_index",
                          "recording_time_s", "trial_time_s", "polar_acc_x_mg", "polar_acc_y_mg", "polar_acc_z_mg"))
            index.writerow((*ORDER_FIELDS, *TRIAL_FIELDS, "tracking_start_s", "tracking_end_s",
                            "vernier_samples", "polar_acc_samples"))

            for ordinal, path in enumerate(sources, 1):
                recording = f"pilot-{ordinal:02d}"
                streams = replay.read_recording(path.parent)
                marker_times, labels, _ = streams["markers"]
                origin, *_, trials = replay.parse_markers(marker_times, labels)
                rests = [int(dict(field.split("=", 1) for field in label.split("|")[1:])["after_trial"])
                         for label in labels if label.startswith("rest_start|")]
                if (rests != [9, 18, 27] or [t[0] for t in trials] != list(range(1, 37))
                        or Counter(t[1] for t in trials) != dict.fromkeys(CONDITIONS, 6)):
                    raise ValueError(f"Unexpected trial schedule in {recording}")
                acc_times, axes, _ = streams["Accelerometer"]
                force_times, force, _ = streams["Respiration"]
                repeats = Counter()
                ordered = sorted(trials, key=lambda trial: (CONDITIONS.index(trial[1]), trial[0]))
                for position, (number, condition, gain, start, end) in enumerate(ordered, 1):
                    repeats[condition] += 1
                    cue = "off" if condition.endswith("_no_feedback") else "on"
                    block = 1 + sum(number > last for last in rests)
                    order = (CONDITIONS.index(condition) + 1, repeats[condition], position, block, cue)
                    trial = (recording, number, condition, gain)

                    force_rows = np.arange(*np.searchsorted(force_times, (start, end)))
                    rows = paired.pop((recording, number), [])
                    if (not len(force_rows) or [int(row[vernier_index]) for row in rows] != force_rows.tolist()
                            or any(row[2] != condition or float(row[3]) != gain for row in rows)
                            or not np.array_equal([float(row[force_index]) for row in rows], force[force_rows, 0])
                            or not np.allclose([float(row[time_index]) for row in rows], force_times[force_rows] - start,
                                               rtol=0, atol=1e-8)):
                        raise ValueError(f"Paired Vernier rows do not match {recording} trial {number}")
                    wave.writerows((*order, *row) for row in rows)

                    # Preserve sample order even where the exported packet timestamps overlap.
                    acc_rows = np.flatnonzero((acc_times >= start) & (acc_times < end))
                    raw.writerows((*order, *trial, row, row // replay.PACKET_SAMPLES,
                                   round(float(acc_times[row] - origin), 9), round(float(acc_times[row] - start), 9),
                                   *axes[row]) for row in acc_rows)
                    index.writerow((*order, *trial, round(float(start - origin), 9), round(float(end - origin), 9),
                                    len(rows), len(acc_rows)))
                    vernier_count += len(rows)
                    acc_count += len(acc_rows)
                    trial_count += 1
        if paired:
            raise ValueError("Unmatched trials remain in the paired Vernier and Polar benchmark")
        for name in names:
            (scratch / name).replace(destination / name)
    print(f"Exported {trial_count} trials, {vernier_count:,} Vernier samples and {acc_count:,} native ACC samples")


if __name__ == "__main__":
    data = replay.ROOT / "data"
    export(data / "xdf-csv", data / "breathing-benchmark", data / "condition-ordered")
